"""ml_onnx: combine the ONNX models of several trainings (e.g. the best models
of the seeds in <outdir>/best_models) into a single ONNX model, or convert
keras models to ONNX.

The settings are read from the training config (--config), the command line
options override them:
  input_variables    -> input list of the models (required: from the config or
                        -v, no default is used)
  onnx_ratio         -> -ar, combine the ratios of the outputs (reweighting)
  morphing_alpha     -> -al, 4-node multiclass morphing with this ttbar ratio
                        of the numerator region (implies -ar -mc)
  morphing_alpha_den -> -ald, ttbar ratio of the denominator region
  merge              -> --merge, mean or median over the models

For every model the output (classifier) or the weight (ratio / multiclass
morphing) is computed first, and then the models are combined event by event
with their mean or median. With the multiclass morphing the ttbar ratios are
checked against the PocketCoffea outputs of the training (data_dirs of the
config, see compute_alpha.check_alpha).
"""
import argparse
import os

import numpy as np
import onnx
from omegaconf import OmegaConf
from spox import Tensor, argument, build

from ml_pytorch.utils.onnx_tools import (
    MERGE_METHODS,
    combine_numpy,
    combine_tensors,
    get_multiclass_ratio_model_tensor_onnx,
    get_onnx_output,
    get_ratio_model_tensor_onnx,
    get_score_tensor_onnx,
    multiclass_weight_numpy,
    ratio_of_outputs_numpy,
    save_onnx_model,
)

# outputs of ml_onnx, not to be read as input models
OUTPUT_PREFIXES = ("average_model_from", "all_ratios", "all_scores", "debug")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine the ONNX models of several trainings (mean or median), or convert keras to onnx"
    )
    parser.add_argument("-i", "--input", type=str, required=True, help="Input directory (or single model file)")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output directory (default: input directory)")
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help=(
            "Training config YAML file: input_variables, onnx_ratio, morphing_alpha, "
            "morphing_alpha_den, merge and data_dirs are read from it (the command line "
            "options below override them)"
        ),
    )
    parser.add_argument(
        "-v",
        "--input-variables",
        default=None,
        help="Input variables module name (e.g. bkg_morphing_dnn_input_variables); overrides the input_variables of the config",
    )
    parser.add_argument(
        "-ar",
        "--average-ratio",
        action="store_true",
        default=None,
        help="Combine the ratios of the outputs of the models (reweighting) instead of the outputs (config: onnx_ratio)",
    )
    parser.add_argument(
        "-mc",
        "--multiclass",
        action="store_true",
        default=None,
        help=(
            "4-node QCD-morphing classifier (data_num, data_den, ttbar_num, ttbar_den in "
            "class_idx order): the weight of every model is "
            "w = relu(r_0 - alpha * r_2) / relu(r_1 - alpha_den * r_3). Implied by "
            "morphing_alpha in the config or -al"
        ),
    )
    parser.add_argument(
        "-al",
        "--alpha",
        type=float,
        default=None,
        help="Multiclass: ttbar-to-data ratio N_ttbar / N_data of the numerator region (config: morphing_alpha)",
    )
    parser.add_argument(
        "-ald",
        "--alpha-den",
        type=float,
        default=None,
        help="Multiclass: ttbar-to-data ratio of the denominator region, 0.0 = no subtraction (config: morphing_alpha_den)",
    )
    parser.add_argument(
        "--merge",
        default=None,
        choices=list(MERGE_METHODS),
        help="How the models are combined, event by event: mean or median (config: merge, default mean)",
    )
    parser.add_argument(
        "--skip-alpha-check",
        action="store_true",
        default=False,
        help="Do not check the ttbar ratios against the PocketCoffea outputs of data_dirs",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        default=False,
        help="Use only the first two models and save the combination as debug.onnx",
    )
    parser.add_argument(
        "-mt",
        "--model_type",
        default="onnx",
        help="Type of the input models: onnx or keras",
    )
    return parser.parse_args()


def load_settings(args):
    """Settings from the defaults, the config and the command line (command
    line > config > defaults)."""
    file_dir = os.path.dirname(__file__)
    cfg = OmegaConf.load(f"{file_dir}/../defaults/default_configs.yml")
    user_cfg = OmegaConf.create()
    if args.config is not None:
        user_cfg = OmegaConf.load(args.config)
        cfg = OmegaConf.merge(cfg, user_cfg)

    # the input list must be given explicitly: never the default of
    # default_configs.yml
    if args.input_variables is not None:
        cfg.input_variables = args.input_variables
    elif user_cfg.get("input_variables", None) is None:
        raise ValueError(
            "No input variables: give the training config (--config) with "
            "input_variables, or --input-variables"
        )

    if args.alpha is not None:
        cfg.morphing_alpha = args.alpha
    if args.alpha_den is not None:
        cfg.morphing_alpha_den = args.alpha_den
    if args.merge is not None:
        cfg.merge = args.merge

    multiclass = bool(args.multiclass) or cfg.get("morphing_alpha", None) is not None
    if multiclass and cfg.get("morphing_alpha", None) is None:
        raise ValueError(
            "Multiclass morphing needs the ttbar ratio of the numerator region: "
            "morphing_alpha in the config or --alpha (0.0 for no ttbar subtraction)"
        )
    ratio = bool(args.average_ratio) or bool(cfg.get("onnx_ratio", False)) or multiclass
    merge = cfg.get("merge", None) or "mean"
    if merge not in MERGE_METHODS:
        raise ValueError(f"merge must be one of {MERGE_METHODS}, got {merge}")

    return {
        "cfg": cfg,
        "ratio": ratio,
        "multiclass": multiclass,
        "alpha": float(cfg.morphing_alpha) if multiclass else None,
        "alpha_den": float(cfg.get("morphing_alpha_den", 0.0) or 0.0),
        "merge": merge,
    }


def get_columns(cfg):
    """Names of the input columns of the models."""
    from ml_pytorch.utils.tools import resolve_input_variables

    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    resolve_input_variables(cfg)
    return list(cfg.input_variables)


def keras_to_onnx(model_file, n_features):
    import tensorflow as tf
    import tf2onnx

    model = tf.keras.models.load_model(model_file)
    input_signature = tf.TensorSpec(shape=(None, n_features), dtype=tf.float32)
    if "2.16" in tf.__version__:
        output_name = model.layers[-1].name

        @tf.function(input_signature=[input_signature])
        def _wrapped_model(input_data):
            return {output_name: model(input_data)}

        onnx_model, _ = tf2onnx.convert.from_function(
            _wrapped_model, input_signature=[input_signature]
        )
    else:
        onnx_model, _ = tf2onnx.convert.from_keras(
            model, input_signature=[input_signature]
        )
    return onnx_model


def n_model_inputs(onnx_model):
    return onnx_model.graph.input[0].type.tensor_type.shape.dim[1].dim_value


def per_model_numpy(out, settings):
    """numpy reference of the per-model tensor (output, ratio or weight)."""
    if not settings["ratio"]:
        return out
    if settings["multiclass"]:
        return multiclass_weight_numpy(out, settings["alpha"], settings["alpha_den"])
    return ratio_of_outputs_numpy(out)


def check_combined(model_files, combined_file, all_file, n_features, settings):
    """Compare the combined models with the input models on random inputs."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, n_features)).astype(np.float32)
    per_model = [per_model_numpy(get_onnx_output(f, x)[0], settings) for f in model_files]
    expected = combine_numpy(per_model, settings["merge"])
    out = get_onnx_output(combined_file, x)[0]
    if out.size != expected.size or not np.allclose(
        out.reshape(expected.shape), expected, rtol=1e-4, atol=1e-6
    ):
        raise RuntimeError(f"{combined_file} does not match the input models")
    outs = get_onnx_output(all_file, x)
    if len(outs) != len(per_model) or not all(
        np.allclose(o.reshape(e.shape), e, rtol=1e-4, atol=1e-6)
        for o, e in zip(outs, per_model)
    ):
        raise RuntimeError(f"{all_file} does not match the input models")
    print(f"Checked {combined_file} and {all_file} against the input models")


def main():
    args = parse_args()
    settings = load_settings(args)
    cfg = settings["cfg"]

    columns = get_columns(cfg)
    n_features = len(columns)
    print(f"Input variables ({n_features}): {columns}")
    print(
        f"ratio: {settings['ratio']}, multiclass: {settings['multiclass']}, "
        f"alpha: {settings['alpha']}, alpha_den: {settings['alpha_den']}, "
        f"merge: {settings['merge']}"
    )

    if settings["multiclass"] and not args.skip_alpha_check:
        from ml_pytorch.scripts.compute_alpha import check_alpha

        check_alpha(cfg, settings["alpha"], settings["alpha_den"])

    if args.input.endswith(".onnx") or args.input.endswith(".keras"):
        in_dir = os.path.dirname(args.input)
        model_files = [os.path.basename(args.input)]
        args.model_type = "keras" if args.input.endswith(".keras") else "onnx"
    else:
        in_dir = args.input
        model_files = sorted(
            x
            for x in os.listdir(in_dir)
            if x.endswith(args.model_type) and not x.startswith(OUTPUT_PREFIXES)
        )
    if not model_files:
        raise FileNotFoundError(f"No .{args.model_type} models found in {in_dir}")

    out_dir = args.output if args.output else in_dir
    os.makedirs(out_dir, exist_ok=True)

    if args.debug:
        model_files = model_files[:2]
    print(f"Models ({len(model_files)}): {model_files}")

    # keras without ratio: plain conversion of every model to ONNX
    if args.model_type == "keras" and not settings["ratio"]:
        for model_file in model_files:
            onnx_model = keras_to_onnx(os.path.join(in_dir, model_file), n_features)
            save_onnx_model(onnx_model, f"{out_dir}/{model_file.replace('.keras', '.onnx')}")
        return

    # the input models as ONNX
    onnx_files = []
    onnx_models = []
    for model_file in model_files:
        path = os.path.join(in_dir, model_file)
        if args.model_type == "keras":
            onnx_model = keras_to_onnx(path, n_features)
            path = f"{out_dir}/{model_file.replace('.keras', '.onnx')}"
            save_onnx_model(onnx_model, path)
        else:
            onnx_model = onnx.load(path)
        n_inputs = n_model_inputs(onnx_model)
        if n_inputs and n_inputs != n_features:
            raise ValueError(
                f"{model_file} has {n_inputs} inputs but the input variables have "
                f"{n_features}: wrong input_variables?"
            )
        onnx_files.append(path)
        onnx_models.append(onnx_model)

    # the output / weight of every model, then their combination
    b = argument(Tensor(np.float32, ("N", n_features)))
    per_model = []
    for model_file, onnx_model in zip(model_files, onnx_models):
        print(f"Processing {model_file}")
        if not settings["ratio"]:
            per_model.append(get_score_tensor_onnx(onnx_model, b))
        elif settings["multiclass"]:
            per_model.append(
                get_multiclass_ratio_model_tensor_onnx(
                    onnx_model, b, settings["alpha"], settings["alpha_den"]
                )
            )
        else:
            per_model.append(get_ratio_model_tensor_onnx(onnx_model, b))

    kind = "ratio" if settings["ratio"] else "score"
    all_file = f"{out_dir}/all_{kind}s_model_{args.model_type}.onnx"
    save_onnx_model(
        build({"args_0": b}, {f"{kind}_{i}": r for i, r in enumerate(per_model)}),
        all_file,
    )

    combined = combine_tensors(per_model, settings["merge"])
    out_name = "avg_w" if settings["ratio"] else "avg_score"
    combined_file = (
        f"{out_dir}/debug.onnx"
        if args.debug
        else f"{out_dir}/average_model_from_{args.model_type}.onnx"
    )
    save_onnx_model(build({"args_0": b}, {out_name: combined}), combined_file)
    print(f"{settings['merge']} of {len(per_model)} models saved in {combined_file}")

    check_combined(onnx_files, combined_file, all_file, n_features, settings)


if __name__ == "__main__":
    main()
