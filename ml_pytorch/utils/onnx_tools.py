"""ONNX helpers shared by ml_onnx (convert_to_onnx.py) and the k-fold merge
(kfold_merge.py): saving/running models and building, with spox, the graphs
of the ratio of the outputs and of the combination of several models."""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import spox.opset.ai.onnx.v17 as op
from spox import Tensor, argument, build, inline

# Floor of the denominator of the multiclass morphing weight (see
# get_multiclass_ratio_model_tensor_onnx): relu(r_1 - alpha_den * r_3) is
# exactly 0 for the events the classifier considers more ttbar- than QCD-like
# in the denominator region, and relu(num) / 0 would give +inf (or nan).
RATIO_DEN_EPS = 1e-6

# How the per-model (per-training or per-fold) outputs/weights are combined
# into the final model: their mean or their median, event by event.
MERGE_METHODS = ("mean", "median")


def save_onnx_model(onnx_model_final, onnx_model_name):
    if os.path.exists(onnx_model_name):
        print(f"Removing {onnx_model_name}")
        os.remove(onnx_model_name)
    onnx.save(onnx_model_final, onnx_model_name)
    print(f"Model saved as {onnx_model_name}")


def get_onnx_output(onnx_model_name, input_data):
    sess_options = ort.SessionOptions()

    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 1

    session = ort.InferenceSession(
        onnx_model_name, sess_options=sess_options, providers=["CPUExecutionProvider"]
    )

    # print the input/output name and shape
    input_name = [input.name for input in session.get_inputs()]
    output_name = [output.name for output in session.get_outputs()]

    input_shape = [input.shape for input in session.get_inputs()]
    output_shape = [output.shape for output in session.get_outputs()]

    input_example = {input_name[0]: input_data}
    output_onnx = session.run(output_name, input_example)

    return output_onnx



def get_ratio_model_tensor_onnx(onnx_model, b):
    inferred_model = onnx.shape_inference.infer_shapes(onnx_model)

    # get the output shape of the model
    output_shape = (
        inferred_model.graph.output[0].type.tensor_type.shape.dim[1].dim_value
    )
    print(f"Output shape: {output_shape}")

    # To take the ratio of the first model too.
    (r,) = inline(onnx_model)(b).values()
    print(f"{b.type = !s}, {r.type = !s}")
    if output_shape == 1:
        r = op.div(r, op.sub(op.const(1.0, dtype="float32"), r))
    elif output_shape == 2:
        r_0 = op.squeeze(
            op.slice(
                r,
                op.constant(value=np.array([0, 0])),
                op.constant(value=np.array([sys.maxsize, 1])),
            ),
            axes=op.const([-1]),
        )
        r_1 = op.squeeze(
            op.slice(
                r,
                op.constant(value=np.array([0, 1])),
                op.constant(value=np.array([sys.maxsize, 2])),
            ),
            axes=op.const([-1]),
        )
        r = op.div(r_1, r_0)
        # r = op.div(r_0, r_1)
        print(f"{r_0.type = !s}, {r_1.type = !s}, {r.type = !s}")
    else:
        raise ValueError("The output shape is not 1 or 2")

    return r

def get_multiclass_ratio_model_tensor_onnx(onnx_model, b, alpha, alpha_den):
    """Clipped weight of get_multiclass_weights_tensor_onnx (used by ml_onnx)."""
    return get_multiclass_weights_tensor_onnx(onnx_model, b, alpha, alpha_den)[1]


def get_multiclass_weights_tensor_onnx(onnx_model, b, alpha, alpha_den):
    """Build the QCD-morphing weight tensors for a 4-node multiclass model:
    returns ``(w, w_clipped)``, computed from the same outputs of the model
    and with the same denominator, which differ only in the clipping of the
    numerator (see below).

    Output-node convention (class_idx order, i.e. sorted by ``lbl``)::

        r_0 = p(data,  numerator region)    e.g. boosted_signal_sideband_region_C
        r_1 = p(data,  denominator region)  e.g. boosted_control_sideband_region_A
        r_2 = p(ttbar, numerator region)
        r_3 = p(ttbar, denominator region)

    The weight reweights data in the denominator region so that it reproduces
    the QCD shape of the numerator region::

        w(x) = (r_0 - alpha * r_2) / (relu(r_1 - alpha_den * r_3) + eps)

    ``w`` (the default weight) keeps the sign of the numerator, so it is
    negative where the subtraction of the ttbar overshoots: the negative
    weights keep the ttbar subtraction unbiased. ``w_clipped`` has the
    numerator clipped to be >= 0 (as the weight was before), so ``w_clipped
    >= 0``::

        w_clipped(x) = relu(r_0 - alpha * r_2) / (relu(r_1 - alpha_den * r_3) + eps)

    The two weights are equal where ``r_0 - alpha * r_2 >= 0`` and for
    ``alpha = 0``. The denominator is the same for both (with ``alpha_den !=
    0`` it keeps its relu).

    ``alpha = N_ttbar / N_data`` in the numerator region and ``alpha_den =
    N_ttbar / N_data`` in the denominator region. They are needed because
    training balances every class to equal total weight, so ``r_0``..``r_3``
    are all unit-normalised shapes; the alphas restore the physical ttbar
    fraction before each subtraction. ``alpha = 0`` / ``alpha_den = 0`` disable
    the corresponding subtraction (``alpha = alpha_den = 0`` gives a pure
    data-shape morph ``w = r_0 / r_1``). Only the shape of ``w`` matters; its
    overall scale is fixed downstream when the morphed sample is renormalised.

    ``alpha_den`` must match the density of the sample the weight is multiplied
    onto downstream: use ``alpha_den = 0`` when reweighting *raw* data in the
    denominator region (denominator = data-D density ``r_1``), and
    ``alpha_den = N_ttbar/N_data`` in region D when reweighting a
    ttbar-subtracted ``data_D - ttbar_D_MC`` sample (denominator = QCD-D
    density).

    ``eps`` (``RATIO_DEN_EPS``) floors the denominator: ``relu(r_1 - alpha_den *
    r_3)`` is exactly 0 for every event the classifier deems more ttbar- than
    QCD-like in the denominator region, and ``relu(num) / 0`` is ``+inf`` (or
    ``0/0 -> nan``), which would poison the combination over the models.

    This is the weight of a single model: the weights of several models
    (trainings or folds) are computed one by one with this function and then
    combined with combine_tensors (mean or median).
    """
    inferred_model = onnx.shape_inference.infer_shapes(onnx_model)

    # get the output shape of the model
    output_shape = (
        inferred_model.graph.output[0].type.tensor_type.shape.dim[1].dim_value
    )
    print(f"Output shape: {output_shape}")
    if output_shape != 4:
        raise ValueError(
            f"Multiclass morphing expects a 4-node model, got {output_shape} outputs"
        )

    # To take the ratio of the first model too.
    (r,) = inline(onnx_model)(b).values()
    print(f"{b.type = !s}, {r.type = !s}")

    def _node(i):
        return op.squeeze(
            op.slice(
                r,
                op.constant(value=np.array([0, i])),
                op.constant(value=np.array([sys.maxsize, i + 1])),
            ),
            axes=op.const([-1]),
        )

    r_0 = _node(0)  # data,  numerator region
    r_1 = _node(1)  # data,  denominator region
    r_2 = _node(2)  # ttbar, numerator region
    r_3 = _node(3)  # ttbar, denominator region

    if alpha:
        subtracted = op.sub(r_0, op.mul(op.const(float(alpha), dtype="float32"), r_2))
        # the default weight keeps the sign where the subtraction overshoots
        # (the classifier thinks ttbar dominates the data shape); the clipped
        # weight guards against it with a relu
        numerator = subtracted
        numerator_clipped = op.relu(subtracted)
    else:
        numerator = r_0
        numerator_clipped = r_0
    if alpha_den:
        denominator = op.relu(
            op.sub(r_1, op.mul(op.const(float(alpha_den), dtype="float32"), r_3))
        )
    else:
        denominator = r_1
    # floor the denominator so a relu that clamps to 0 cannot produce inf/nan
    denominator = op.add(denominator, op.const(float(RATIO_DEN_EPS), dtype="float32"))
    r = op.div(numerator, denominator)
    r_clipped = op.div(numerator_clipped, denominator)
    print(
        f"{r_0.type = !s}, {r_1.type = !s}, {r_2.type = !s}, {r_3.type = !s}, "
        f"{r.type = !s}, {r_clipped.type = !s}"
    )
    return r, r_clipped


def combine_tensors(tensors, merge="mean"):
    """Combine, event by event, the tensors of several models (all with the
    same shape, ``(N,)`` or ``(N, n_outputs)``): their mean or their median
    over the models. For an even number of models the median is the mean of
    the two middle values."""
    if merge not in MERGE_METHODS:
        raise ValueError(f"merge must be one of {MERGE_METHODS}, got {merge}")
    n = len(tensors)
    if n == 1:
        return tensors[0]
    if merge == "mean":
        return op.div(_sum(tensors), op.const(np.float32(n)))
    # median: stack the models along a new first axis, sort along it (TopK
    # with K = number of models) and take the middle value(s)
    axis0 = op.const(np.array([0], dtype=np.int64))
    stacked = op.concat([op.unsqueeze(t, axes=axis0) for t in tensors], axis=0)
    values, _ = op.top_k(
        stacked, op.const(np.array([n], dtype=np.int64)), axis=0, largest=1, sorted=1
    )

    def _model(i):
        return op.squeeze(
            op.slice(
                values,
                op.const(np.array([i], dtype=np.int64)),
                op.const(np.array([i + 1], dtype=np.int64)),
                axis0,
            ),
            axes=axis0,
        )

    if n % 2:
        return _model(n // 2)
    return op.div(
        op.add(_model(n // 2 - 1), _model(n // 2)), op.const(np.float32(2.0))
    )


def combine_numpy(arrays, merge="mean"):
    """numpy reference of combine_tensors."""
    if merge not in MERGE_METHODS:
        raise ValueError(f"merge must be one of {MERGE_METHODS}, got {merge}")
    return np.mean(arrays, axis=0) if merge == "mean" else np.median(arrays, axis=0)


def ratio_of_outputs_numpy(out):
    """numpy reference of get_ratio_model_tensor_onnx."""
    if out.shape[1] == 1:
        return out / (1 - out)
    return out[:, 1] / out[:, 0]


def multiclass_weight_numpy(out, alpha, alpha_den, clip=True):
    """numpy reference of get_multiclass_weights_tensor_onnx: the clipped
    weight (as get_multiclass_ratio_model_tensor_onnx) with ``clip``, else the
    default weight, whose numerator keeps its sign."""
    num = out[:, 0] - alpha * out[:, 2] if alpha else out[:, 0]
    den = out[:, 1] - alpha_den * out[:, 3] if alpha_den else out[:, 1]
    if alpha and clip:
        num = np.maximum(num, 0)
    if alpha_den:
        den = np.maximum(den, 0)
    return num / (den + RATIO_DEN_EPS)


def get_score_tensor_onnx(onnx_model, b):
    """Output of a single model applied to the input tensor ``b``."""
    (r,) = inline(onnx_model)(b).values()
    return r


def _select_per_fold(tensors, event, k_folds):
    """Select, event by event, the tensor of the fold ``event % k_folds``:
    ``tensors[k]`` is used for the events with ``event % k_folds == k``."""
    fold = op.mod(event, op.const(np.int64(k_folds)))
    out = tensors[-1]
    for k in reversed(range(k_folds - 1)):
        cond = op.equal(fold, op.const(np.int64(k)))
        if len(tensors[k].type.shape) == 2:
            # broadcast the (N,) condition over the output nodes
            cond = op.unsqueeze(cond, axes=op.const([1]))
        out = op.where(cond, tensors[k], out)
    return out


def build_kfold_models(
    onnx_models, n_features, ratio=False, event_split=False, merge="mean"
):
    """Build the ONNX models combining the k-fold models ``onnx_models``
    (ordered by fold).

    Returns a dict {name: onnx model} with:
      - ``average``: mean or median (``merge``) of the outputs of the folds
        (input ``args_0``)
      - ``all_folds``: the outputs of all the folds, not averaged (outputs
        ``score_fold_<k>``)
      - ``average_ratio`` (ratio=True): mean or median (``merge``) of the
        ratios of the outputs of the folds, each fold's ratio computed first
        (see get_ratio_model_tensor_onnx), for reweighting
      - ``all_folds_ratio`` (ratio=True): the ratio of every fold (outputs
        ``w_fold_<k>``)
      - ``median_ratio`` (ratio=True): per-event median over the folds of
        the ratio of the outputs of each fold (output ``med_w``)
      - ``event`` (event_split=True): inputs ``args_0`` and ``event`` (int64
        event number); every event is evaluated with the model of the fold
        ``event % k_folds``, i.e. the model that was not trained on it
      - ``event_ratio`` (event_split and ratio): same with the ratio
    """
    k_folds = len(onnx_models)
    b = argument(Tensor(np.float32, ("N", n_features)))
    scores = [get_score_tensor_onnx(m, b) for m in onnx_models]
    models = {
        "average": build(
            {"args_0": b},
            {"avg_score": combine_tensors(scores, merge)},
        ),
        "all_folds": build(
            {"args_0": b}, {f"score_fold_{k}": r for k, r in enumerate(scores)}
        ),
    }
    if ratio:
        ratios = [get_ratio_model_tensor_onnx(m, b) for m in onnx_models]
        models["average_ratio"] = build(
            {"args_0": b},
            {"avg_w": combine_tensors(ratios, merge)},
        )
        models["all_folds_ratio"] = build(
            {"args_0": b}, {f"w_fold_{k}": r for k, r in enumerate(ratios)}
        )
        models["median_ratio"] = build({"args_0": b}, {"med_w": _median(ratios)})
    if event_split:
        event = argument(Tensor(np.int64, ("N",)))
        models["event"] = build(
            {"args_0": b, "event": event},
            {"Output": _select_per_fold(scores, event, k_folds)},
        )
        if ratio:
            models["event_ratio"] = build(
                {"args_0": b, "event": event},
                {"w": _select_per_fold(ratios, event, k_folds)},
            )
    return models


def _sum(tensors):
    s = tensors[0]
    for t in tensors[1:]:
        s = op.add(s, t)
    return s


def _median(tensors):
    """Per-event median over the list of (N,) tensors (one per fold), as
    ``np.median(..., axis=0)``: the middle value for an odd number of tensors,
    the mean of the two middle values for an even number. ONNX has no median
    op, so the values are stacked to (N, K) and the K // 2 + 1 largest are
    taken with TopK (sorted in descending order)."""
    n = len(tensors)
    stacked = op.concat(
        [op.unsqueeze(t, axes=op.const([1])) for t in tensors], axis=1
    )
    top, _ = op.top_k(
        stacked, op.const(np.array([n // 2 + 1], dtype=np.int64)), axis=1, largest=1, sorted=1
    )

    def _pick(i):
        return op.gather(top, op.const(np.array(i, dtype=np.int64)), axis=1)

    if n % 2:
        return _pick(n // 2)
    return op.div(
        op.add(_pick(n // 2 - 1), _pick(n // 2)), op.const(np.float32(2.0))
    )


def build_multiclass_morphing_models(
    onnx_models, n_features, alpha, alpha_den, event_split=False, merge="mean"
):
    """Build the QCD-morphing weight models of the 4-node multiclass k-fold
    models ``onnx_models`` (ordered by fold), with the ttbar subtraction of
    get_multiclass_weights_tensor_onnx.

    Returns a dict {name: onnx model} with, for the default weight (the
    numerator keeps its sign, so the weight can be negative):
      - ``average_morphing``: as ml_onnx, the weight of every fold is computed
        first (each with its own division) and the weights are then combined
        with their mean or median (``merge``) (input ``args_0``, output
        ``avg_w``)
      - ``median_morphing``: per-event median over the folds of the weight of
        each fold, whatever ``merge`` is (output ``med_w``)
      - ``all_folds_morphing``: the weight of every fold (outputs
        ``w_fold_<k>``)
      - ``event_morphing`` (event_split=True): inputs ``args_0`` and
        ``event``, the weight of the fold ``event % k_folds`` (output ``w``)
    and the same models for the clipped weight, whose numerator is clipped to
    be >= 0, relu(r_0 - alpha * r_2) / (relu(r_1 - alpha_den * r_3) + eps),
    with the keys and the output names suffixed with ``_clipped``:
    ``average_morphing_clipped`` (``avg_w_clipped``),
    ``median_morphing_clipped`` (``med_w_clipped``),
    ``all_folds_morphing_clipped`` (``w_clipped_fold_<k>``) and
    ``event_morphing_clipped`` (``w_clipped``).
    """
    k_folds = len(onnx_models)
    b = argument(Tensor(np.float32, ("N", n_features)))
    weights = [
        get_multiclass_weights_tensor_onnx(m, b, alpha, alpha_den)
        for m in onnx_models
    ]
    event = argument(Tensor(np.int64, ("N",))) if event_split else None
    models = {}
    for suffix, i in [("", 0), ("_clipped", 1)]:
        ratios = [w[i] for w in weights]
        # the weight of every fold first, then the mean / median over the folds
        models[f"average_morphing{suffix}"] = build(
            {"args_0": b}, {f"avg_w{suffix}": combine_tensors(ratios, merge)}
        )
        models[f"median_morphing{suffix}"] = build(
            {"args_0": b}, {f"med_w{suffix}": _median(ratios)}
        )
        models[f"all_folds_morphing{suffix}"] = build(
            {"args_0": b},
            {f"w{suffix}_fold_{k}": r for k, r in enumerate(ratios)},
        )
        if event_split:
            models[f"event_morphing{suffix}"] = build(
                {"args_0": b, "event": event},
                {f"w{suffix}": _select_per_fold(ratios, event, k_folds)},
            )
    return models
