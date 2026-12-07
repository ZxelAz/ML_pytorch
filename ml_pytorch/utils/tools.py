import importlib
import importlib.util
import shutil
import torch
import numpy as np
import os
import random
import time
import logging

from ml_pytorch.utils.dataset import negative_weights_mode, treat_negative_weights

logger = logging.getLogger(__name__)

DEBUG = False


def get_model_parameters_number(model):
    params_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params_num


def kfold_weights_seed(seed, fold):
    """Seed of the weight initialisation (and dropout) of a fold of the
    k-fold training. It is derived from (seed, fold) with numpy's
    SeedSequence, which hashes them into well-mixed seeds meant for
    statistically independent random streams in parallel jobs: different for
    every fold and for every seed, without the overlaps of consecutive
    integer seeds (e.g. seed * k_folds + fold)."""
    return int(np.random.SeedSequence([int(seed), int(fold)]).generate_state(1)[0])


def get_rng_state():
    """States of the python, numpy and torch (CPU and GPU) random number
    generators, in a form that torch.save / torch.load (weights_only) accept."""
    np_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": [np_state[0], torch.from_numpy(np_state[1].astype(np.int64)), *np_state[2:]],
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    """Restore the random number generators saved with get_rng_state."""
    random.setstate(state["python"])
    name, key, *rest = state["numpy"]
    # the checkpoint may be loaded with map_location on a GPU: move to CPU
    np.random.set_state((name, key.cpu().numpy().astype(np.uint32), *rest))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["cuda"]]
        # fewer GPUs may be visible now than when the checkpoint was saved
        # (e.g. a training resumed after each process got isolated to a
        # single GPU via CUDA_VISIBLE_DEVICES): keep only as many per-device
        # states as there are visible devices, instead of indexing past them
        n_visible = torch.cuda.device_count()
        if len(cuda_states) > n_visible:
            cuda_states = cuda_states[:n_visible]
        torch.cuda.set_rng_state_all(cuda_states)


def add_training_state(checkpoint_name, early_stopper, best_vloss, best_vaccuracy, best_epoch):
    """Add to a checkpoint the state needed to resume the training exactly as
    if it had not been interrupted: the random number generators (dropout of
    the next epochs), the early stopper and the exact best validation metrics
    (the log only has them rounded)."""
    checkpoint = torch.load(checkpoint_name)
    checkpoint["training_state"] = {
        "rng": get_rng_state(),
        "early_stopper": {
            "counter": early_stopper.counter,
            "min_validation": float(early_stopper.min_validation),
        },
        "best_vloss": float(best_vloss),
        "best_vaccuracy": float(best_vaccuracy),
        "best_epoch": int(best_epoch),
    }
    torch.save(checkpoint, checkpoint_name)


def prune_checkpoints(main_dir, n_keep, keep_names=()):
    """Remove the oldest checkpoints in state_dict/, keeping only the n_keep
    with the highest epoch plus the checkpoints in keep_names (e.g. the last
    epoch). n_keep <= 0 keeps all the checkpoints."""
    if n_keep <= 0:
        return
    state_dict_dir = f"{main_dir}/state_dict"
    keep_names = {os.path.abspath(name) for name in keep_names}
    checkpoints = []
    for file_name in os.listdir(state_dict_dir):
        if not (file_name.startswith("model_") and file_name.endswith("_state_dict.pt")):
            continue
        epoch_str = file_name[len("model_") : -len("_state_dict.pt")]
        if not epoch_str.isdigit():
            continue
        path = os.path.abspath(f"{state_dict_dir}/{file_name}")
        if path not in keep_names:
            checkpoints.append((int(epoch_str), path))
    checkpoints.sort()
    for _, path in checkpoints[:-n_keep]:
        os.remove(path)
        logger.info(f"Removed old checkpoint {path}")


def set_seed(seed, deterministic=False):
    """Seed the python, numpy and torch (CPU and GPU) random number generators.

    If deterministic is True, only deterministic algorithms are used, so that
    trainings with the same seed are reproducible also on GPU.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds also all the GPUs

    if deterministic:
        # needed by cuBLAS for deterministic results, must be set before the
        # first CUDA call
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed} (deterministic algorithms: {deterministic})")


def loop_one_batch(
    running_loss,
    tot_loss,
    running_correct,
    tot_correct,
    running_num,
    tot_num,
    count,
    i,
    data,
    model,
    optimizer,
    loss_fn,
    device,
    train,
    time_epoch,
    num_batches,
    epoch_index,
    eval_model,
    all_scores,
    all_labels,
    all_weights,
    all_kl_values,
    type_eval,
    negative_weights="clamp",
):
    # NOTE: the running/total sums are accumulated as tensors on the device and
    # converted to python numbers only when printed, to avoid a GPU-CPU
    # synchronisation (.item()) at every batch
    inputs, labels, class_weights, kl_values = data

    inputs = inputs.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    class_weights = class_weights.to(device, non_blocking=True)
    kl_values = kl_values.to(device, non_blocking=True)

    event_weights = inputs[:, -1]
    inputs = inputs[:, :-1]
    weights = treat_negative_weights(
        event_weights * class_weights.flatten(), negative_weights
    )

    # build the autograd graph only when training
    with torch.set_grad_enabled(train):
        # compute the outputs of the model
        outputs = model(inputs)

    if outputs.shape[1] == 1:
        outputs = outputs.flatten()
        y_pred = torch.round(outputs)

    else:
        labels = labels.type(dtype=torch.long)
        y_pred = outputs.argmax(dim=1)

    # Compute the accuracy
    correct = ((y_pred == labels) * weights).sum().detach()

    # Compute the loss and its gradients
    loss = loss_fn(outputs, labels)
    # reshape the loss
    loss = loss.view(1, -1).squeeze()
    # weight the loss
    loss = loss * weights
    # weighted average of the loss
    sum_weights = weights.sum()
    loss_average = loss.sum() / sum_weights

    if train:
        # Reset the gradients of all optimized torch.Tensor
        optimizer.zero_grad(set_to_none=True)
        # Compute the gradients of the loss w.r.t. the model parameters
        loss_average.backward()
        # Adjust learning weights
        optimizer.step()

    # Gather data for reporting
    loss_average_value = loss_average.detach()
    running_loss += loss_average_value
    tot_loss += loss_average_value

    running_correct += correct
    tot_correct += correct

    running_num += sum_weights
    tot_num += sum_weights

    step_prints = max(1, 0.1 * num_batches)

    if DEBUG:
        if loss_average.item() > 1:
            breakpoint()
        if not train:
            print("loss", loss)
        if not train:
            print("loss_average", loss_average)
        if not train:
            print("correct", correct)
        if not train:
            print("running_loss", running_loss)
        if not train:
            print("tot_loss", tot_loss)
        if not train:
            print("running_correct", running_correct)
        if not train:
            print("tot_correct", tot_correct)
        if not train:
            print("running_num", running_num)
        if not train:
            print("tot_num", tot_num)
        if not train:
            print("i", i)

    if i + 1 >= step_prints * count:
        if count == 2 and (epoch_index == 0 or eval_model):
            logger.info(f"outputs {outputs}, {outputs.shape}")
            logger.info(f"labels {labels}, {labels.shape}")
            logger.info(f"loss {loss}, {loss.shape}")
            logger.info(f"inputs {inputs}, {inputs.shape}")
            logger.info(f"weights {weights}, {weights.shape}")

        count += 1

        last_loss = float(running_loss) / step_prints  # loss per batch
        last_accuracy = float(running_correct) / float(running_num)  # accuracy per batch
        tb_x = epoch_index * num_batches + i + 1

        if DEBUG:
            if not train:
                print("\n Prints")
            if not train:
                print("i", i)
            if not train:
                print("count", count)
            if not train:
                print("running_loss", running_loss)
            if not train:
                print("running_correct", running_correct)
            if not train:
                print("running_num", running_num)
            if not train:
                print("step_prints", step_prints)

        logger.info(
            "EPOCH # %d, time %.1f,  %s batch %.1f %% , %s        accuracy: %.4f      //      loss: %.4f"
            % (
                epoch_index,
                time.time() - time_epoch,
                (
                    ("Training" if train else "Validation")
                    if not eval_model
                    else f"Evaluating ({type_eval})"
                ),
                (i + 1) / num_batches * 100,
                f"step {tb_x}" if not eval_model else "",
                last_accuracy,
                last_loss,
            )
        )

        # type = "train" if train else "val"
        # tb_writer.add_scalar(f"Accuracy/{type}", last_accuracy, tb_x)
        # tb_writer.add_scalar(f"Loss/{type}", last_loss, tb_x)

        running_loss = 0.0
        running_correct = 0
        running_num = 0

    if eval_model:
        # Collect the scores and labels on the CPU (concatenated once at the
        # end, see eval_model): the scores of all the events (e.g. a large
        # training dataset, or several trainings sharing a GPU) would not fit
        # in the GPU memory
        all_scores.append(outputs.detach().cpu())
        all_labels.append(labels.detach().cpu())
        all_weights.append(event_weights.detach().cpu())
        all_kl_values.append(kl_values.detach().cpu())

    return (
        running_loss,
        running_correct,
        running_num,
        tot_loss,
        tot_correct,
        tot_num,
        count,
        all_scores,
        all_labels,
        all_weights,
        all_kl_values,
    )


def save_pytorch_model(
    main_dir, epoch_index, model, optimizer, save_model=False, scheduler=None
):
    model_dir = f"{main_dir}/models"
    state_dict_dir = f"{main_dir}/state_dict"
    save_model=False
    if save_model:
        os.makedirs(model_dir, exist_ok=True)
        model_name = f"{model_dir}/model_{epoch_index}.pt"
        torch.save(model, model_name)
        logger.info(f"Saved model at epoch {epoch_index} to {model_name}")
    os.makedirs(state_dict_dir, exist_ok=True)
    state_dict_name = f"{state_dict_dir}/model_{epoch_index}_state_dict.pt"
    checkpoint = {
        "epoch": epoch_index,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    # the state of the learning rate scheduler, to continue the schedule when
    # resuming the training with --load-model
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    torch.save(checkpoint, state_dict_name)
    logger.info(f"Saved state_dict at epoch {epoch_index} to {state_dict_name}")
    return state_dict_name


def train_val_one_epoch(
    train,
    epoch_index,
    model,
    loader,
    loss_fn,
    optimizer,
    device,
    time_epoch,
    scheduler,
    cfg,
    main_dir=None,
    best_loss=None,
    best_accuracy=None,
    best_epoch=None,
    best_model_name=None,
):
    logger.info("Training" if train else "Validation")
    if train:
        model.train(train)
    else:
        model.eval()

    running_loss = 0.0
    tot_loss = 0.0

    running_correct = 0
    tot_correct = 0

    running_num = 0
    tot_num = 0

    num_batches = len(loader)
    count = 0

    all_scores = None
    all_labels = None
    all_weights = None
    all_kl_values  = None

    # Loop over the training data
    for i, data in enumerate(loader):
        (
            running_loss,
            running_correct,
            running_num,
            tot_loss,
            tot_correct,
            tot_num,
            count,
            *_,
        ) = loop_one_batch(
            running_loss,
            tot_loss,
            running_correct,
            tot_correct,
            running_num,
            tot_num,
            count,
            i,
            data,
            model,
            optimizer,
            loss_fn,
            device,
            train,
            time_epoch,
            num_batches,
            epoch_index,
            False,
            all_scores,
            all_labels,
            all_weights,
            all_kl_values,
            None,
            negative_weights_mode(cfg),
        )

    if train:
        logger.info(
            "EPOCH # %d, learning rate: %.6f"
            % (epoch_index, optimizer.param_groups[0]["lr"])
        )
        scheduler.step()

    avg_loss = float(tot_loss) / len(loader)
    avg_accuracy = float(tot_correct) / float(tot_num)
    if not train:
        # Track best performance, and save the model state
        if cfg.eval_param == "loss":
            evaluator = avg_loss
            best_eval = best_loss
        elif cfg.eval_param == "acc":
            evaluator = 1 - avg_accuracy
            best_eval = 1 - best_accuracy
        else:
            raise ValueError("Bad evaluator name")

    if not train and evaluator < best_eval - cfg.min_delta:
        best_eval = evaluator
        best_loss = avg_loss
        best_accuracy = avg_accuracy
        best_epoch = epoch_index
        best_model_name = save_pytorch_model(
            main_dir, epoch_index, model, optimizer, cfg.save_model, scheduler
        )

    return (
        avg_loss,
        avg_accuracy,
        best_loss,
        best_accuracy,
        best_epoch,
        best_model_name,
    )


def scores_to_probabilities(all_scores):
    """Scores of the events in the layout of the score_lbl arrays: one column
    with the signal probability for binary models (1 or 2 output nodes), one
    column per class for multi-class models, in [0, 1] whatever the model
    architecture."""
    all_scores = torch.as_tensor(all_scores)
    # the outputs of single-node models are flattened in loop_one_batch
    if all_scores.dim() == 1:
        all_scores = all_scores.view(-1, 1)

    # Normalize raw logits into probabilities so that the saved scores live
    # in [0, 1] regardless of the model architecture.
    if torch.any(all_scores < 0) or torch.any(all_scores > 1):
        if all_scores.shape[1] == 1:
            all_scores = torch.nn.functional.sigmoid(all_scores)
        else:
            all_scores = torch.nn.functional.softmax(all_scores, dim=1)

    # For backward compatibility with the binary sig/bkg case (1 or 2 output
    # nodes) we collapse to a single column containing the signal probability.
    # For genuine multi-class outputs (>=3) we keep all class probabilities.
    if all_scores.shape[1] == 2:
        all_scores = all_scores[:, -1].view(-1, 1)
    elif all_scores.shape[1] == 1:
        all_scores = all_scores.view(-1, 1)
    return all_scores


def resolve_input_variables(cfg):
    """Convert the name of an input variables module (cfg.input_variables)
    into the list of columns."""
    if isinstance(cfg.input_variables, str):
        logger.info("Get Input variables from dnn_inputs")
        logger.info(cfg.input_variables)
        dnn_input_variables_file = importlib.import_module(
            f"ml_pytorch.defaults.{cfg.input_variables}"
        )
        cfg.input_variables = create_DNN_columns_list(
            cfg.run2, dnn_input_variables_file.dnn_input_variables
        )


def copy_input_variables_file(cfg, out_dir):
    """Copy the input variables module (cfg.input_variables, if it is the
    name of a module in ml_pytorch/defaults/) to the output directory."""
    if isinstance(cfg.input_variables, str):
        spec = importlib.util.find_spec(f"ml_pytorch.defaults.{cfg.input_variables}")
        if spec is not None and spec.origin:
            shutil.copy(spec.origin, out_dir)


def eval_model(
    model,
    loader,
    loss_fn,
    type_eval,
    device,
    best_epoch,
    negative_weights="clamp",
):
    # Test the model by running it on the test set
    running_loss = 0.0
    tot_loss = 0.0

    running_correct = 0
    tot_correct = 0

    running_num = 0
    tot_num = 0

    num_batches = len(loader)
    count = 0

    all_scores = []
    all_labels = []
    all_weights = []
    all_kl_values = []

    for i, data in enumerate(loader):
        (
            running_loss,
            running_correct,
            running_num,
            tot_loss,
            tot_correct,
            tot_num,
            count,
            all_scores,
            all_labels,
            all_weights,
            all_kl_values,
        ) = loop_one_batch(
            running_loss,
            tot_loss,
            running_correct,
            tot_correct,
            running_num,
            tot_num,
            count,
            i,
            data,
            model,
            None,
            loss_fn,
            device,
            False,
            time.time(),
            num_batches,
            best_epoch,
            True,
            all_scores,
            all_labels,
            all_weights,
            all_kl_values,
            type_eval,
            negative_weights,
        )

    avg_loss = float(tot_loss) / len(loader)
    avg_accuracy = float(tot_correct) / float(tot_num)

    all_scores = torch.cat(all_scores).cpu()
    all_labels = torch.cat(all_labels).cpu()
    all_weights = torch.cat(all_weights).cpu()
    all_kl_values = torch.cat(all_kl_values).cpu()

    all_scores = scores_to_probabilities(all_scores)

    all_labels = all_labels.view(-1, 1)
    all_weights = all_weights.view(-1, 1)
    # the kl values are stored together with the dataset index as [kl, dataset_idx]
    all_dataset_idx = all_kl_values[:, 1].to(torch.int64)
    all_kl_values = all_kl_values[:, 0].view(-1, 1)

    score_lbl_tensor = torch.cat(
        (all_scores, all_labels, all_weights, all_kl_values), 1
    )
    logger.info(f"score_lbl_tensor shape: {score_lbl_tensor.shape}")

    # detach the tensor from the graph and convert to numpy array
    score_lbl_array = score_lbl_tensor.numpy()
    # score_lbl_array = score_lbl_tensor.cpu().detach().numpy()

    return score_lbl_array, all_dataset_idx.numpy(), avg_loss, avg_accuracy


def export_onnx(
    model,
    model_name,
    batch_size,
    input_size,
    device,
    onnx_model_name,
    export_method="export_model",
):
    """Export ``model`` to <dir of model_name>/<onnx_model_name>.onnx, wrapped
    by its ``export_method`` (``export_model``: e.g. the softmax of the
    logits, if the model defines it; ``export_logdiff_model``: z_1 - z_0 for
    the models that define it). Returns the ONNX file."""
    model_dir = os.path.dirname(model_name)
    logger.info(f"Exporting model to ONNX format at {model_dir}/{onnx_model_name}.onnx")
    if export_method != "export_model" and not hasattr(model, export_method):
        raise ValueError(
            f"The model {type(model).__name__} has no {export_method} method "
            f"(e.g. DNN_softmax_reweight_model_maskedBN1D_logdiff or "
            f"DNN_softmax_reweight_model_maskedBN1D_small)"
        )
    if hasattr(model, export_method):
        model = getattr(model, export_method)(model)
    # export with the running statistics of the (masked) batch norm
    model.eval()

    # Export the model to ONNX format
    dummy_input = torch.zeros(batch_size, input_size, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        f"{model_dir}/{onnx_model_name}.onnx",
        verbose=True,
        export_params=True,
        opset_version=13,
        dynamo=False,  # newer torch defaults to the dynamo/onnxscript exporter, which ignores opset_version and splits weights into a companion .onnx.data file
        input_names=["InputVariables"],  # the model's input names
        output_names=["Output"],  # the model's output names
        dynamic_axes={
            "InputVariables": {0: "batch_size"},  # variable length axes
            "Output": {0: "batch_size"},
        },
    )
    logger.info(f"Exported model to ONNX format at {model_dir}/{onnx_model_name}.onnx")
    return f"{model_dir}/{onnx_model_name}.onnx"


def check_logdiff_onnx(softmax_file, logdiff_file, x, rtol=1e-4, p0_min=1e-6):
    """Check that exp(logdiff) of the ``_logdiff.onnx`` model matches the
    ratio p1 / p0 of the softmax ONNX model on the inputs ``x`` (float32
    [N, n_features]), for the events with p0 > p0_min (where the softmax
    ratio is not dominated by the float32 rounding of p0). Returns the
    maximum relative difference."""
    import onnxruntime as ort

    def run(f):
        session = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
        return session.run(None, {session.get_inputs()[0].name: x})[0]

    p = run(softmax_file)
    logdiff = run(logdiff_file)
    if logdiff.shape != (len(x),):
        raise RuntimeError(
            f"{logdiff_file} has output shape {logdiff.shape}, expected ({len(x)},)"
        )
    mask = p[:, 0] > p0_min
    ratio = p[mask, 1].astype(np.float64) / p[mask, 0]
    w = np.exp(logdiff[mask].astype(np.float64))
    rel = np.abs(w - ratio) / np.abs(ratio)
    max_rel = float(rel.max()) if rel.size else 0.0
    if not np.allclose(w, ratio, rtol=rtol, atol=0):
        raise RuntimeError(
            f"exp({logdiff_file}) does not match p1 / p0 of {softmax_file}: "
            f"max relative difference {max_rel:.3e} (rtol {rtol})"
        )
    logger.info(
        f"Checked exp(logdiff) = p1 / p0 on {int(mask.sum())}/{len(x)} events with "
        f"p0 > {p0_min}: max relative difference {max_rel:.3e}"
    )
    return max_rel


def create_DNN_columns_list(run2, dnn_input_variables):
    """Create the columns of the DNN input variables"""
    column_list = []
    for x, y in dnn_input_variables.values():
        if run2:
            if ":" in x:
                coll, pos = x.split(":")
                column_list.append(f"{coll}Run2_{y}:{pos}")
            elif x != "events":
                column_list.append(f"{x}Run2_{y}")
            elif "sigma" in y:
                column_list.append(f"{x}_{y}Run2")
            else:
                column_list.append(f"{x}_{y}")
        else:
            if ":" in x:
                coll, pos = x.split(":")
                column_list.append(f"{coll}_{y}:{pos}")
            else:
                column_list.append(f"{x}_{y}")

    return column_list


if __name__ == "__main__":
    from ml_pytorch.defaults.dnn_input_variables import bkg_morphing_dnn_input_variables

    columns = create_DNN_columns_list(True, bkg_morphing_dnn_input_variables)
    for var in columns:
        print(var)
