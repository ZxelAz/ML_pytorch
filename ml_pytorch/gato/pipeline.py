"""Cross-fitted training, evaluation and application of GATO categories.

The events are split into folds by their event number. The head of fold h is trained on the events of all other folds
and evaluated on the events of fold h, which it has not seen. For every fold and number of categories the seed with the
best figure of merit on its *training* events is kept; applying the categories gives every event those of the head of
its own fold, so all events can be used in the final fit.
"""

import json
import os

import numpy as np
import torch

from ml_pytorch.gato import data as data_module
from ml_pytorch.gato import evaluate as ev
from ml_pytorch.gato import features as feature_module
from ml_pytorch.gato.head import GatoHead
from ml_pytorch.gato.training import fit_head, initialise_on_data

MODEL_FORMAT = 1


def _plain(value):
    """numpy -> JSON types."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    with open(path, "w") as f:
        json.dump(_plain(value), f, indent=1)


def train_head(cfg, events, n_cats, fold, seed):
    """Trains the head of ``fold`` on the other folds. Returns (head, history)."""
    training = cfg.data["training"]
    setup = cfg.setup()
    device = torch.device(training["device"])
    train_folds = setup.train_folds(fold)
    scale = setup.n_folds / len(train_folds)  # training events -> yields of the full sample

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_train = {p: np.isin(events[p]["fold"], train_folds) for p in cfg.processes}
    dim = events[cfg.processes[0]]["x"].shape[1]
    head = GatoHead(n_cats, dim, temperature=training["t_initial"], simplex=feature_module.is_simplex(cfg.data["features"]),
                    simplex_margin=training["simplex_margin"])
    if training["init"] == "data":
        initialise_on_data(head, {p: events[p]["x"][in_train[p]] for p in cfg.processes}, cfg.signals, cfg.backgrounds, rng)
    head.to(device)

    x = {p: torch.from_numpy(events[p]["x"][in_train[p]]).to(device) for p in cfg.processes}
    w = {p: torch.from_numpy(scale * events[p]["w"][in_train[p]]).to(device, torch.float32) for p in cfg.processes}
    # index of the reference bin of every event, from its fine bin
    starts = ev.edge_indices(setup.fine_edges, setup.reference_edges)
    reference_of_fine = np.searchsorted(starts, np.arange(setup.n_fine), side="right") - 1
    m = {p: torch.from_numpy(reference_of_fine[events[p]["fine"][in_train[p]]]).long().to(device) for p in cfg.processes}

    history = fit_head(
        head, x, w, m, len(setup.reference_edges) - 1, cfg.loss_config(var_factor=1.0 / scale),
        epochs=training["epochs"], lr=training["lr"], lr_final=training["lr_final"], t_initial=training["t_initial"],
        t_final=training["t_final"], chunk_size=training["chunk_size"],
    )
    return head.cpu(), history


def evaluate_head(cfg, events, params, fold):
    """Hard categories of the head parameters ``params`` of ``fold``: merging of the failing categories, then the
    figures on the training folds and on the held-out fold, with the reference bins and with a finer binning."""
    setup = cfg.setup()
    n_components = len(params["means"])
    components = {p: ev.assign_components(events[p]["x"], params) for p in cfg.processes}
    mapping, n_merges = ev.merge_failing(events, components, n_components, fold, setup)
    assign = ev.relabel(components, mapping)
    n = int(mapping.max()) + 1
    t_rule = ev.templates(events, assign, n, setup, ev.rule_folds(setup, fold))
    t_train = ev.templates(events, assign, n, setup, setup.train_folds(fold))
    t_held = ev.templates(events, assign, n, setup, [fold])
    t_all = ev.templates(events, assign, n, setup)

    binnings = {"reference": [setup.reference_edges] * n}
    if setup.n_fine > len(setup.reference_edges) - 1:
        binnings["refined"] = ev.refine_edges(t_train, t_rule, setup, cfg.data["training"]["refine_eps"])
    result = dict(category_of_component=mapping, n_categories=n, n_merges=n_merges)
    for name, edges in binnings.items():
        check = ev.rule_check(t_all, edges, setup)
        result[name] = dict(
            edges=edges, train=ev.figures(t_train, edges, setup), heldout=ev.figures(t_held, edges, setup),
            rule_ok_all_events=all(c["ok"].all() and len(c["ok"]) >= setup.min_bins for c in check),
        )
    result["categories"] = [
        dict(background=t_all["B"][i].sum(), **{s: t_all[s][i].sum() for s in cfg.signals}) for i in range(n)
    ]
    return result


def categories_of(x, fold_of_event, fold_models):
    """Category of every event from the model of its fold."""
    out = np.full(len(x), -1, dtype=np.int64)
    for model in fold_models:
        rows = fold_of_event == model["fold"]
        if not rows.any():
            continue
        mapping = np.asarray(model["category_of_component"])
        components = ev.assign_components(x[rows], model, allowed=mapping >= 0)
        out[rows] = mapping[components]
    return out


def crossfit_figures(cfg, events, fold_models):
    """Figures and rule check of the templates of all events, each categorised by the head of its fold, with the
    reference bins. Categories of the same number (purity rank) are added over the folds."""
    setup = cfg.setup()
    n = max(m["n_categories"] for m in fold_models)
    assign = {p: categories_of(events[p]["x"], events[p]["fold"], fold_models) for p in cfg.processes}
    t = ev.templates(events, assign, n, setup)
    edges = [setup.reference_edges] * n
    check = ev.rule_check(t, edges, setup)
    return dict(
        edges=edges,
        figures=ev.figures(t, edges, setup),
        rule_ok=all(c["ok"].all() for c in check),
        same_number_of_categories=len({m["n_categories"] for m in fold_models}) == 1,
        categories=[dict(background=t["B"][i].sum(), worst_unc=check[i]["unc"].max(),
                         **{s: t[s][i].sum() for s in cfg.signals}) for i in range(n)],
    )


def _model_file(cfg, n_cats, fold_models):
    return dict(
        format=MODEL_FORMAT,
        n_requested=n_cats,
        features=cfg.data["features"],
        selection=cfg.data["selection"],
        split=cfg.data["split"],
        signals=cfg.signals,
        backgrounds=cfg.backgrounds,
        fit_variable=cfg.data["fit_variable"],
        folds=fold_models,
    )


def run(cfg, events, out_dir, categories=None, seeds=None, overwrite=False, log=print):
    """All trainings (numbers of categories x folds x seeds), their evaluation, the choice of the best seed per fold and
    the cross-fitted figures. Writes ``runs/*.json``, ``model_n<k>.json``, ``summary.json`` and the resolved
    configuration ``config.json`` into ``out_dir``."""
    training = cfg.data["training"]
    categories = list(categories or training["categories"])
    seeds = list(seeds if seeds is not None else training["seeds"])
    data_module.check_events(cfg, events, log=lambda *args: None)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not overwrite:
        raise FileExistsError(f"{out_dir} already holds results; choose another directory or use overwrite")
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    _write_json(os.path.join(out_dir, "config.json"), cfg.data)

    summary = {}
    for n_cats in categories:
        chosen, per_fold = [], []
        for fold in range(cfg.n_folds):
            results = []
            for seed in seeds:
                head, history = train_head(cfg, events, n_cats, fold, seed)
                params = head.parameters_dict()
                result = dict(n_requested=n_cats, fold=fold, seed=seed, final_loss=history[-1][0],
                              final_penalty=history[-1][1], **params)
                result.update(evaluate_head(cfg, events, params, fold))
                _write_json(os.path.join(out_dir, "runs", f"n{n_cats}_fold{fold}_s{seed}.json"), result)
                ref = result["reference"]
                log(f"n={n_cats} fold {fold} seed {seed}: loss {result['final_loss']:.4f} | categories "
                    f"{result['n_categories']} | F train {ref['train']['F']:.3f} held-out {ref['heldout']['F']:.3f}")
                results.append(result)
            best = max(results, key=lambda r: r["reference"]["train"]["Z_geo"])
            held = np.array([r["reference"]["heldout"]["F"] for r in results])
            per_fold.append(dict(
                fold=fold, best_seed=best["seed"], heldout_F_best=best["reference"]["heldout"]["F"],
                heldout_F_mean=held.mean(),
                heldout_F_sem=held.std(ddof=1) / np.sqrt(len(held)) if len(held) > 1 else None,
            ))
            model = {k: best[k] for k in ("fold", "seed", "means", "scale_tril", "log_mixture_weights",
                                          "category_of_component", "n_categories")}
            model["reference_edges"] = best["reference"]["edges"]
            if "refined" in best:
                model["refined_edges"] = best["refined"]["edges"]
            chosen.append(model)
        _write_json(os.path.join(out_dir, f"model_n{n_cats}.json"), _model_file(cfg, n_cats, chosen))
        summary[str(n_cats)] = dict(folds=per_fold, crossfit=crossfit_figures(cfg, events, chosen))

        cross = summary[str(n_cats)]["crossfit"]
        limits = "  ".join(f"{k} {v:.3f}" for k, v in cross["figures"].items() if k.startswith("r_"))
        log(f"n={n_cats} all events, best seed per fold: F {cross['figures']['F']:.3f}  {limits}  "
            f"rule {'ok' if cross['rule_ok'] else 'FAILS'}")
        if not cross["same_number_of_categories"]:
            log(f"WARNING n={n_cats}: the folds ended with different numbers of categories; adding them by rank may not "
                "be meaningful, prefer a smaller n")
    _write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def apply_model(model, table):
    """Categories of the events of ``table`` (dict column -> array) with a ``model_n<k>.json`` dict. Returns
    (category, fold); the category is -1 for events that fail the selection."""
    if model.get("format") != MODEL_FORMAT:
        raise ValueError(f"unknown model format {model.get('format')}")
    n = len(table[model["split"]["column"]])
    fold = data_module.folds_of(table[model["split"]["column"]], model["split"])
    keep = data_module.selection_mask(table, model["selection"], n)
    fit = model["fit_variable"]
    if fit is not None and fit["column"] in table and fit.get("outside") == "drop":
        edges = fit["reference_edges"]
        value = np.asarray(table[fit["column"]], dtype=np.float64)
        keep &= (value >= edges[0]) & (value < edges[-1])
    category = np.full(n, -1, dtype=np.int64)
    if keep.any():
        x = feature_module.build(model["features"], {c: np.asarray(v)[keep] for c, v in table.items()})
        category[keep] = categories_of(x, fold[keep], model["folds"])
    return category, fold


def model_columns(model):
    """Columns ``apply_model`` needs."""
    columns = feature_module.required_columns(model["features"]) + [model["split"]["column"]]
    columns += [cut[0] for cut in model["selection"]]
    fit = model["fit_variable"]
    if fit is not None and fit.get("outside") == "drop":
        columns.append(fit["column"])
    return list(dict.fromkeys(columns))
