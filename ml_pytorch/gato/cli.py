"""Command line of the GATO categorisation.

    ml_gato train -c config.yml -o out_dir
    ml_gato apply -m out_dir/model_n3.json -i events.parquet -o categories.parquet

(``python -m ml_pytorch.gato.cli`` is the same without reinstalling the package.)
"""

import argparse
import json
import os

import numpy as np


def train(args):
    import torch

    from ml_pytorch.gato.config import load_config
    from ml_pytorch.gato.data import load_events
    from ml_pytorch.gato.pipeline import run

    cfg = load_config(args.config)
    if args.device:
        cfg.data["training"]["device"] = args.device
    if args.threads:
        torch.set_num_threads(args.threads)
    events = load_events(cfg)
    run(cfg, events, args.output, categories=args.categories, seeds=args.seeds, overwrite=args.overwrite)
    print(f"results in {args.output}")


def apply(args):
    from ml_pytorch.gato.data import expand_files, read_file
    from ml_pytorch.gato.pipeline import apply_model, model_columns

    if os.path.exists(args.output) and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; use --overwrite")
    with open(args.model) as f:
        model = json.load(f)
    columns = list(dict.fromkeys(model_columns(model) + args.keep))
    parts = [read_file(path, columns, args.prefix) for path in expand_files(args.input)]
    table = {c: np.concatenate([p[c] for p in parts]) for c in columns}
    category, fold = apply_model(model, table)

    out = {c: table[c] for c in dict.fromkeys([model["split"]["column"]] + args.keep)}
    out["gato_fold"], out["gato_category"] = fold, category
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    if args.output.endswith(".npz"):
        np.savez_compressed(args.output, **out)
    elif args.output.endswith(".parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table(out), args.output)
    else:
        raise ValueError("the output must be a .parquet or .npz file")
    values, counts = np.unique(category, return_counts=True)
    print("events per category (-1: not selected):", dict(zip(values.tolist(), counts.tolist())))
    print(f"written {args.output} (rows in the order of the sorted input files)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ml_gato", description="GATO categorisation of classifier outputs")
    commands = parser.add_subparsers(dest="command", required=True)

    t = commands.add_parser("train", help="train and evaluate the categories")
    t.add_argument("-c", "--config", required=True)
    t.add_argument("-o", "--output", required=True, help="output directory")
    t.add_argument("--categories", nargs="+", type=int, help="numbers of categories (default: from the config)")
    t.add_argument("--seeds", nargs="+", type=int, help="seeds (default: from the config)")
    t.add_argument("--device", help="torch device, e.g. cpu or cuda:0 (default: from the config)")
    t.add_argument("--threads", type=int, help="torch CPU threads")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(function=train)

    a = commands.add_parser("apply", help="assign the categories to events")
    a.add_argument("-m", "--model", required=True, help="model_n<k>.json of a training")
    a.add_argument("-i", "--input", nargs="+", required=True, help="parquet / npz files, globs or directories")
    a.add_argument("-o", "--output", required=True, help=".parquet or .npz file")
    a.add_argument("--prefix", default="", help="prefix of the keys of an npz input")
    a.add_argument("--keep", nargs="+", default=[], help="further input columns to copy to the output")
    a.add_argument("--overwrite", action="store_true")
    a.set_defaults(function=apply)

    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
