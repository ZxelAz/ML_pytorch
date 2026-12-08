# GATO categorisation

`ml_pytorch.gato` learns signal categories from the outputs of an already trained classifier. Instead of cutting on
the scores, each category is a Gaussian component in score space, and the parameters of the components are trained to
maximise the expected significance, with the statistical uncertainty of the background included. It is a PyTorch
implementation of the method of [gato-hep](https://github.com/FloMau/gato-hep) (MIT licence, see
`ml_pytorch/gato/LICENSE.gato-hep`); TensorFlow is not needed.

It works for any analysis that can give, for every event, the classifier outputs, a weight and an event number:
any number of signal and background processes, binary or multiclass classifiers, with or without a variable fitted
inside the categories. The classifier itself is not trained or changed.

## Before you start

* **Use out-of-fold scores.** Every event must be scored by a classifier that was not trained on it (k-fold
  training, or events kept out of the training). Categories optimised on training events look much better than they
  are.
* **Weights must be expected yields** (cross section, luminosity, generator weights normalised).
* **Respect blinding.** The background template must not contain data you are not allowed to look at.
* **The numbers are estimates.** They come from templates with the background statistical uncertainty only, without
  systematic uncertainties or floating background normalisations. Check the final categories in your real fit.

## Quick start

Copy one of the examples and edit the paths and column names:

* [`configs/gato/example_multiclass_fit_variable.yml`](../configs/gato/example_multiclass_fit_variable.yml):
  two signals, multiclass scores, a mass fitted inside every category;
* [`configs/gato/example_binary_counting.yml`](../configs/gato/example_binary_counting.yml): one binary score, one
  bin per category.

```bash
ml_gato train -c my_gato.yml -o /path/to/output
ml_gato apply -m /path/to/output/model_n3.json -i events.parquet -o categories.parquet
```

`ml_gato` is available after `pip install -e .`; without reinstalling use `python -m ml_pytorch.gato.cli`.

A training on a few tens of thousands of events takes seconds on a CPU. The run time grows with the number of events,
of folds, of seeds and of category numbers.

## Input

`.parquet` or `.npz` files with flat columns (one number per event). `files` of a process may list files, glob
patterns, or directories (all parquet files below them). With PocketCoffea outputs point to the directory of one
region and one variation, otherwise all of them are read together.

| Key of a process | Meaning |
|---|---|
| `role` | `signal` or `background` (required) |
| `files` | input files (required) |
| `weight` | weight column or list of columns (their product); default: the top-level `weight` |
| `scale` | constant factor on the weight |
| `sum_genweights` | `.coffea` files: the weight is divided by `sum_genweights` of the dataset named in the file path |
| `selection` | further cuts for this process only (not part of the model used by `apply`) |
| `prefix` | npz only: the key of column `c` is `prefix + c` |

Relative paths are relative to the directory of the config file.

## Configuration

Unknown keys are an error. The examples show every section; these are the defaults and the choices.

**`features`** — what the categories are drawn in:

| `type` | Keys | Features |
|---|---|---|
| `discriminant` | `signal`, optional `background`, `u_min` (0), `u_max` (4) | log10(signal / background) mapped from [`u_min`, `u_max`] to [0, 1], and the fraction of every further signal |
| `scores` | `columns`: all softmax scores but one | the scores themselves; centres stay on the simplex |
| `columns` | `columns`, optional `ranges` | any variables, mapped to [0, 1] |

Score columns of `discriminant` and `scores` must lie in [0, 1]; remove padded events (e.g. -999) with the
`selection`. `discriminant` is a good default: it resolves the high-score region, which raw scores squeeze against 1. Check that
`u_max` and `u_min` cover your scores, because everything beyond them is one point.

**`fit_variable`** — `column`, `reference_edges` (the bins used while training), and `fine_step` or `fine_edges`
(candidate edges for the finer binning derived afterwards). Without the section every category is one bin.

**`split`** — the fold of an event is `(event // divisor) % folds`. Defaults: `column: event`, `folds: 2`,
`divisor: 1`.

**`figure_of_merit`** — `targets` is a list of signals, or a mapping from a name to a list of signals that are added
(default: every signal on its own). The loss maximises the geometric mean of their significances. `floating: true`
(two or more signals) accounts for the other signal strengths being free.

**`rule`** — `min_yield` (1.0), `max_rel_unc` (0.30), `min_bins` (3; 1 without a fit variable) and `check_on`
(`all`). Categories that fail are merged. With `check_on: all` the check uses all events, including the held-out
ones, which is what the final templates need; `train` keeps the held-out events entirely unused, and the final
templates may then fail the rule (reported as `rule_ok`).

**`training`**

| Key | Default | Meaning |
|---|---|---|
| `categories` | `[3]` | numbers of categories to try |
| `seeds` | `[0, 1, 2, 3, 4]` | independent trainings |
| `epochs`, `lr`, `lr_final` | 800, 0.05, 0.001 | full-batch epochs, cosine learning-rate schedule |
| `t_initial`, `t_final` | 1.0, 0.05 | temperature of the soft assignment (exponential schedule) |
| `penalty_weight`, `target_unc` | 1.0, 0.27 | penalty on bins above this relative background uncertainty |
| `init` | `data` | start the centres on events, or `random` |
| `chunk_size` | none | accumulate the gradient over chunks, for large samples |
| `device` | `cpu` | torch device |
| `refine_eps` | 0.01 | price of an additional bin in the finer binning |

## How it is trained and evaluated

The head of fold h is trained on all other folds and evaluated on fold h. For each number of categories and each fold,
the seed with the best figure of merit **on its training events** is kept. In `apply`, and in the combined numbers,
every event gets the categories of the head of its own fold, so all events can be used in the fit.

Categories are numbered by decreasing signal purity, and category i of the different folds is added. Check that they
correspond (similar yields in `summary.json`, similar edges in the model file). With many categories they often do
not; the program warns if the folds end with different numbers of categories.

## Output

| File | Content |
|---|---|
| `summary.json` | per number of categories: held-out figures of every fold (best seed, mean over seeds) and the figures, yields and rule check of the combined templates (`crossfit`) |
| `model_n<k>.json` | the chosen head of every fold and what `apply` needs to compute the features; also `refined_edges` per category |
| `runs/n<k>_fold<h>_s<seed>.json` | every training with its figures on training and held-out events |
| `config.json` | the configuration with all defaults |

`r_<name>` is the expected 95 % CL limit on the signal strength with the other signals fixed (lower is better),
`r_<signal>_float` the approximation with the others free, `r_inclusive` the limit on all signals scaled together, and
`F` the geometric mean of the `r` of the signals. Combined figures are quoted with the reference bins.

`apply` writes the event number, `gato_fold` and `gato_category` (-1: fails the selection), in the row order of the
sorted input files, plus the columns given with `--keep`. Building histograms and datacards from them is up to the
analysis.

## Use as a library

```python
from ml_pytorch.gato import Config, prepare_process, run

cfg = Config({...})  # the same dictionary as the YAML file; "files" is only used by load_events
events = {name: prepare_process(cfg, name, columns_of[name]) for name in cfg.processes}  # dicts column -> array
summary = run(cfg, events, "output")
```

`GatoHead`, `gato_loss` and `fit_head` can be used on their own tensors.

## Things to know

* **Use several seeds.** The optimisation is sensitive: even a change of float rounding can move a single seed to
  a different solution. Compare the spread over seeds with any difference you want to claim.
* The spread over seeds does not include the statistical uncertainty of your samples; compare the folds too.
* Small background samples are the usual limit. If everything is merged into few categories, loosen the preselection
  or use coarser reference bins.
* The method has been used on one analysis (boosted HH→4b, mass fit). Other setups are covered by tests on
  synthetic data only, and training on a GPU has not been tested.

## Tests

```bash
python tests/gato/test_head_loss.py   # head and loss against reference values of a TensorFlow implementation
python tests/gato/test_evaluate.py    # merging, limits and binning against reference values
python tests/gato/test_pipeline.py    # end to end on synthetic analyses
```
