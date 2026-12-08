"""GATO categorisation: signal categories learned as a Gaussian mixture in the space of classifier outputs, optimising
the expected significance (the method of gato-hep, https://github.com/FloMau/gato-hep, in PyTorch; LICENSE.gato-hep).

Command line: ``ml_gato`` (``ml_pytorch.gato.cli``). Documentation: docs/gato.md. As a library:

* ``load_config`` / ``Config``, ``load_events`` / ``prepare_process``: configuration and events;
* ``run``: cross-fitted training and evaluation; ``apply_model``: categories of new events;
* ``GatoHead``, ``gato_loss``, ``fit_head``: the building blocks, to be used on tensors of your own.
"""

from ml_pytorch.gato.config import Config, load_config
from ml_pytorch.gato.data import load_events, prepare_process
from ml_pytorch.gato.head import GatoHead
from ml_pytorch.gato.loss import GatoLossConfig, exclusion_z2, gato_loss
from ml_pytorch.gato.pipeline import apply_model, run
from ml_pytorch.gato.training import fit_head, initialise_on_data

__all__ = [
    "Config",
    "load_config",
    "load_events",
    "prepare_process",
    "run",
    "apply_model",
    "GatoHead",
    "GatoLossConfig",
    "gato_loss",
    "exclusion_z2",
    "fit_head",
    "initialise_on_data",
]
