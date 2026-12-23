"""Track-2 runtime with locked local kernels and explicitly bound dependencies."""
from importlib import import_module
from pathlib import Path
import sys


_WORKTREE = Path(__file__).resolve().parents[2]
_LOCAL_EXPERIMENTS = _WORKTREE / 'experiments'
_DEPENDENCIES = (
    Path('/home_new/xzf/scheme1_decoupled_anchor_20261209'),
    Path('/home/xzf/Code/phase0-3'),
)

# Bind both local packages before historical dependencies can resolve an
# identically named package. This is the Stage-1 preflight import order.
_namespace = import_module('experiments')
_namespace.__path__ = [str(_LOCAL_EXPERIMENTS)]
__path__ = [str(_LOCAL_EXPERIMENTS / 'mdmt_t2_perturbation_response')]
_native_package = import_module('experiments.va_hat_20261220')
if list(_native_package.__path__) != [str(_LOCAL_EXPERIMENTS / 'va_hat_20261220')]:
    raise RuntimeError('EXP094 must resolve to the locked local worktree')
_native_package.__path__ = [str(_LOCAL_EXPERIMENTS / 'va_hat_20261220')]
_namespace.__path__ = [str(path / 'experiments') for path in _DEPENDENCIES] + [str(_LOCAL_EXPERIMENTS)]
# The START PYTHONPATH also covers non-experiments historical imports.
# A direct script prepends the worktree before importing this package.
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))
