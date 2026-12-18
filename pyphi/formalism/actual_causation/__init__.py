"""Actual causation formalisms.

Holds the AC compute algorithms (:mod:`.compute`) and the registered
``AC2019Formalism`` and ``AC4Formalism`` objects. The data layer (``Transition`` /
``TransitionSystem``) lives in :mod:`pyphi.actual`, which dispatches its
public functions through this package.
"""

from __future__ import annotations

from pyphi.formalism.base import ACTUAL_CAUSATION_FORMALISM_REGISTRY

from .compute import account_distance
from .compute import partitioned_repertoire_schemes
from .compute import probability_distance
from .formalism import AC2019Formalism
from .iit4 import AC4Formalism

ACTUAL_CAUSATION_FORMALISM_REGISTRY.register("AC_2019", AC2019Formalism())
ACTUAL_CAUSATION_FORMALISM_REGISTRY.register("AC_4_0", AC4Formalism())

__all__ = [
    "AC4Formalism",
    "AC2019Formalism",
    "account_distance",
    "partitioned_repertoire_schemes",
    "probability_distance",
]
