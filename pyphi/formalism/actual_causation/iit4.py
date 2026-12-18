"""Experimental IIT 4.0-style actual causation on a specified transition.

Both directions compare the same forward likelihoods. The observed past
and present are fixed. Only the intact selectivity and the side that
must disintegrate depend on the direction. The system calculation uses
the full pair directly, independently of the search for links.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import fsum
from math import log2
from typing import ClassVar

from pyphi import conf
from pyphi import numerics
from pyphi import resolve_ties
from pyphi import utils
from pyphi._progress import tqdm
from pyphi._units import NonemptySubsets
from pyphi._units import Seen
from pyphi._units import unit_groups
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.models import AcRepertoireIrreducibilityAnalysis
from pyphi.models import AcSystemIrreducibilityAnalysis
from pyphi.models import CausalLink
from pyphi.models import DirectedJointPartition
from pyphi.models import JointPartition
from pyphi.models import NullResultReason
from pyphi.models import Part
from pyphi.models import _null_ac_ria
from pyphi.models import _null_ac_sia
from pyphi.partition import all_joint_partitions

from . import _probability
from . import compute


def _check_options(allow_neg=False):
    if allow_neg:
        raise ValueError(
            "AC_4_0 only admits positive contributions. Set allow_neg=False."
        )
    ac = config.formalism.actual_causation
    if (
        ac.alpha_measure,
        ac.mechanism_partition_scheme,
        ac.partitioned_repertoire_scheme,
    ) != ("PMI", "JOINT_PARTITION_ALL", "PRODUCT"):
        raise ValueError(
            "AC_4_0 requires PMI, JOINT_PARTITION_ALL and PRODUCT. "
            "The formalism applies ordinary selectivity to the forward log ratio."
        )


def _cut_ria(partition, *, transition, direction, probability, selectivity):
    # Keep the analysis in mechanism/purview order. For the forward TPM
    # each block must instead be ordered as (past inputs, present outputs).
    forward = partition
    if direction is Direction.CAUSE:
        forward = JointPartition(*(Part(p.purview, p.mechanism) for p in partition))
    cut = _probability.for_ratio(
        transition.partitioned_probability,
        Direction.EFFECT,
        forward,
        partitioned_repertoire_scheme=compute._partitioned_repertoire_product,
    )
    # A compatible observed input occurs in every uniform average.
    # Each severed source costs at most log2(k) bits per receiver, even
    # for a multi-state *cause* purview. Count potential pairs, not CM ones.
    sizes = transition.substrate.factored_tpm.alphabet_sizes
    n_outputs = len(forward.purview)
    capacity = fsum(
        (n_outputs - len(p.purview)) * log2(sizes[i])
        for p in forward
        for i in p.mechanism
    )
    if probability <= cut:
        gain = 0.0
    elif isinstance(probability, Decimal) or isinstance(cut, Decimal):
        gain = _probability.log_ratio(probability, cut, weighted=False)
    else:
        gain = log2(probability) - log2(cut)
    if numerics.is_zero(gain):
        gain = 0.0
    alpha = float(selectivity) * gain
    return gain, AcRepertoireIrreducibilityAnalysis(
        state=transition.mechanism_state(direction),
        direction=direction,
        mechanism=partition.mechanism,
        purview=partition.purview,
        partition=partition,
        probability=probability,
        partitioned_probability=cut,
        selectivity=selectivity,
        partition_capacity=capacity,
        node_labels=transition.node_labels,
        alpha=alpha,
        reasons=[] if alpha else [NullResultReason.REDUCIBLE_OVER_PARTITION],
    )


def _mip(transition, direction, mechanism, purview, *, options=None):
    if not mechanism or not purview:
        return _null_ac_ria(
            transition.mechanism_state(direction),
            direction,
            mechanism,
            purview,
            reasons=[
                NullResultReason.EMPTY_PURVIEW
                if not purview
                else NullResultReason.NO_POSITIVE_ALPHA
            ],
            node_labels=transition.node_labels,
        )
    past, present = direction.order(mechanism, purview)
    probability = _probability.for_ratio(
        transition.probability, Direction.EFFECT, past, present
    )
    # The existing cause repertoire normalizes products of per-receiver
    # likelihoods across past states under the uniform intervention prior.
    selectivity = probability
    if direction is Direction.CAUSE:
        selectivity = _probability.for_ratio(
            transition.probability, direction, mechanism, purview
        )
    cuts = all_joint_partitions(mechanism, purview, transition.node_labels)
    params = {
        "transition": transition,
        "direction": direction,
        "probability": probability,
        "selectivity": selectivity,
    }
    if options is not None and options["progress"]:
        cuts = tqdm(cuts, desc=f"Evaluating {direction} partitions")
    if options is not None and options["parallel"]:
        candidates = compute._partition_analyses(
            cuts, params, {**options, "progress": False}, evaluator=_cut_ria
        )
    else:
        candidates = (_cut_ria(cut, **params) for cut in cuts)

    # The intact weight is constant across partitions. Compare gains per
    # unit capacity before weighting to preserve the ordering for rare states.
    def normalized(item):
        gain, ria = item
        return gain / ria.partition_capacity if ria.partition_capacity else 0.0

    minima = resolve_ties._ac_score_ties(candidates, maximize=False, key=normalized)
    # An exactly lossless cut proves reducibility. Dividing a small
    # positive gain by a large capacity can put it within tolerance of
    # zero without making its raw loss zero.
    lossless = tuple(item for item in minima if item[0] == 0.0)
    strongest = lossless or resolve_ties._ac_score_ties(
        minima, maximize=True, key=lambda item: item[0]
    )
    tied = tuple(ria for _, ria in strongest)
    winner = min(tied, key=lambda r: r.partition.lex_key())
    winner.set_partition_ties(tied)
    return winner


def _link(mechanism, *, transition, direction, purviews=None, allow_neg=False):
    _check_options(allow_neg)
    candidates = AC4Formalism.potential_purviews(
        transition, direction, mechanism, purviews
    )
    rias = (_mip(transition, direction, mechanism, p) for p in candidates)
    tied = resolve_ties._ac_alpha_ties((r for r in rias if r), maximize=True)
    if not tied:
        reason = (
            NullResultReason.NO_POSITIVE_ALPHA
            if candidates
            else NullResultReason.NO_PURVIEWS
        )
        return CausalLink(
            _null_ac_ria(
                transition.mechanism_state(direction),
                direction,
                mechanism,
                None,
                reasons=[reason],
                node_labels=transition.node_labels,
            )
        )
    # Canonical representative for indexing only. Keep even nested maxima.
    return CausalLink(tied[0], tuple(r.purview for r in tied), purview_ties=tied)


@dataclass(frozen=True)
class AC4Formalism:
    """Experimental forward, selectivity-weighted actual causation."""

    name: ClassVar[str] = "AC_4_0"
    compatible_measures: ClassVar[frozenset[str]] = frozenset({"PMI"})

    @staticmethod
    def potential_purviews(transition, direction, mechanism, purviews):
        """Enumerate all opposite-side subsets, including tied extensions."""
        if not mechanism:
            return ()
        indices = transition.purview_indices(direction)
        if purviews is None:
            return NonemptySubsets(indices) if indices else ()
        if isinstance(purviews, NonemptySubsets):
            eligible = tuple(sorted(set(indices).intersection(purviews.units)))
            return NonemptySubsets(eligible) if eligible else ()
        return utils.explicit_subsets(indices, purviews)

    def evaluate_mechanism(self, transition, direction, mechanism, purview, **kwargs):
        """Find the normalized minimum partition of one observed pair."""
        _check_options(kwargs.get("allow_neg", False))
        return _mip(transition, direction, mechanism, purview)

    def evaluate_causal_link(self, transition, direction, mechanism, **kwargs):
        """Return a single directional link with every maximizing purview."""
        return _link(mechanism, transition=transition, direction=direction, **kwargs)

    def evaluate_account(self, transition, direction=Direction.BIDIRECTIONAL, **kwargs):
        """Maximize each direction independently, including on reducible transitions."""
        _check_options(kwargs.pop("allow_neg", False))
        seen: Seen = {}
        return compute._account(
            transition,
            direction,
            mechanisms=unit_groups(
                transition._coerce_units, kwargs.pop("mechanisms", None), seen
            ),
            purviews=unit_groups(
                transition._coerce_units, kwargs.pop("purviews", None), seen
            ),
            link_evaluator=_link,
            **kwargs,
        )

    def evaluate_system(self, transition, direction=Direction.BIDIRECTIONAL, **kwargs):
        """Compute 𝒜 from separate directional MIPs before unfolding links."""
        _check_options()
        if not transition.cause_indices or not transition.effect_indices:
            return _null_ac_sia(
                transition, direction, reasons=[NullResultReason.NO_SYSTEM]
            )
        options = conf.parallel_kwargs(
            dict(config.infrastructure.parallel_partition_evaluation), **kwargs
        )
        directions = (
            Direction.both() if direction is Direction.BIDIRECTIONAL else (direction,)
        )
        results = {
            d: _mip(
                transition,
                d,
                transition.mechanism_indices(d),
                transition.purview_indices(d),
                options=options,
            )
            for d in directions
        }
        # numerics: exact — 𝒜 is the smaller raw score. Partition ties use tolerance.
        limiting = min(results.values(), key=lambda r: r.alpha)
        return AcSystemIrreducibilityAnalysis(
            alpha=limiting.alpha,
            direction=direction,
            cause=results.get(Direction.CAUSE),
            effect=results.get(Direction.EFFECT),
            partition=DirectedJointPartition(
                limiting.direction, limiting.partition, transition.node_labels
            ),
            before_state=transition.before_state,
            after_state=transition.after_state,
            size=len(transition),
            node_indices=transition.node_indices,
            cause_indices=transition.cause_indices,
            effect_indices=transition.effect_indices,
            node_labels=transition.node_labels,
        )
