"""Experimental AC_4_0 scoring on observed transitions."""

from decimal import Decimal
from math import log2

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi import serialize
from test.conftest import IIT_4_CONFIG

C, E = Direction.both()
AB = (0, 1)


@pytest.fixture(autouse=True)
def _ac4():
    with (
        IIT_4_CONFIG,
        config.override(
            {
                "actual_causation.version": "AC_4_0",
                "progress_bars": False,
                "parallel": False,
            }
        ),
    ):
        yield


def _gate(x, fn):
    """A binary gate with all inputs observed and the sole output on."""
    n = len(x)
    dims = (2,) * (n + 1)
    tpm = np.full((*dims, n + 1), 0.5)
    for z in np.ndindex(dims[:-1]):
        tpm[(*z, slice(None), n)] = fn(*z)
    return actual.Transition(Substrate(tpm), (*x, 0), (*x, 1), tuple(range(n)), (n,))


def test_shared_or_and_and_independent_accounts(monkeypatch):
    # Figs 6, 16A and A1B. A lossless diagonal cut preserves the forward
    # likelihood, even though the 2019 posterior changes from 1/2 to 4/9.
    t = actual.Transition(examples.actual_causation_substrate(), (1, 0), (1, 0), AB, AB)
    with config.override({"actual_causation.version": "AC_2019"}):
        assert actual.sia(t).alpha == pytest.approx(log2(9 / 8))
        assert len(actual.account(t)) == 5
    assert len(actual.account(t)) == 4
    from pyphi.formalism.actual_causation import compute

    def fail(*args, **kwargs):
        pytest.fail("transition Alpha must not unfold the account")

    monkeypatch.setattr(compute, "_account", fail)
    s = actual.sia(t)
    assert s.cause.alpha == s.effect.alpha == s.alpha == 0
    assert s.cause.probability == s.cause.partitioned_probability == 1
    assert s.cause.selectivity == 0.5
    assert s.effect.selectivity == 1
    assert s.partition.removed_edges() == {(0, 1), (1, 0)}
    assert {a.partition.direction for a in s.partition_ties} == {C, E}


def test_threshold_cause_and_tied_alternatives():
    # Figure 8A. Three of the five successful states contain each pair.
    t = _gate((1, 1, 1, 0), lambda *x: sum(x) >= 3)
    cause = t.find_actual_cause((4,))
    assert cause.extended_purview == ((0, 1), (0, 2), (1, 2))
    assert cause.alpha == pytest.approx(3 / 5 * log2(12 / 5))
    assert cause.ria.selectivity == pytest.approx(3 / 5)
    assert cause.ria.probability == 0.75
    assert cause.ria.partitioned_probability == 5 / 16
    assert t.find_mip(C, (4,), (0, 1, 2)).alpha == pytest.approx(2 / 5 * log2(16 / 5))
    assert len(actual.directed_account(t, C)) == 1
    fixed = actual.Transition(
        t.substrate, t.before_state, t.after_state, (0, 1, 2), (4,)
    )
    assert fixed.find_actual_cause((4,)).purview == (0, 1, 2)
    assert actual.sia(fixed).alpha == 3


def test_gated_parity_asymmetry_and_full_pair():
    t = _gate((1, 1, 1, 1), lambda a, b, c, d: a & (b ^ c ^ d))
    s = actual.sia(t)
    assert s.cause.alpha == s.alpha == 0.5
    assert s.effect.alpha == 1
    assert t.find_actual_cause((4,)).purview == (0,)
    assert t.find_actual_cause((4,)).alpha == 1
    assert t.find_actual_effect(t.cause_indices).purview == (4,)
    for direction, result in ((C, s.cause), (E, s.effect)):
        one = actual.sia(t, direction)
        assert one.alpha == result.alpha
        assert one.partition.direction is direction
        assert t.find_mip(direction, result.mechanism, result.purview) == result


def test_background_and_nested_ties():
    # A copies itself. The next X is the conjunction of the two inputs.
    a, x = np.indices((2, 2))
    sub = Substrate(np.stack([a, a & x], axis=-1).astype(float), node_labels=("A", "X"))
    t = actual.Transition(sub, (1, 1), (1, 1), AB, AB)
    link = t.find_actual_effect(("A",))
    assert link.extended_purview == ((0,), AB)
    assert [r.selectivity for r in link.purview_ties] == [1, 0.5]
    assert [r.partitioned_probability for r in link.purview_ties] == [0.5, 0.125]
    assert t.find_mip(E, (0,), (1,)).alpha == 0.5
    assert actual.sia(actual.Transition(sub, (1, 1), (1, 1), (0,), (1,))).alpha == 1
    restored = serialize.loads(serialize.dumps(actual.account(t)))
    tied = restored[E, (0,)].purview_ties
    assert [r.selectivity for r in tied] == [1, 0.5]
    assert [r.partition_capacity for r in tied] == [1, 2]
    with config.override({"actual_causation.version": "AC_2019"}):
        assert t.find_actual_effect((0,)).extended_purview == (AB,)


def test_preceding_background_value_even_when_observed_output_changes():
    # X'=A AND NOT X. The next X is on but the fixed input X was off.
    a, x = np.indices((2, 2))
    sub = Substrate(np.stack([a, a & (1 - x)], axis=-1).astype(float))
    t = actual.Transition(sub, (1, 0), (1, 1), (0,), (1,))
    s = actual.sia(t)
    assert s.effect.selectivity == s.cause.selectivity == 1
    assert s.alpha == 1


def test_distinct_directional_cuts_and_normalization():
    # B copies A, C is a 70%-reliable copy. The effect requires a full
    # cut, whereas the cause MIP severs only the connection to C.
    sub = Substrate([[0, 0.3], [1, 0.7], [0, 0.3], [1, 0.7]])
    t = actual.Transition(sub, (1, 0), (1, 1), (0,), AB)
    s = actual.sia(t)
    assert s.effect.alpha == pytest.approx(0.7 * log2(2.8))
    assert s.cause.alpha == s.alpha == pytest.approx(log2(1.4))
    assert s.cause.selectivity == 1
    assert s.partition.removed_edges() == {(0, 1)}
    assert s.effect.partition_capacity == 2
    assert s.cause.partition_capacity == 1


def test_largest_raw_wins_normalized_tie():
    t = _gate((1, 1), lambda a, b: a & b)
    s = actual.sia(t)
    assert s.effect.alpha == s.cause.alpha == s.alpha == 2
    assert s.effect.normalized_alpha == 1
    assert s.effect.partition_ties is None
    assert {r.partition.direction for r in s.partition_ties} == {E, C}


def test_zero_loss_retains_all_partition_evidence():
    t = _gate((1, 1), lambda a, b: a | b)
    s = actual.sia(t)
    assert not s
    assert s.cause.alpha == pytest.approx(log2(4 / 3) / 3)
    for result in (s, serialize.loads(serialize.dumps(s))):
        assert len(result.effect.partition_ties) == 2
        assert {a.partition.removed_edges() for a in result.partition_ties} == {
            frozenset({(0, 2)}),
            frozenset({(1, 2)}),
        }
        assert result.effect.selectivity == 1
        assert result.cause.selectivity == pytest.approx(1 / 3)


def test_sparse_constant_extension_and_explicit_scope():
    sub = Substrate([[0, 1], [1, 1], [0, 1], [1, 1]], cm=np.array([[1, 0], [0, 0]]))
    t = actual.Transition(sub, (1, 0), (1, 1), (0,), AB)
    assert t.potential_purviews(E, (0,)) == [(0,), (1,), AB]
    assert t.find_actual_effect((0,)).extended_purview == ((0,), AB)
    it = iter([(0,), AB, (0,)])
    account = actual.account(t, E, mechanisms=it, purviews=it)
    assert len(account) == 1
    assert account[0].extended_purview == ((0,), AB)
    assert not t.find_actual_effect((0,), purviews=[])


def test_heterogeneous_cut_capacity_uses_past_alphabets():
    # Ternary A and binary B. C is on only at 21. All cuts lose one
    # bit per unit of capacity, so the full cut wins both directions.
    dims = (3, 2, 2)
    c = np.zeros((*dims, 2))
    c[..., 0] = 1
    c[2, 1, :, :] = [0, 1]
    sub = Substrate(
        marginals=[np.full((*dims, 3), 1 / 3), np.full((*dims, 2), 0.5), c],
        state_space=((0, 1, 2), (0, 1), (0, 1)),
    )
    t = actual.Transition(sub, (2, 1, 0), (2, 1, 1), AB, (2,))
    s = actual.sia(t)
    for result in (s.cause, s.effect):
        assert result.partition_capacity == pytest.approx(log2(6))
        assert result.alpha == pytest.approx(log2(6))
        assert result.normalized_alpha == pytest.approx(1)


def test_rare_joint_observation_has_a_well_defined_cause():
    p = 1e-200
    sub = Substrate([[p, p], [0, 0], [0, 0], [0, 0]])
    t = actual.Transition(sub, (0, 0), (1, 1), AB, AB)
    s = actual.sia(t)
    assert isinstance(s.cause.probability, Decimal)
    assert s.cause.probability > 0
    assert s.cause.selectivity == 1
    assert s.cause.alpha == pytest.approx(4)
    assert serialize.loads(serialize.dumps(s)).cause.probability == s.cause.probability


def test_no_preventive_links_or_incompatible_variants():
    t = _gate((1,), lambda a: 0.1 if a else 0.9)
    assert not actual.account(t)
    assert not actual.sia(t)
    with pytest.raises(ValueError, match="allow_neg"):
        actual.account(t, allow_neg=True)
    with pytest.raises(ValueError, match="allow_neg"):
        t.find_actual_effect((0,), allow_neg=True)
    with (
        config.override(
            {"actual_causation.mechanism_partition_scheme": "JOINT_BIPARTITION"}
        ),
        pytest.raises(ValueError, match="JOINT_PARTITION_ALL"),
    ):
        actual.sia(t)


def test_workers_and_filters():
    t = _gate((1, 1, 1, 0), lambda *z: sum(z) >= 3)
    reference = actual.account(t)
    base = actual.sia(t)
    opts = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
    with config.override(
        parallel_distinction_evaluation=opts,
        parallel_partition_evaluation=opts,
        parallel_workers=2,
        parallel_backend="local",
    ):
        assert actual.account(t, parallel=True) == reference
        assert actual.sia(t, parallel=True) == base


def test_normalization_changes_a_unique_minimum():
    # 00, 01, 10, 11. The largest partitioned probability is 35/64,
    # but a cut giving 7/16 has smaller loss per severed pair.
    tpm = np.array([[[0.75, 0.5], [0, 0.75]], [[0.25, 0], [1, 1]]])
    t = actual.Transition(Substrate(tpm), (1, 1), (1, 1), AB, AB)
    s = actual.sia(t)
    assert s.effect.partitioned_probability == s.cause.partitioned_probability == 7 / 16
    assert s.cause.partition_ties is s.effect.partition_ties is None
    assert s.cause.selectivity == pytest.approx(8 / 11)
    assert s.effect.alpha == pytest.approx(log2(16 / 7))
    assert s.alpha == pytest.approx(8 / 11 * log2(16 / 7))


def test_distinct_criteria_within_one_transition():
    # Both A and B select the output, which selects only A as its cause.
    t = _gate((1, 1), lambda a, b: ((0, 0.5), (0.75, 1))[a][b])
    links = actual.account(t)
    assert links[C, (2,)].purview == (0,)
    assert links[E, (1,)].purview == (2,)
    assert links[E, (1,)].alpha == pytest.approx(0.75 * log2(0.75 / 0.5625))
    assert links[C, (2,)].alpha == pytest.approx(7 / 9 * log2(0.875 / 0.5625))


def test_lossless_cut_beats_a_near_zero_normalized_loss():
    # Independent receivers. Severing only the two cross connections
    # has zero cost. Also severing the weak copy has a positive raw cost.
    p = 1 - 3e-13
    sub = Substrate([[0, p], [1, p], [0, 1], [1, 1]])
    t = actual.Transition(sub, (1, 1), (1, 1), AB, AB)
    with config.override(precision=13):
        s = actual.sia(t)
        assert s.cause.alpha == s.effect.alpha == s.alpha == 0
        assert s.partition.removed_edges() == {(0, 1), (1, 0)}
