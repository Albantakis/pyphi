# Compare actual causation formalisms

The [actual causation tutorial](../tutorials/actual-causation.md) uses
`AC_2019`, the default. `AC_4_0` is an experimental adaptation of IIT 4.0
to a specified transition. It uses the observed states throughout. Its
version switch is independent of the IIT preset.

## Analyze the same observation twice

```python
from pyphi import actual, config, examples

t = actual.Transition(
    examples.actual_causation_substrate(),
    before_state=(1, 0),
    after_state=(1, 0),
    cause_indices=(0, 1),
    effect_indices=(0, 1),
)

with config.override({"actual_causation.version": "AC_2019"}):
    original = actual.sia(t)
    original_links = actual.account(t)

with config.override({"actual_causation.version": "AC_4_0"}):
    result = actual.sia(t)
    links = actual.account(t)
    cause = t.find_actual_cause(("OR",))

print(round(original.alpha, 6), len(original_links))  # 0.169925 5
print(result.cause.alpha, result.effect.alpha, result.alpha)  # 0.0 0.0 0.0
print(len(links))  # 4
print(cause.extended_purview, round(cause.alpha, 6))  # ((0,),) 0.276692
```

This is the shared OR–AND example in Figures 6 and 16A of
[Albantakis et al. (2019)](https://doi.org/10.3390/e21050459).
Keeping only OR → OR and AND → AND still produces the two observed
outputs with certainty. The joint cause disappears under the forward
comparison. The four first-order links survive.

For `AC_4_0`, {func}`pyphi.actual.sia` scores the full pair directly.
It leaves `account` and `partitioned_account` unset. Request the links with
{func}`pyphi.actual.account`, even when transition strength is zero.
Passing `Direction.CAUSE` or `Direction.EFFECT` to either function restricts
the calculation to that direction.

## Inspect a cut

```python
r = cause.ria
print(r.probability, r.partitioned_probability)  # 1.0 0.75
print(round(r.selectivity, 6))  # 0.666667
print(r.partition_capacity, round(r.normalized_alpha, 6))  # 1.0 0.276692
```

Let $x$ be the observed past input and $y$ the observed present output
of a candidate pair. Let $L(z)$ be the forward likelihood of $y$ under
a uniform intervention fixing those past units to $z$. By default,
external inputs are fixed at their observed **past** values. Inputs
inside the transition but outside the candidate are averaged independently
at each receiver. Only the outputs in the candidate enter its likelihood.

Both directions use `probability` for $L(x)$ and `partitioned_probability`
for the forward likelihood $L_\theta(x)$ after severing the cut inputs.
The intact weights and the score for each cut are

$$
s_e=L(x),\qquad s_c=\frac{L(x)}{\sum_z L(z)},\qquad
a_d(\theta)=s_d\max\left(0,\log_2\frac{L(x)}{L_\theta(x)}\right).
$$

The posterior normalizes **joint likelihoods**. The denominator of the
log ratio instead averages each cut input separately at every receiver.
The lower-level repertoire and ratio queries retain their directional
meaning. For the actual forward comparison use `r` from the link or
`t.find_mip(direction, mechanism, purview)`.

The effect search disintegrates the past occurrence. The cause search
disintegrates the present occurrence. Each minimizes its score divided
by the sum of $\log_2 k_i$ over severed potential input–output pairs,
where $k_i$ is the past source's alphabet size. This counts severed pairs
for binary inputs. A normalized tie favors the largest raw score.
`r.partition_ties` contains all remaining tied analyses, or `None` for
a unique winner.

## Interpret the results

- **Transition strength** is the smaller of the two directional raw
  scores at their respective minima. Inspect `result.cause` and
  `result.effect` for both partitions. `result.partition` represents a
  limiting direction. No account sum enters this calculation.
- **Causal links** independently maximize each positive directional
  score over the opposite side. A link can lack a reciprocal partner.
  All maximizing purviews count as alternatives to one link, including
  nested sets. Use `link.extended_purview` for the sets and
  `link.purview_ties` for tied analyses. The search considers all nonempty
  subsets within the requested scope, including deterministic extensions.
- **Selectivity** can favor a past subset that does not guarantee the
  observed outcome. For a three-of-four threshold gate at 1110 → 1, the
  maximizing causes are the three active pairs. The 2019 winner is the
  entire active triple. These are different causal criteria.

Use the default AC options `PMI`, `JOINT_PARTITION_ALL` and `PRODUCT`.
The formalism applies its own selectivity. Signed links (`allow_neg=True`)
are unsupported. The proposal borrows the forward comparison and normalized
partition search from [IIT 4.0](https://doi.org/10.1371/journal.pcbi.1011465).
It does not select counterfactual states, require differentiation or
compute relations between links.
