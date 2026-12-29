# Thresholds and Rationale

CorrSleuth turns continuous correlation coefficients into discrete labels and
warnings. Every one of those conversions happens at a **threshold** — a cut
point such as "Pearson above 0.50 counts as strong" or "fewer than 30 rows is
low power." This document lists every threshold, where it lives, what it gates,
and why it has the value it does.

It exists because hard-coded cut points are the place a rule-based system feels
most arbitrary. The honest summary is:

- **These are conventions, not parameters fit to your data.** They are chosen
  from established effect-size and sample-size guidance, then sanity-checked so
  the bundled synthetic scenarios
  ([`corrsleuth/datasets/simulations.py`](../corrsleuth/datasets/simulations.py))
  land on their intended labels with margin. They were **not** produced by
  optimizing against a labeled benchmark, and CorrSleuth does not claim they are
  optimal for any particular domain.
- **The cascade is deliberately conservative.** Borderline pairs fall through to
  `mixed_or_ambiguous` rather than overclaiming a pattern. A label is an
  invitation to look at the scatter plot, not a verdict.
- **They are readable and overridable.** The label-driving thresholds are
  public, module-level constants (see [Overriding thresholds](#overriding-thresholds)).

If you only read one thing: the labels are a **field guide, not a hypothesis
test.** Treat every threshold as a documented convention you are free to adjust.

## Contents

- [How a value gets chosen](#how-a-value-gets-chosen)
- [Label cascade thresholds](#label-cascade-thresholds)
- [Sample-size and data-quality gates](#sample-size-and-data-quality-gates)
- [Outlier / robustness thresholds](#outlier--robustness-thresholds)
- [Bootstrap stability bands](#bootstrap-stability-bands)
- [Supplementary warning thresholds](#supplementary-warning-thresholds)
- [Scan-level thresholds](#scan-level-thresholds)
- [Why 0.20 shows up so often](#why-020-shows-up-so-often)
- [Overriding thresholds](#overriding-thresholds)
- [Known limitations](#known-limitations)

## How a value gets chosen

Two kinds of reasoning sit behind the numbers:

1. **Effect-size convention.** Magnitude bands follow the widely used guidance
   for interpreting a correlation coefficient (Cohen, [*Statistical Power
   Analysis for the Behavioral Sciences*](https://utstat.toronto.edu/~brunner/oldclass/378f16/readings/CohenPower.pdf), 1988): `|r| ≈ 0.1` is a "small"
   effect, `≈ 0.3` "medium", `≈ 0.5` "large". CorrSleuth's "strong" floor sits
   on the large boundary (0.50) and its "weak" ceiling sits below the medium
   boundary (0.20).

2. **Separation on known shapes.** Gap and closeness thresholds (how much
   Spearman must exceed Pearson to call a relationship nonlinear, how close they
   must be to call it linear) are set so the synthetic relationships in the
   bundled scenarios separate cleanly, with the borderline cases intentionally
   left to fall through to `mixed_or_ambiguous`.

Neither kind is an empirical estimate with a confidence interval. They are
defaults that behave sensibly across common cases; tune them when your domain
disagrees.

## Label cascade thresholds

Defined in
[`corrsleuth/heuristics/classifier.py`](../corrsleuth/heuristics/classifier.py).
These are the most consequential thresholds — they assign the primary label.
The cascade evaluates rules in priority order and returns the first match;
`p`, `s`, `k` are `|pearson|`, `|spearman|`, `|kendall_tau_b|`, `dc` is
distance correlation (standard mode only), and `bin_lof`/`sq_corr` are the
shape diagnostics from
[`corrsleuth/metrics/shape.py`](../corrsleuth/metrics/shape.py) (no mode gate
— see [development/shape-diagnostics-design.md](development/shape-diagnostics-design.md)).

| Constant | Value | Gates | Rationale |
|---|---|---|---|
| `STRONG_MAGNITUDE_THRESHOLD` | 0.50 | "strong" floor for the leverage, `monotonic_nonlinear`, and `near_linear` rules | Cohen's "large effect" boundary for a correlation. |
| `WEAK_MAGNITUDE_THRESHOLD` | 0.20 | `weak_or_no_relationship` (Pearson **and** Spearman must fall under it) | Below Cohen's "medium" boundary, so genuinely moderate relationships are not called weak. |
| `RANK_LINEAR_GAP_THRESHOLD` | 0.20 | how far a rank coefficient must exceed Pearson (or vice versa) to signal nonlinearity / leverage | One effect-size band; comfortably above the bootstrap spread of these coefficients at n ≥ 30. Shared by the leverage rule (`p − s`) and `monotonic_nonlinear` (`s − p`). |
| `PEARSON_KENDALL_GAP_THRESHOLD` | 0.25 | Pearson-vs-Kendall gap in the leverage rule | Kendall's τ is numerically smaller than Spearman's ρ for the same monotone signal (`τ ≈ (2/π)·arcsin ρ`), so a wider gap carries the same evidence. |
| `NONMONOTONIC_MONOTONE_CEILING` | 0.25 | ceiling on `p` and `s` for `nonmonotonic_dependence` — the **dc / `sq_corr` / single-bend** routes (the oscillation route uses the higher `OSCILLATION_MONOTONE_CEILING` below) | Both monotone measures must be weak before a high distance correlation (or `sq_corr`, or a single robust bend) is read as nonmonotonic (e.g. U-shaped or circular) rather than a monotone trend the rank metrics already saw. |
| `NONMONOTONIC_DC_THRESHOLD` | 0.35 | distance-correlation floor for `nonmonotonic_dependence` | "Real dependence" cut point; set equal to `XI_DEPENDENCE_WARN_THRESHOLD` so the cascade and the deep-mode ξ warning agree. |
| `SQ_CORR_THRESHOLD` | 0.35 | `|corr((X−x̄)², (Y−ȳ)²)|` (the correlation of the mean-centered squares) floor for `nonmonotonic_dependence` — an alternate route alongside `NONMONOTONIC_DC_THRESHOLD` | Catches magnitude/radial dependence (e.g. points scattered around a circle) that distance correlation itself under-reads — a true circular relationship measures dCor ≈ 0.19–0.20 even noiseless. Set equal to `NONMONOTONIC_DC_THRESHOLD`; on the bundled test scenarios null pairs measured ≤ 0.11, real magnitude-linked dependence ≥ 0.30. |
| `SQ_CORR_ROBUST_FLOOR` | 0.20 | floor the **robust** `sq_corr` (`sq_corr_robust` — the smallest `|sq_corr|` after dropping the few points most extreme in either squared variable, see `metrics/shape.py`) must clear **jointly** with `SQ_CORR_THRESHOLD` | A heavy-tailed variable (in a scan, the target) can push a raw `|sq_corr|` over 0.35 with a handful of extreme squared values, mislabeling an independent predictor magnitude-linked; removing them collapses the robust value. Deliberately **lower** than the raw threshold (asymmetric): a genuine magnitude link keeps a robust value well above where an artifact collapses. On the sweep ([`validation/sq_corr_sweep.py`](../validation/sq_corr_sweep.py)), 0.20 removes ~7/8 of the artifacts while keeping 719/719 circle and 975/978 u_shape detections — the irreducible-residual knee (0.25 removes no additional artifact but costs ~10× more genuine detections). Also gates the `weak_or_no_relationship` ceiling, so a collapsed sq_corr lands the pair in "no relationship" (equal to `WEAK_DC_THRESHOLD`, no ambiguous gap). One residual artifact whose *bulk* correlation survives the drop is indistinguishable from a weak real link and remains. |
| `BIN_LOF_R2_GAIN_THRESHOLD` | 0.05 | **degrees-of-freedom-adjusted** bin-lack-of-fit R² gain floor for `monotonic_nonlinear` — an alternate route alongside `RANK_LINEAR_GAP_THRESHOLD` | Catches smooth monotonic curves (exponential, logarithmic) and step/threshold functions whose Pearson stays close enough to Spearman that the rank-linear gap alone misses them. The gain is df-adjusted (`metrics/shape.py`), so its null expectation is ~0 regardless of n — the unadjusted R² difference instead carried a positive bias ~`(k−2)/(n−1)` that mislabeled ordinary noisy-linear data (a bivariate normal at moderate ρ) as curved. On the calibration sweep ([`validation/bin_lof_sweep.py`](../validation/bin_lof_sweep.py)): linear/no-trend controls had a 95th-percentile adjusted gain ≈ 0.02 and the moderate-ρ family never exceeded 0.05, while real curvature averaged ≈ 0.20 (≈1% false positives, ≈95% detection at 0.05). Still the thinnest cascade gap, so it leans more heavily on the `simulations.py` regression coverage — see [development/shape-diagnostics-design.md](development/shape-diagnostics-design.md). This route is trusted on a *strong* monotone relationship — `\|s\| > 0.50`, or `max(\|p\|,\|s\|) > 0.50` with a genuine monotone trend (`\|s\| ≥ 0.20`, `WEAK_MAGNITUDE_THRESHOLD`) **and** the robust `bin_lof_r2_gain_robust > 0.05` — the last case catching a flat-middle/steep-tail cubic whose compressed middle ranks pull Spearman below Pearson, with the robust gain keeping a single leverage bin from faking the curvature ([`validation/curvature_promotion_sweep.py`](../validation/curvature_promotion_sweep.py): 0 incremental false positives on linear/leverage families). |
| `OSCILLATION_MIN_REVERSALS` | 2 | minimum `bin_reversal_count` (bin-mean direction reversals, counted with hysteresis — see `metrics/shape.py`) for the oscillation route into `nonmonotonic_dependence`, the `dependence_type = oscillating` axis value, and — in the *strong-trend* regime — the `mean_shape = oscillating_trend` value and its compound-trend-plus-wave warning (a linear ramp with a superimposed oscillation). The label route and the axis value apply up to a *moderate* trend (`OSCILLATION_MONOTONE_CEILING` below); `oscillating_trend` reuses the same reversal + robust-gain joint gate when Spearman is strong (≥ 0.50), so oscillation coverage tiles the trend axis with no gap. | A single bend (U-shape) measures exactly 1 reversal, so 2 is the smallest count that separates oscillation from it; a 1.5-cycle sinusoid measured ≥ 2 (usually 3) across the validation sweep. Never applied alone — always jointly with the gain floor below (the *robust*, leave-one-bin-out gain for `oscillating_trend`). |
| `OSCILLATION_MONOTONE_CEILING` | 0.50 | ceiling on `max(\|p\|, \|s\|)` for the **oscillation** route into `nonmonotonic_dependence` and the `dependence_type = oscillating` axis value — deliberately higher than the 0.25 (`NONMONOTONIC_MONOTONE_CEILING`) that still gates the dc / sq_corr routes | An oscillation on skewed one-sided support picks up a spurious *moderate* monotone tilt (an exponential-support sinusoid measures \|s\| ≈ 0.34), which used to strand it in a dead zone: too much trend for the weak-trend routes, too little for the strong-trend `oscillating_trend` value (≥ 0.50). The oscillation route can afford the headroom because it is the strictest joint gate in the cascade (reversals ≥ 2 AND raw AND robust bin gain > 0.15 — pure noise never exceeds ≈ 0.05, smooth monotone shapes measure 0–1 reversals), where dc / sq_corr are single statistics that genuinely need both monotone metrics weak. Set equal to `STRONG_MAGNITUDE_THRESHOLD`, so the label route (< 0.50) and the `oscillating_trend` axis value (≥ 0.50) tile with no gap, and rules 5/6 (which all require a coefficient above 0.50) are never in contention. On the sweep ([`validation/oscillation_ceiling_sweep.py`](../validation/oscillation_ceiling_sweep.py)): 0% in-zone fires for every moderate-trend negative family (moderate-ρ normals, noised monotone curves, heavy-tailed links, heteroscedastic fans, leverage, subgroups) at every size, except 2 fires across all trials of a noisy *tilted-U* family — where the label is still correct (a tilted U is genuinely nonmonotonic) and only the axis word over-specifies its single bend; tilted/skew-supported sinusoids fire 90–100% in-zone. |
| `OSCILLATION_BIN_LOF_FLOOR` | 0.15 | `bin_lof_r2_gain` floor that must hold **jointly** with `OSCILLATION_MIN_REVERSALS` before the reversal count is trusted | Above `BIN_LOF_R2_GAIN_THRESHOLD` (0.05): the reversal count is only meaningful given substantial bin structure. This floor is what excludes pure noise, which produces many reversals but a small bin-fit gain. On the calibration sweep ([`validation/bin_lof_sweep.py`](../validation/bin_lof_sweep.py)), the df-adjusted gain of pure noise never exceeded ≈ 0.05 while real sinusoids measured a minimum ≈ 0.16 (mean ≈ 0.6), so 0.15 sits ~3× above the noise ceiling and below every sinusoid: across the 13-shape × 4-size × 4-noise × 10-seed grid it gives zero noise false positives and 100% sinusoid detection at every sample size, including n=100. (Dropped from 0.30 when the gain became df-adjusted — the adjustment shifts a sinusoid's small-n gain down, so the old 0.30 floor, calibrated on the unadjusted statistic, would now miss ~13% of sinusoids.) The same floor is applied a second time to the **leave-one-bin-out robust gain** (`bin_lof_r2_gain_robust`): the oscillation route fires only if the gain survives dropping any single bin, so a lone extreme Y in one bin (a heavy-tailed target) cannot manufacture a false oscillation on an independent predictor. The heavy-tailed-Y section of the sweep shows the raw gain trips it 5× in 2,400 trials while the robust gain trips it 0×. |
| `NEAR_LINEAR_GAP_THRESHOLD` | 0.15 | max `|p − s|` for `near_linear` (both must already be strong) | Tight closeness test that keeps monotone-but-curved relationships out of the "approximately linear" bucket. |
| `SINGLE_BEND_BIN_LOF_FLOOR` | 0.30 | `bin_lof_r2_gain` floor (raw **and** leave-one-bin-out robust) for the single-bend route into `nonmonotonic_dependence` and the `dependence_type = nonmonotone` axis value: `bin_reversal_count ≥ 1` with both monotone metrics weak (< 0.25) | The lite-mode route for a V whose arm geometry defeats `sq_corr`: a *linear* V on even point density has its vertex value far below the mean of \|Y\|, so the centered square `(Y − ȳ)²` is minimized mid-arm rather than at the vertex, folding the squares (a uniform-support V measures sq_corr ≈ 0.16 despite a textbook V) — and one bend cannot reach the oscillation route (≥ 2 reversals). Deep mode already catches these via distance correlation; lite mode called the uniform V `weak_or_no_relationship` with `bin_lof_r2_gain = 0.90` sitting right there. Deliberately **double** the oscillation route's 0.15: a single confirmed turn carries less information than two, and the key adversary — the heavy-tailed-Y artifact, where one extreme-Y bin manufactures a large raw gain and *exactly one* reversal — is itself a one-turn shape; the robust gain collapses for it (structure lives in one bin) while a genuine V's is spread across bins. On the sweep ([`validation/single_bend_sweep.py`](../validation/single_bend_sweep.py)): worst robust gain across every weak-zone negative family (noise, weak linear, three heavy-tailed-Y families, heavy-vs-heavy, trendless heteroscedastic, sparse subgroups; 4 sizes × 10 seeds) was 0.078 — a 4× margin — while rank-balanced V's measured 0.66–0.91 and fired 90–100%. A strongly *tilted* V has a genuine monotone trend, never enters the weak zone, and keeps its monotone-family label by design. |
| `SEGMENT_JUMP_RATIO_FLOOR` | 3.0 | `segment_jump_ratio` (the fitted gap at the best two-line split's boundary, in units of the **noisier side's** residual σ, min over the global fit and localized refits — see `metrics/shape.py`) floor for `mean_shape = discontinuous_jump` and the level-shift warning; applied jointly with sloped segments (`segment_stepness < 0.5`), **zero** robust bin-mean reversals (a co-directional level shift keeps the binned mean monotone; a fold reads 1, a wave 2+), and a real *rank* trend (`\|s\| ≥ 0.20` — deliberately not `max(\|p\|,\|s\|)`, so a leverage-manufactured Pearson on a folded heavy-tailed shape cannot supply the "trend") | The ratio scale is the point: a 6.5σ level shift riding a \|p\| ≈ 0.97 linear trend reads `bin_lof_r2_gain` ≈ 0.047 and `segment_gain` ≈ 0.05 — the trend soaks up the variance on the R² scale — while reading ≈ 6.5 here. The localization (a genuine jump keeps its gap at every window; a smooth curve's chord displacement collapses locally, a moderate sigmoid drops ~4.3 → ~0.5) and the noisier-side σ (a heavy tail fitted as its own "segment" has far larger scatter than the bulk) are what make 3.0 safe. On the sweep ([`validation/segment_jump_sweep.py`](../validation/segment_jump_sweep.py)): one residual fire in 720 negative trials — a single seed of the adversarial *near-noiseless folded heavy tail* family, locally indistinguishable from a jump — with all synthetic multi-distribution stress checks clean; genuine jumps fire from ~3σ (partial — the resolution limit) and 70–100% from 4σ up. |
| `CLUSTER_SPLIT_R2_FLOOR` | 0.70 | `cluster_split_r2` (variance share explained by the best two-group split of the association-axis projection, `metrics/mixture.py`) floor for `dependence_type = two_group_shift` and its warning — **all five cluster gates hold jointly** | A unimodal elliptical cloud is structurally capped near 0.64 (normal, asymptotically 2/π) to 0.75 (uniform): bivariate normals measured 0.60–0.72 at every n on the sweep ([`validation/cluster_split_sweep.py`](../validation/cluster_split_sweep.py)). Strongly bent shapes (sigmoid, step, changepoint) exceed it (up to ~0.87) and are excluded by the valley and within-collapse gates instead — every gate is necessary. Joint result: 0 fires in 680 negative trials; 90–100% fires for blob mixtures ≥ 4 within-group stds apart at every size and share down to 12%. |
| `CLUSTER_VALLEY_SHARE_CEILING` | 0.03 | ceiling on `cluster_valley_share` (fraction of rows within ±0.15·std of the split boundary) for the same joint gate | Unimodal shapes hold ~0.09–0.18 in the band — their density *peaks* where 2-means splits them — while genuinely separated groups leave under 0.03 ("almost no points bridging the gap"). Not sufficient alone (a lognormal tail or a low-noise flat step also empties the band); the other gates cover those. |
| `CLUSTER_MIN_SHARE_FLOOR` | 0.10 | floor on `cluster_min_share` (the smaller group's fraction of rows) for the same joint gate | Distinguishes a genuine subpopulation from a handful of leverage points: the sweep's 2% leverage cluster measures ~0.02 here and belongs to the leverage diagnostics, not the mixture one. Also keeps a heavy tail's tiny "top group" (lognormal splits isolate the extreme few) out. |
| `CLUSTER_GLOBAL_PEARSON_FLOOR` | 0.35 | minimum pooled `\|pearson\|` for the same joint gate | The warning's claim is "this correlation is carried by the split" — which needs a correlation to be carried. Matches the 0.35 "real dependence" scale of `SQ_CORR_THRESHOLD` / `NONMONOTONIC_DC_THRESHOLD`. |
| `CLUSTER_WITHIN_PEARSON_RATIO_CEILING` | 0.40 | ceiling on `pearson_within_cluster` as a fraction of pooled `\|pearson\|` for the same joint gate | The within-group association must have *collapsed*: mixtures and flat steps measure ~0.01–0.05 on the sweep, while steps/saturations/changepoints that keep a within-segment slope measure 0.42–0.90 and are excluded here. A correlated elliptical cloud also measures a small within value (splitting on the principal axis removes shared variance — restriction of range), but the split-R² and valley gates exclude those. From one pair a two-subpopulation mixture and a *flat threshold* are the same joint distribution, so the warning presents both readings. |
| `WEAK_DC_THRESHOLD` | 0.20 | distance-correlation **and** robust-`sq_corr` ceiling for `weak_or_no_relationship` | When distance correlation is available it must also be small; the **robust** `sq_corr` (`sq_corr_robust`) gets the same ceiling so a moderate *genuine* magnitude-linked signal (below `SQ_CORR_THRESHOLD` but above this) falls through to `mixed_or_ambiguous`, while a heavy-tailed artifact whose robust value has collapsed correctly reads as "no relationship." Equal to `SQ_CORR_ROBUST_FLOOR`, so there is no ambiguous gap between the two sq_corr gates. |

The plain-language version of each rule and its failure modes is in
[interpretation-guide.md](interpretation-guide.md#how-a-label-is-assigned).

## Sample-size and data-quality gates

| Constant | Value | Location | Gates | Rationale |
|---|---|---|---|---|
| `LOW_N_THRESHOLD` | 30 | `validation/input.py` | sets the `low_n` flag → `low_power_or_uncertain`; also the floor below which bootstrap **pattern stability is suppressed** (returned `None`) when `max_n_for_bootstrap` caps replicates beneath it on a larger original sample — every replicate would be judged low-power, making stability meaningless against the full-sample label | Conventional "small sample" rule of thumb (where the t-distribution approaches normal). A floor, not a guarantee — see [the caveat](interpretation-guide.md#low_power_or_uncertain). |
| `_MIN_N_FOR_INTERVALS` | 20 | `metrics/bootstrap.py` | minimum **effective per-replicate** size (`min(n_used, max_n_for_bootstrap)`) before percentile bootstrap **intervals** are computed; below it `bootstrap_intervals` is `None` with a warning | A with-replacement resample of fewer than ~20 rows cannot represent the distribution's tails, so the 2.5/97.5 percentiles are erratic and imply false precision. Matches `_MIN_N_FOR_CHATTERJEE_XI`. |
| `_TIE_RATE_WARN_THRESHOLD` | 0.30 | `validation/input.py` | high-tie-rate warning | Above ~30% tied values, Spearman/Kendall tie-correction is working hard enough that effective rank resolution drops. |
| `_HIGH_MISSINGNESS_THRESHOLD` | 0.50 | `validation/input.py` | high-missingness warning | Past half missing, deletion has removed most data and any coefficient is on an unrepresentative remainder. |
| `_LOW_UNIQUE_RATIO_THRESHOLD` | 0.05 | `validation/input.py` | low-unique-ratio warning | < 5% distinct values means each value is shared by ~20 rows on average — effectively discrete, so rank metrics are tie-unstable. |
| `_MIN_N_FOR_CHATTERJEE_XI` | 20 | `metrics/nonlinear.py` | minimum n before ξ is computed | ξ converges slowly and is biased on tiny samples; 20 is a conservative floor below the labeling cutoff, since ξ is only ever a supplementary diagnostic. |
| `_MIN_N_FOR_BIN_LOF` | 50 | `metrics/shape.py` | minimum n before the bin lack-of-fit diagnostics (`bin_lof_r2_gain`, `bin_reversal_count`) are computed (5 bins × 10 points/bin) | Below this, equal-frequency bins would have too few points each for a stable bin mean. No mode gate — these and `sq_corr` are pure numpy/scipy, so they run in every mode including `lite`. |
| `_BIN_REVERSAL_HYSTERESIS_FRACTION` | 0.15 | `metrics/shape.py` | hysteresis for `bin_reversal_count`, as a fraction of the bin-mean range — a direction change counts as a reversal only after the bin means move at least this far back from their last extreme | Range-scaled hysteresis (the classic zigzag/turning-point filter) replaced per-step de-noising after a comparison sweep: per-step filters still let noise wiggle on noisy single-bend shapes read as false "oscillating" (~0.4% of U/V-shaped negative controls), while hysteresis at 0.15 produced zero false positives with identical sinusoid detection. A real oscillation's swings span ~the full bin-mean range, so 0.15 never suppresses a true cycle. |
| `_MIN_N_FOR_HETEROSCEDASTICITY` | 50 | `metrics/variance.py` | minimum n before the Breusch-Pagan / Goldfeld-Quandt / edge-vs-middle ("bowtie") variance tests run (the `variance_shape` axis) | The Goldfeld-Quandt split needs enough points per group to estimate a residual variance; the bowtie thirds-split shares the same floor. No mode gate — pure numpy/scipy, runs in every mode. |
| `_MIN_N_FOR_SEGMENTATION` | 50 | `metrics/shape.py` | minimum n before the single-breakpoint search runs (the `mean_shape` step-vs-smooth refinement) | Each of the two segments needs enough points to fit a stable line and mean. No mode gate. |
| `_MIN_N_FOR_INFLUENCE` | 50 | `metrics/influence.py` | minimum n before Cook's distances are computed (the `outlier_sensitivity` single-vs-cluster refinement) | Keeps clean data's max Cook's distance safely below the influence cutoff (~0.40 at n=50, ~0.18 at n≥80, versus the 0.5 cutoff). No mode gate. |
| `_MIN_N_FOR_JUMP_RATIO` | 150 | `metrics/shape.py` | minimum n before `segment_jump_ratio` is reported (the other segmentation outputs keep the n ≥ 50 floor) | Below ~150 rows the localization windows cannot be both stable and local: a moderate sigmoid's ratio tail crossed the 3.0 gate at n = 100 (max 3.58 over 30 seeds) while staying under it from n = 150 up (max 2.75 across 50 seeds × 6 smooth families). |
| `_LOCAL_JUMP_WINDOW_POINTS` | 25 | `metrics/shape.py` | second window size (points per side) for the localized jump refit; the ratio takes the min over the global fit, the 10%-fraction window, and this fixed-count window | At small n the 10% window is too noisy to collapse a smooth curve's spurious gap; at small n the fixed window covers too large a fraction to be local. A genuine jump keeps its full gap at every window, so the min only removes smooth-curve artifacts. |
| `_SEGMENT_JUMP_RATIO_CAP` | 100 | `metrics/shape.py` | cap on `segment_jump_ratio` for a (near-)noiseless piecewise fit | A perfect two-line fit has σ ≈ 0; the cap reports a large finite value instead of infinity (which would not survive JSON serialization). Far above any gate. |
| `_MIN_N_FOR_CLUSTER_SPLIT` | 100 | `metrics/mixture.py` | minimum n before the two-group split diagnostics (`cluster_split_r2` etc.) are computed | An "empty valley" is only evidence with enough rows for the band to have expected occupants (~9–12 at n=100 under a unimodal null), and a 10%-share group must still leave enough rows for a within-group Pearson. No mode gate — pure numpy. |
| `_MIN_UNIQUE_FOR_CLUSTER_SPLIT` | 10 | `metrics/mixture.py` | minimum distinct values in *each* variable before the split diagnostics are computed | Coarse ordinal/Likert/binary data quantizes the projection onto a lattice whose empty inter-level spacing fakes a perfect valley; such columns are already flagged by the tie-rate / low-unique-ratio warnings. |
| `_VALLEY_BAND_FRACTION` | 0.15 | `metrics/mixture.py` | half-width of the split-boundary band for `cluster_valley_share`, as a fraction of `std(t)` | Wide enough that a unimodal shape puts ~9–12% of rows in the band (its density peaks at the split), narrow enough that groups ~3 within-stds apart leave it near-empty. |
| `_MIN_GROUP_N_FOR_WITHIN_PEARSON` | 10 | `metrics/mixture.py` | minimum rows per group before `pearson_within_cluster` is reported | Below this the within-group estimate is too noisy to support or refute the "association survives inside the groups" question; unavailable means the two-group gate cannot fire (conservative). |
| `_MIN_N_FOR_ROBUST` / `ROBUST_METRIC_MIN_N` | 50 | `metrics/robust.py` | minimum n before robust deep-mode metrics run | A 1% trim removes too few rows to mean anything below ~50; 50 keeps ≥ 1 row in each trimmed tail. |
| `_MIN_N_AFTER_TRIM` | 30 | `metrics/robust.py` | minimum n that must survive trimming | Mirrors `LOW_N_THRESHOLD` so a trimmed correlation is never reported on a sample CorrSleuth would otherwise call low-power. |

## Outlier / robustness thresholds

All defined in [`corrsleuth/metrics/robust.py`](../corrsleuth/metrics/robust.py).
The deep-mode leverage check (`assess_outlier_sensitivity`) and the robust
metrics share these constants; `profile_pair` in `api.py` only calls into them.

| Constant | Value | Location | Gates | Rationale |
|---|---|---|---|---|
| `_TAIL_FRACTION` | 0.01 | `robust.py` | tail fraction trimmed/winsorized per side (1% per side, 2% per variable) before recomputing Pearson | Gentle trim: neutralizes a few extreme leverage points without reshaping a clean distribution, so a large gap implicates a handful of rows. See the [1%-trim limitation](interpretation-guide.md#outlier-sensitive-correlations) for what it misses. |
| `_OUTLIER_SENSITIVE_DELTA` | 0.20 | `robust.py` | change in Pearson after trimming above which the pair is flagged leverage-sensitive | One effect-size band of movement is "material." Computed from the **signed** difference so a sign flip counts in full. |
| `_MIN_N_FOR_ROBUST` / `ROBUST_METRIC_MIN_N` | 50 | `robust.py` | minimum n before the trim check and the robust metrics run | A 1% trim removes too few rows to matter below ~50 (also in the [sample-size table](#sample-size-and-data-quality-gates)). |
| `_MIN_N_AFTER_TRIM` | 30 | `robust.py` | minimum n remaining after trim | Mirrors `LOW_N_THRESHOLD` (also in the [sample-size table](#sample-size-and-data-quality-gates)). |
| `_bend` `beta` | 0.20 | `robust.py` | fraction of the largest absolute deviations clipped by the percentage-bend-*style* / median-clip estimator (`pearson_median_clipped_20pct`) | Wilcox's standard default for the percentage-bend correlation. Note this estimator centers at the plain **median** and clips absolute deviations at the (1−β)-quantile, rather than using Wilcox's bend-adjusted location (φ̂), so it is percentage-bend-*style*, not identical — values differ slightly from R's `WRS2::pbcor`. 0.20 trades a little Gaussian efficiency for resistance to ~20% contamination. (Distinct from the biweight midcorrelation's `9 · MAD` tuning.) |

## Bootstrap stability bands

Defined in [`corrsleuth/metrics/bootstrap.py`](../corrsleuth/metrics/bootstrap.py).
Pattern stability is the fraction of bootstrap replicates whose label matches
the original. These two cut points are presentation bands for a continuous
score, **not** significance tests.

| Constant | Value | Band | Rationale |
|---|---|---|---|
| `_STABILITY_HIGH_THRESHOLD` | 0.80 | ≥ 0.80 → "high" | At most ~1 in 5 resamples disagreed. |
| `_STABILITY_MEDIUM_THRESHOLD` | 0.50 | ≥ 0.50 → "medium", else "low" | The point at which the modal label no longer holds a majority — the natural "treat this label as shaky" line. |

## Supplementary warning and secondary-axis thresholds

These add cautionary text or set a [secondary diagnostic
axis](interpretation-guide.md#secondary-diagnostic-fields) but never change the
primary label
([`corrsleuth/heuristics/classifier.py`](../corrsleuth/heuristics/classifier.py)).

| Constant | Value | Gates | Rationale |
|---|---|---|---|
| `CONFLICTING_SIGN_THRESHOLD` | 0.30 | both `|pearson|` and `|spearman|` must exceed this before an opposite-sign disagreement is worth a warning | Below this both coefficients are near zero and a sign flip is just noise. |
| `XI_DEPENDENCE_WARN_THRESHOLD` | 0.35 | Chatterjee's ξ — or mutual information, converted to a comparable scale via `sqrt(1 − exp(−2·MI))` — above which a weak/ambiguous label gets a "may understate dependence" warning | Matches `NONMONOTONIC_DC_THRESHOLD` so the dependence signals share one cut point. Mutual information is included so this warning can fire in `mode="standard"` too, not only deep mode. |
| `HETEROSCEDASTICITY_PVALUE_THRESHOLD` | 0.05 | Breusch-Pagan p-value below which residual variance is treated as non-constant — sets `variance_shape` and its warning | A real hypothesis-test p-value (unlike the effect-size bands), so at large n it rejects for trivially small heteroscedasticity — which is why it is **paired** with the ratio floor below, never used alone. Only applied when the mean is adequately linear (see `metrics/variance.py`). |
| `HETEROSCEDASTICITY_RATIO_FLOOR` | 1.5 | Goldfeld-Quandt high-vs-low-x residual-variance ratio that must be cleared (above it, or below its reciprocal) before a Breusch-Pagan rejection is reported as heteroscedastic; also sets the direction | Effect-size guard so the large-n Breusch-Pagan test does not flag negligible variance change. 1.5× = spread on one side at least half again the other's; clean linear data measured ~0.8–1.2 across seeds. |
| `BOWTIE_RATIO_FLOOR` | 2.5 | Edge-thirds-vs-middle-third residual-variance ratio (see `metrics/variance.py`) that must be cleared (above it, or below its reciprocal) before a symmetric ("bowtie"/"hourglass") variance pattern is reported (`variance_shape = edge_high_spread` / `center_high_spread`) — checked independently of Breusch-Pagan/Goldfeld-Quandt, since a bowtie's low-x and high-x groups have similar variance (so `gq_ratio` reads ~1) and its squared-residuals-vs-x relationship is not linear (so Breusch-Pagan's linear auxiliary regression can also miss it) | Clean linear and one-directional-funnel data both measured a ratio of ~1.0–1.2 on the bundled and blind test data, while a real bowtie measured ~11×; set well above the 1.5× funnel floor since the margin is unusually wide. |
| `SEGMENT_STEPNESS_THRESHOLD` | 0.5 | segment "stepness" (fraction of a single breakpoint's fit improvement a flat-segment model captures) above which a curved monotone `mean_shape` reads as `step_or_threshold` rather than `smooth_curve` | A clean step measures ~1.0 (flat segments, so slopes add nothing); smooth and piecewise bends measure ≤ 0 (slopes are essential). The 0.5 cut sits in the wide empty gap, so it is not sensitive to its exact value. |
| `COOK_INFLUENTIAL_THRESHOLD` | 0.5 | Cook's distance above which a row counts toward `n_influential_points`, which sets `outlier_sensitivity` (`single_point_driven` for one, `high_leverage_cluster` for several) | The softer Cook & Weisberg (1982) "worth investigating" cutoff rather than the classical `D > 1`, because a tight outlier cluster masks itself and deflates each point's Cook's distance below 1. Sits far above clean data (max ~0.03–0.4) but below leverage-influenced pairs (≥ 0.5). Location: `metrics/influence.py`. |

## Scan-level thresholds

Defined in [`corrsleuth/scan/report.py`](../corrsleuth/scan/report.py).

| Constant | Value | Gates | Rationale |
|---|---|---|---|
| `_PEARSON_UNDERRATE_GAP` | 0.20 | how far rank/nonmonotonic evidence must exceed Pearson to surface a variable in the "Pearson may underrate" scan section | Set equal to the cascade's `RANK_LINEAR_GAP_THRESHOLD` so the scan callout and the per-pair `monotonic_nonlinear` label fire on the same gap. |

## Why 0.20 shows up so often

`0.20` is `RANK_LINEAR_GAP_THRESHOLD`, `WEAK_MAGNITUDE_THRESHOLD`,
`WEAK_DC_THRESHOLD`, `_OUTLIER_SENSITIVE_DELTA`, `_PEARSON_UNDERRATE_GAP`, and
the percentage-bend `beta`. This is partly intentional and partly coincidental:

- As a **magnitude ceiling** (weak labels) it marks "below a medium effect."
- As a **gap / delta** (nonlinearity, leverage, underrate callout) it marks
  "one effect-size band of separation," which is large enough to exceed the
  sampling spread of these coefficients at n ≥ 30 while staying sensitive.
- The percentage-bend `beta = 0.20` is unrelated — it is a robustness convention
  (resist ~20% contamination), not an effect-size band.

Sharing the value keeps related signals (e.g. the `monotonic_nonlinear` label
and the scan's "underrate" callout) firing in lockstep, which is intentional.

## Overriding thresholds

The label-driving cascade constants are **public module-level constants**, so
advanced users can inspect or override them before profiling:

```python
import corrsleuth.heuristics.classifier as clf

# e.g. require a larger Pearson/Spearman gap before calling a relationship
# nonlinear, for a noisier domain:
clf.RANK_LINEAR_GAP_THRESHOLD = 0.30

result = corrsleuth.profile_pair(df, "x", "y")
```

Notes and caveats:

- Overriding mutates module state for the process. Set values once at startup;
  do not toggle them mid-analysis.
- The constants prefixed with `_` (sample-size gates, robustness internals) are
  intentionally private and may change between releases — treat them as
  documented behavior, not API.
- A per-call configuration object is a deliberate non-goal for now: it would
  thread parameters through the whole pipeline for a feature few users need.
  Module-level override covers the realistic cases. If you have a use case that
  needs per-call thresholds, open an issue.

## Known limitations

- **No single value fits every domain.** A field where `r = 0.4` is a strong
  result and one where `r = 0.9` is unremarkable will both be served imperfectly
  by one fixed band. Adjust the constants, or read the raw coefficients in the
  result and apply your own judgment.
- **The bands have hard edges.** A pair at `|p − s| = 0.149` is `near_linear`
  and one at `0.151` is not, despite being statistically indistinguishable. The
  conservative fallthrough and the bootstrap stability signal
  (`bootstrap=…`) are the intended guards: a label that flips across a hairline
  boundary will usually show low stability.
- **They were tuned on synthetic scenarios, not a labeled real-world
  benchmark.** They behave sensibly on the bundled shapes and on common EDA
  cases; they are not validated against a gold-standard corpus.

## See also

- [interpretation-guide.md](interpretation-guide.md) — what each label means and
  how to act on it.
- [methodology.md](methodology.md) — the statistical pipeline behind the
  measures, gaps, and cascade.
- [development/nonlinear-metrics-design.md](development/nonlinear-metrics-design.md)
  — internal design note on why particular metrics were chosen.
- [development/shape-diagnostics-design.md](development/shape-diagnostics-design.md) —
  internal design note on why `bin_lof_r2_gain` and `sq_corr` were added, and
  what's deliberately deferred.
- [`corrsleuth/heuristics/classifier.py`](../corrsleuth/heuristics/classifier.py)
  — the constants and the cascade, with inline docstrings.
