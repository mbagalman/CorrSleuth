# CorrSleuth Interpretation Guide

This guide is for analysts using CorrSleuth in everyday EDA. It explains what
each diagnostic label means, what typical metric pattern produces it, what to
do next, and where the labels can mislead you. CorrSleuth's labels are
**heuristic diagnostics**, not statistical truth claims — read this guide as a
field manual, not as theory.

For the package's API surface, see the [README](../README.md). For the
statistical methodology behind the measures and cascade, see
[methodology.md](methodology.md).

## Contents

- [What CorrSleuth Does and Does Not Do](#what-corrsleuth-does-and-does-not-do)
- [How a Label Is Assigned](#how-a-label-is-assigned)
- [Diagnostic Labels](#diagnostic-labels)
  - [`near_linear`](#near_linear)
  - [`monotonic_nonlinear`](#monotonic_nonlinear)
  - [`nonmonotonic_dependence`](#nonmonotonic_dependence)
  - [`possible_outlier_or_leverage`](#possible_outlier_or_leverage)
  - [`weak_or_no_relationship`](#weak_or_no_relationship)
  - [`low_power_or_uncertain`](#low_power_or_uncertain)
  - [`not_computable`](#not_computable)
  - [`mixed_or_ambiguous`](#mixed_or_ambiguous)
- [Secondary Diagnostic Fields](#secondary-diagnostic-fields)
- [Topics](#topics)
  - [When Pearson Can Be Misleading](#when-pearson-can-be-misleading)
  - [Monotonic vs Nonmonotonic Relationships](#monotonic-vs-nonmonotonic-relationships)
  - [Outlier-Sensitive Correlations](#outlier-sensitive-correlations)
  - ["Dependence may be understated" in a scan](#dependence-may-be-understated-in-a-scan)
  - [Missing Data and Ties](#missing-data-and-ties)
  - [Performance Modes](#performance-modes)
- [Further Reading](#further-reading)

## What CorrSleuth Does and Does Not Do

**CorrSleuth does:**

- Profile a single numeric pair (`profile_pair`) or every numeric column
  against a target (`scan_target`).
- Compute several complementary association measures — Pearson, Spearman,
  Kendall tau-b, and (in deeper modes) distance correlation, mutual
  information, robust Pearson variants, and Chatterjee's ξ.
- Compare those measures against one another to detect agreement,
  disagreement, and patterns that a single coefficient would hide.
- Surface a heuristic diagnostic label, plain-English explanation,
  warnings, recommendations, and an optional sampling-uncertainty signal
  (`bootstrap=…`).

**CorrSleuth does not:**

- Make causal claims. Every label is paired with a non-causal caveat.
- Replace visual inspection. Every label suggests inspecting the diagnostic
  plot before acting.
- Handle categorical or mixed-type data. The current scope is
  numeric-vs-numeric only.
- Build full models. CorrSleuth is a diagnostic step *before* model
  selection, not a substitute for it.
- Guarantee that a strong association implies predictive usefulness in a
  multivariate model.

The most useful frame: CorrSleuth tells you where a default
correlation matrix is most likely to mislead you, so you can decide which
pairs deserve closer inspection.

## How a Label Is Assigned

CorrSleuth uses a fixed-priority cascade. Higher-priority rules short-circuit
later ones, so each pair gets exactly one label. Comparisons mostly use the
**absolute** Pearson, Spearman, and Kendall values, so the overall direction of
the association (positive vs negative) does not by itself change the label. The
one exception is a **sign conflict** between Pearson and Spearman (opposite
signs, both at least moderate): that is a leverage signature, so it is routed to
`possible_outlier_or_leverage` (or `mixed_or_ambiguous`) and kept out of
`near_linear`/`monotonic_nonlinear`. The current order is:

1. `not_computable` — when one variable is constant or core metrics fail to
   compute.
2. `low_power_or_uncertain` — when `n_used < 30`.
3. `possible_outlier_or_leverage` — when Pearson is strong, materially
   stronger than the rank metrics, and a trimmed-Pearson sensitivity check
   says Pearson is leverage-driven (or sensitivity could not be computed).
4. `nonmonotonic_dependence` — via any of four routes: distance correlation high
   (`mode="standard"`), `|corr((X−x̄)², (Y−ȳ)²)|` high (`sq_corr`, no mode gate), a
   single robust bin-mean reversal with a large lack-of-fit gain (a V/off-center
   U), or a repeated bin-mean oscillation (a sinusoid). The first three require
   Pearson and Spearman both weak (`< 0.25`); the oscillation route tolerates a
   moderate trend (up to 0.50).
5. `monotonic_nonlinear` — when Spearman is meaningfully stronger than
   Pearson, or the bin lack-of-fit diagnostic (`bin_lof_r2_gain`, no mode
   gate) finds real curvature a small Spearman-Pearson gap misses.
6. `near_linear` — when Pearson and Spearman are both strong and close.
7. `weak_or_no_relationship` — when all available metrics are small.
8. `mixed_or_ambiguous` — fallback when none of the above applies.

The exact thresholds live in
[`corrsleuth/heuristics/classifier.py`](../corrsleuth/heuristics/classifier.py)
as documented module-level constants, and every cut point in the package —
what it gates, its value, and why — is catalogued in
[thresholds-and-rationale.md](thresholds-and-rationale.md). They are
intentionally conservative — a borderline case usually drops to
`mixed_or_ambiguous` rather than overclaiming a pattern.

## Diagnostic Labels

Each label below documents:

- **Meaning** — what the label asserts about the relationship.
- **Typical metric pattern** — the metric values that usually produce it.
- **Common examples** — relationship shapes in the wild that fit.
- **Recommended next steps** — what to do when you see it.
- **Caveats** — known ways the label can be wrong or misleading.

### `near_linear`

**Meaning.** Evidence consistent with an approximately linear association.
Both variables scale together smoothly, and Pearson is a defensible summary.

**Typical metric pattern.** `|pearson| > 0.50`, `|spearman| > 0.50`, and the
absolute gap between Pearson and Spearman is below `0.15`. If
`mode="standard"`, distance correlation is usually similar in magnitude.

**Common examples.**

- Two columns measured in the same units (height in inches and centimeters).
- Sales versus advertising spend in a regime where the response is
  approximately additive.
- Output of two well-calibrated sensors measuring the same physical quantity.

**Recommended next steps.**

- A standard linear model or Pearson correlation is likely appropriate.
- Inspect the scatter plot once to confirm there are no clusters or
  segmentation that linearity would average over.

**Caveats.**

- "Approximately linear" doesn't rule out heteroskedasticity (variance that
  changes with `x`). Pearson's value is fine; standard-error-based
  inferences may still need care.
- A near-linear pair can still be **spurious** — confounders, selection
  effects, or shared trends can produce strong linear association without
  any direct relationship. The non-causal caveat applies.
- Strong near-linear associations between predictors hint at
  multicollinearity if you plan to put both into a regression.

### `monotonic_nonlinear`

**Meaning.** Evidence consistent with a directional relationship that is
not well summarized by a straight line. Spearman captures the monotonic
trend that Pearson is missing.

**Typical metric pattern.** Either `|spearman| > 0.50` with `|spearman| −
|pearson| > 0.20` (the rank-gap route), or the bin lack-of-fit diagnostic
`bin_lof_r2_gain > 0.05` (see
[shape-diagnostics-design.md](development/shape-diagnostics-design.md)) on a *strong*
monotone relationship. "Strong" here means `|spearman| > 0.50`, **or**
`max(|pearson|, |spearman|) > 0.50` with a moderate rank trend (`|spearman| ≥
0.20`) when the robust leave-one-bin-out gain also clears the floor — the second
case catches a flat-middle/steep-tail curve (a cubic) whose compressed middle
ranks pull Spearman below Pearson. The lack-of-fit route has no mode gate, so it
applies in `lite` mode too. Kendall tau-b usually agrees with Spearman.

**Common examples.**

- Logarithmic responses (e.g., `y = log(x) + noise` for positive `x`).
- Saturating responses (e.g., diminishing returns, dose-response curves).
- Power laws (`y = x^k` for `k != 1`).
- Income vs spending — often monotonic but not linear.
- Threshold/step effects (e.g., a response that jumps between two levels at
  a cutoff) — these can have a small Spearman-vs-Pearson gap, so they rely on
  `bin_lof_r2_gain` rather than the gap test.

**Recommended next steps.**

- Inspect the scatter plot for curvature.
- Check the `mean_shape` axis: `smooth_curve` suggests a monotone transform
  (log, sqrt, rank) or a spline; `step_or_threshold` (with `breakpoint_x`
  locating the jump) suggests a threshold/indicator feature or a segmented
  model instead.
- Consider monotonic transformations before linear modeling, or use models
  that fit nonlinearity directly (splines, isotonic regression,
  gradient-boosted trees).
- For feature engineering, this is one of the patterns where Pearson
  underrates the variable; see `report.pearson_underrated()`.

**Caveats.**

- Pearson can underrate the *strength* of the relationship but the
  *direction* is still informative. A positive Spearman with a near-zero
  Pearson is a strong signal, not a contradiction.
- Heavy ties or coarse discretization can inflate the Spearman-vs-Pearson
  gap without an underlying nonlinear relationship — check the
  `high_tie_rate` warning.

### `nonmonotonic_dependence`

**Meaning.** Evidence consistent with a relationship that is not simply
increasing or decreasing — U-shapes, V-shapes, oscillating/periodic patterns,
or dependence that shows up in magnitude rather than direction (e.g. points
scattered around a circle). Pearson and Spearman both miss it; distance
correlation, the `sq_corr` shape diagnostic, or the bin-reversal oscillation
gate flags it. Check `dependence_type` for which kind it is.

**Typical metric pattern.** Any of **four** routes. The first three require both
monotone metrics weak (`|pearson| < 0.25`, `|spearman| < 0.25`):
`distance_correlation > 0.35` (`mode="standard"` only);
`|corr((X−x̄)², (Y−ȳ)²)| > 0.35` (`sq_corr`, no mode gate) with its robust value
`sq_corr_robust > 0.20`; or a **single bend** — `bin_reversal_count ≥ 1` with
`bin_lof_r2_gain > 0.30` (raw **and** leave-one-bin-out robust), the lite-mode
route for a V or off-center U whose arm geometry defeats `sq_corr`. The
**fourth**, the oscillation gate — `bin_reversal_count ≥ 2` with
`bin_lof_r2_gain > 0.15` (raw **and** robust) — tolerates a *moderate* trend
(`max(|pearson|, |spearman|) < 0.50`, not the 0.25 the other routes use), so a
skew-tilted sinusoid still resolves; see
[shape-diagnostics-design.md](development/shape-diagnostics-design.md). The `sq_corr` route
exists because distance correlation is structurally capped around ~0.2 for a
true circular/radial relationship even noiseless; the oscillation route because a
sinusoid keeps distance correlation only marginally above its floor and has no
magnitude signature for `sq_corr`. In `mode="deep"`, Chatterjee's ξ usually shows
the same story asymmetrically (`ξ(X → Y)` is high; `ξ(Y → X)` may be lower).

**Common examples.**

- `y = x²` on data centered around zero — quadratic relationships.
- Dose-response curves with a peak (e.g., medication response that drops at
  both low and high doses).
- Points scattered around a circle or ring (`x² + y² ≈ const`) — dependence
  exists (knowing `x` constrains `|y|`) but isn't a function of `x`.
- Sinusoidal/periodic relationships (seasonal cycles, waveforms) — reported
  with `dependence_type = oscillating` so you look for periodicity, not a
  single inflection point.

**Recommended next steps.**

- Inspect the scatter plot. The shape is usually obvious by eye.
- Consider polynomial features, splines, or tree-based models that handle
  nonmonotonic shapes natively.
- If you're doing feature selection by `|pearson|`, this variable would be
  silently discarded. `scan_target()` surfaces it explicitly.

**Caveats.**

- The `sq_corr` and oscillation routes need no optional dependency and work
  in every mode, but each is tuned for a specific family: `sq_corr` for
  magnitude/radial dependence (an even function of `x` and/or `y`, roughly),
  the bin-reversal gate for oscillation. An oscillating relationship whose
  sampled range gives it a substantial net linear component (an integer
  number of cycles can push `|spearman|` to ~0.4–0.5) fails this rule's
  monotone ceiling and falls to `mixed_or_ambiguous`, and at small `n` the
  ~10 bins cannot resolve many cycles — see
  [shape-diagnostics-design.md](development/shape-diagnostics-design.md).
- Distance correlation is sensitive to extreme values. A handful of
  outliers can produce a high `dcor` for an otherwise weak relationship —
  always check the plot.
- Bootstrap pattern stability for this label uses *lite* metrics by
  default. Because `sq_corr` and the oscillation gate are lite-computable, a
  label driven purely by either is already fully testable on lite metrics —
  but CorrSleuth doesn't currently distinguish that from a `dcor`-driven
  label, so the "may not fully test a standard-mode label" warning can still
  appear even when it isn't needed. If you need a tighter check regardless,
  pass `bootstrap_metrics="standard"`.

### `possible_outlier_or_leverage`

**Meaning.** Pearson appears strong, but the strength may be driven by a
small number of extreme observations rather than the bulk of the data.
Trimmed Pearson confirms (or could not refute) leverage.

**Typical metric pattern.** `|pearson| > 0.50`, `|pearson| - |spearman| >
0.20` or `|pearson| - |kendall| > 0.25`, and the
`pearson_trim_sensitive` (or `outlier_sensitivity_unavailable`) flag is
set on the result.

**Common examples.**

- A near-zero relationship dominated by 1–5 extreme points that pull
  Pearson up.
- Heavy-tailed financial returns where rare events dominate the linear fit.
- Bug-report counts where one viral incident inflates the correlation.

**Recommended next steps.**

- Inspect the scatter plot for isolated extreme points.
- Look at `result.diagnostics.pearson_trim_delta`. A large delta confirms
  the trimmed estimate disagrees with the raw Pearson.
- Consider robust estimators (`mode="deep"` exposes
  `pearson_winsorized_1pct`, `biweight_midcorrelation`, and
  `pearson_median_clipped_20pct`).
- For predictive modeling, the leverage points may be **outliers** worth
  removing or **legitimate signal** worth keeping; CorrSleuth can't tell
  you which without context.

**Caveats.**

- "Outlier" in CorrSleuth means *statistical leverage*, not "wrong data".
  The point may be real and important.
- The label requires the trim-sensitivity check to fire. Below ~50 rows,
  the trim check is skipped (`outlier_sensitivity_unavailable`), and the
  label is assigned more liberally — read it as a hypothesis to verify
  visually.

### `weak_or_no_relationship`

**Meaning.** Little to no evidence of pairwise association under the
metrics that were available.

**Typical metric pattern.** `|pearson| < 0.20`, `|spearman| < 0.20`, either
`distance_correlation < 0.20` or distance correlation was not computed, **and**
the robust squared-value correlation `|sq_corr_robust| < 0.20` (or it was not
computable). The last condition uses the *robust* value, so a surviving
magnitude signal — a genuine U/circle — holds the pair out of "no relationship,"
while a heavy-tailed variable's spurious `sq_corr` that collapses when its few
extreme squared points are dropped does not.

**Common examples.**

- Truly independent variables.
- A nonlinear relationship that the available metrics couldn't see — in `lite`
  mode this means a nonmonotonic shape **outside** the families lite mode does
  catch (`sq_corr` magnitude/radial, the bin-reversal oscillation route, and the
  single-bend V route); a shape those cover is labeled `nonmonotonic_dependence`
  instead.
- A relationship that is conditional on a third variable — e.g., income
  and spending are weakly correlated overall but tightly correlated
  *within* age groups (Simpson's paradox).

**Recommended next steps.**

- Treat the variable as a low-priority predictor on its own.
- If the domain suggests a nonlinear or conditional story, re-run with
  `mode="standard"` (or `mode="deep"` for Chatterjee's ξ) before
  discarding.
- Consider whether a third variable is masking the relationship.

**Caveats.**

- "Weak under these metrics" ≠ "no relationship." A nonmonotonic
  relationship in `lite` mode can land here if its shape falls outside the
  `sq_corr` / oscillation / single-bend families lite mode detects.
- The label cascade does not consult Chatterjee's ξ, so even in
  `mode="deep"` a strongly nonmonotonic pair can land here. When that
  happens (ξ above 0.35 with a weak or ambiguous label), CorrSleuth adds a
  warning to `result.warnings` pointing you to the scatter plot and
  `mode="standard"`.
- A weak pairwise relationship can still be a useful predictor in a
  multivariate model that captures interactions — pairwise scans like
  `scan_target` are not a substitute for cross-validated feature
  importance.

### `low_power_or_uncertain`

**Meaning.** Sample size is too small to confidently describe the
relationship shape — the metric values may not stabilize until more data
arrives.

**Typical metric pattern.** `n_used < 30` after missing-value handling.
Any label downstream of this in the cascade is suppressed.

**Common examples.**

- Pilot studies, small experiments, or analysis on a heavily-filtered
  segment.
- Joins where the overlap between two tables is small.
- Pairwise analysis on a column with high missingness.

**Recommended next steps.**

- Collect more data if possible.
- Lean on domain knowledge instead of the metric value.
- Check the `pattern_stability` from a bootstrap (`bootstrap=200`) — it
  will usually be low, which is itself the headline.

**Caveats.**

- The 30-row threshold is conservative. For some metrics (e.g., Pearson
  on near-Gaussian data) `n=20` may already be informative; for others
  (Kendall under heavy ties) `n=100` may not be enough. The threshold is
  a heuristic floor, not a guarantee of power above it.
- A small sample with a *very* clean signal (e.g., `r = 0.99`) can still
  be informative; CorrSleuth will tell you the size is small but the
  metrics will still be reported.

### `not_computable`

**Meaning.** One or both variables are constant, or the core metrics
otherwise failed to compute.

**Typical metric pattern.** Pearson, Spearman, or Kendall returned `None`
or `NaN`. Common cause: a column with zero variance after missing-value
handling.

**Common examples.**

- A column that is identically zero or identically `NaN` for the
  in-sample rows.
- A heavily-filtered slice where the predictor became constant.
- Categorical-coded columns accidentally passed in as numeric.

**Recommended next steps.**

- Check for constant variables (`x.std() == 0` or `x.nunique() <= 1`).
- Check for misalignment between two columns — different missingness
  patterns can leave you with very few overlapping rows.
- Drop the column or revisit the filter that produced it.

**Caveats.**

- This is a hard signal: the relationship cannot be assessed at all.
  Anything downstream that consumes this result needs to handle the
  unavailable metrics explicitly.

### `mixed_or_ambiguous`

**Meaning.** The metrics disagree in a way that doesn't strongly match a
canonical pattern. This is the cascade's fallback when no other rule
fires.

**Typical metric pattern.** Several common shapes land here:

- Moderate Pearson and Spearman (both in the 0.20–0.50 range) with a
  small gap.
- Strong Pearson with rank metrics that don't disagree enough to trigger
  the leverage rule.
- Distance correlation is moderately positive but the Pearson/Spearman
  pair don't fit either `weak` or `nonmonotonic`.

**Common examples.**

- A relationship that is partly linear, partly noise, partly conditional
  on a third variable.
- A heavily-discrete variable where rank metrics behave erratically.
- A mixture of two subpopulations with different relationship shapes.

**Recommended next steps.**

- Inspect the scatter plot — this is the label most likely to need
  visual interpretation.
- Check whether the pattern holds within important segments. Mixture
  effects often resolve themselves once you condition on the right
  grouping.
- Look at the diagnostics: `disagreement_score`, `rank_linear_gap`, and
  `nonmonotonic_gap` together can hint at which canonical pattern is
  closest.

**Caveats.**

- This label is the residual of the cascade. Future rule additions may
  pull some of these cases into more specific labels — don't read it as
  a permanent classification.

## Secondary Diagnostic Fields

The primary `pattern` label answers one question — *what is the dominant
shape of this relationship?* — and the cascade is deliberately conservative
about it. But a relationship has several **independent** properties a single
label cannot carry at once: a pair can be linear in its mean **and** have
growing variance **and** be driven by two rows, all simultaneously. Rather
than mint a combinatorial explosion of compound labels
(`near_linear_with_nonconstant_variance_and_leverage`), CorrSleuth exposes
these as separate **secondary axes** on `result.diagnostics`.

Each axis is a **coarse categorical summary** derived from the numeric
diagnostics and metrics already computed. The underlying numbers stay right
beside it on `result.diagnostics`, so — exactly like the primary label — the
category is a convenience to point you at the scatter plot, not a verdict, and
it has the same hard-edge-boundary caveat (a value one hair either side of a
threshold flips the category). When an axis can't be assessed from the
available metrics it is `None` (rendered `NA`).

| Axis | Question | Values |
|---|---|---|
| `mean_shape` | Is E[Y\|X] a straight line, a smooth curve, a step, a trend with a superimposed oscillation, or a trend with a discontinuity? | `linear`, `smooth_curve`, `step_or_threshold`, `oscillating_trend`, `discontinuous_jump`, `curved`, `None` |
| `variance_shape` | Does the spread of Y change with X? | `constant`, `increasing_spread`, `decreasing_spread`, `edge_high_spread`, `center_high_spread`, `None` |
| `dependence_type` | What kind of dependence is it? | `monotone`, `magnitude_linked`, `oscillating`, `nonmonotone`, `closed_loop_or_multivalued`, `two_group_shift`, `None` |
| `outlier_sensitivity` | Do a few rows drive the summary? | `low`, `single_point_driven`, `high_leverage_cluster`, `high`, `unavailable` |
| `functional_direction` | Which variable is a function of the other? | `y_of_x`, `x_of_y`, `both_directions`, `neither_direction`, `None` |

Notes on the less-obvious values:

- **`mean_shape`** refines a curved *monotone* mean into `smooth_curve`
  (a gradual bend — exponential, logarithmic, power) versus `step_or_threshold`
  (a jump between two near-flat levels). The two are told apart by a
  single-breakpoint search: a step's segments are flat, so a two-*level* model
  fits as well as a two-*line* one; a smooth curve's segments are sloped. The raw
  number behind that call, `segment_stepness` (on `result.diagnostics`), is the
  fraction of the single-breakpoint fit gain the two-*level* model already
  captures — `≈ 1` for a clean step, `≤ 0` for a smooth or piecewise bend — so a
  reader can see how step-like the jump is rather than only the coarse label. For
  a `step_or_threshold`, `breakpoint_x` (on `result.diagnostics`) reports roughly
  where the jump sits; for a smooth curve no breakpoint is reported (the split
  would be an artifact). A monotone *piecewise-linear* kink is not reliably
  separable from a smooth bend over a finite range, so it currently reads as
  `smooth_curve`. A *non-monotone* curve (a U-shape) stays the generic `curved`
  — smooth-vs-step does not apply to it, and `dependence_type` carries its
  shape. **`oscillating_trend`** is a *compound* shape: a strong monotone trend
  whose binned conditional means still reverse direction two or more times
  (robustly) — a linear ramp with a superimposed wave (trend + periodic
  residual). It is detected *before* the smooth-vs-step split, which would
  otherwise force one breakpoint onto the wave and misread it as a step. Both the
  primary cascade's oscillation route and the `dependence_type` oscillation gate
  require a below-strong trend (`max(|pearson|, |spearman|) < 0.50`), so a wave
  riding on a *strong* trend (`|spearman| ≥ 0.50`) reaches neither;
  `oscillating_trend` (and a companion "compound trend-plus-wave" warning) is the
  one place this pattern surfaces. A pure sinusoid or U-shape (weak Spearman)
  does not qualify — it stays `curved` with `dependence_type` = `oscillating`.
  **`discontinuous_jump`** is a trend that contains a genuine **level shift**:
  the best unconstrained two-line fit leaves a gap at the boundary that is
  large relative to the *noisier side's* residual noise (`segment_jump_ratio`
  on `result.diagnostics`, gated at 3σ) and survives localized refits around
  the boundary (which is what separates it from a smooth curve's
  chord-displacement artifact). This is the case the R²-scale diagnostics
  structurally miss — a jump that is huge against the noise but tiny against
  the trend's variance (a 6.5σ level shift in a \|p\| ≈ 0.97 relationship
  reads `bin_lof_r2_gain` ≈ 0.047 and would otherwise pass as `linear`).
  Guards: the segments must be *sloped* (a flat-flat jump is already
  `step_or_threshold`), the binned means must be monotone (a fold or wave is
  not a level shift), and a real *rank* trend must exist for the jump to be
  embedded in. `breakpoint_x` reports where the jump sits, and a warning
  advises looking for a threshold, policy change, or regime switch there.
  Below n = 150 the ratio is withheld (a moderate smooth curve is not reliably
  separable from a jump at that size). Detection resolution is about 3σ:
  jumps ≥ 4σ are caught 70–100% of the time, 3σ only partially, 2σ not at all.
- **`variance_shape`** measures *heteroscedasticity* — whether the residual
  spread around the mean trend changes with X (a Breusch-Pagan test, with a
  Goldfeld-Quandt effect-size floor and direction). `increasing_spread` is the
  classic funnel. It is only assessed when the **mean is adequately linear**: a
  curved mean makes the linear-fit residuals look heteroscedastic as an
  *artifact* of misspecification, so a curved `mean_shape` yields
  `variance_shape = None` rather than a spurious verdict. When
  `increasing_spread`/`decreasing_spread` fires, a warning notes that Pearson's
  point estimate is fine but homoscedastic inference (standard errors,
  prediction intervals) may be unreliable. The underlying numbers are
  `bp_pvalue` and `gq_ratio` on `result.diagnostics`.
  A *symmetric* variance pattern — spread high at **both** extremes of X and
  calm in the middle, or the reverse — reads as `edge_high_spread` /
  `center_high_spread` instead. Goldfeld-Quandt's low-vs-high split cannot see
  this shape by construction (both edges have similar variance, so the ratio
  reads ~1), and Breusch-Pagan's linear auxiliary regression can miss it too
  (the squared-residuals-vs-x relationship is U/hill-shaped, not linear), so
  this is checked independently via `bowtie_ratio` — the combined low+high
  thirds' residual variance divided by the middle third's — on
  `result.diagnostics`.
  **Caveat:** `variance_shape` is gated against *curvature* artifacts (a curved
  mean suppresses it) but **not** against *leverage* artifacts — a
  high-leverage cluster can genuinely produce a large Goldfeld-Quandt ratio (the
  residual spread really is larger in the region containing the cluster), so a
  pair already flagged `outlier_sensitivity = single_point_driven` or
  `high_leverage_cluster` can still report `increasing_spread` (etc.) even
  though both stem from the same handful of rows. The *warning* handles this:
  when `n_influential_points >= 1`, CorrSleuth recomputes the variance test
  excluding the Cook's-flagged row(s), and if the signal disappears on the
  remainder, the warning explicitly attributes it to that same row instead of
  reading as a second, independent problem (if the signal survives exclusion,
  both warnings are kept — a real leverage cluster and real, separate
  heteroscedasticity can coexist). The `variance_shape` *value itself* is not
  changed by this check — it still reports the full-sample pattern — so treat
  it as "this is the shape on the full sample" and read the warning for
  whether it is independent of, or explained by, an elevated
  `outlier_sensitivity`.
- **`dependence_type = magnitude_linked`** — Pearson and Spearman are weak, but
  |X| and |Y| move together (from `sq_corr`). A U-shape is the canonical case.
- **`dependence_type = oscillating`** — the bin means of Y|X change direction
  two or more times with substantial bin structure (`bin_reversal_count ≥ 2`
  and `bin_lof_r2_gain > 0.15` on `result.diagnostics`). A sinusoid is the
  canonical case. Reported in preference to the generic `nonmonotone` (which a
  sinusoid would also qualify for via distance correlation in
  `mode="standard"`) because the practical advice differs: look for
  periodicity — a cyclical driver, seasonality, a waveform — not a single
  inflection point. A single bend (U-shape) reads exactly 1 reversal and
  stays `magnitude_linked`/`nonmonotone`. Unlike the other nonmonotonic
  routes (which require both monotone metrics weak, < 0.25), the oscillation
  route applies up to a *moderate* trend (`max(|p|, |s|) < 0.50`): an
  oscillation on skewed one-sided support picks up a spurious moderate tilt
  (an exponential-support sinusoid measures |s| ≈ 0.34) and would otherwise
  fall in a dead zone; from |s| ≥ 0.50 the strong-trend
  `mean_shape = oscillating_trend` value takes over, so coverage tiles with
  no gap.
- **`dependence_type = closed_loop_or_multivalued`** — dependence exists, but
  *neither variable is a function of the other* (points on a circle or ring).
  Requires `mode="deep"` (it is confirmed with Chatterjee's ξ in both
  directions); in lighter modes such a pair reads as `magnitude_linked`.
- **`dependence_type = two_group_shift`** — the pooled correlation is carried
  almost entirely by the separation between **two well-separated groups of
  rows**, with the association *collapsed inside each group*. Detected from the
  two-group split diagnostics (`metrics/mixture.py`, lite-computable), all **five**
  gating jointly: the best two-group split of the association-axis projection
  explains most of its variance (`cluster_split_r2 > 0.70` — a unimodal
  elliptical cloud is asymptotically capped near 0.64 (2/π) but reaches ~0.72 in
  finite samples, which is why the valley gate below is a required backstop), the
  band around the split boundary is nearly empty (`cluster_valley_share < 0.03` —
  "no points bridging the gap"), the smaller group is a real subpopulation
  (`cluster_min_share ≥ 0.10`, distinguishing it from a leverage handful), the
  within-group `|Pearson|` has collapsed to under 40% of the pooled value
  (`pearson_within_cluster`), and the pooled `|Pearson|` is itself at least 0.35
  (there must be a correlation for the split to be *carrying* it). Reported in
  preference to the generic `monotone`, and paired with a warning: the pooled
  correlation describes the *group separation*, not a continuous x-y trend —
  the classic lurking-grouping-variable / mixture situation (and the
  aggregation trap behind Simpson-style reversals). **A caveat on naming:**
  from a single pair, a mixture of two subpopulations and a *flat threshold
  effect* (a step of a continuous variable with no within-segment slope) are
  the same joint distribution, so the warning presents both readings; a step
  that keeps a within-segment slope keeps a high `pearson_within_cluster` and
  is *not* flagged. All four cluster numbers live on `result.diagnostics`; thresholds
  were calibrated in `validation/cluster_split_sweep.py` (0 fires in 680
  negative trials across bivariate normals, skewed/heavy-tailed links, curves,
  sloped steps, heteroscedastic fans, leverage, and sparse subgroups).
- **`functional_direction`** comes from Chatterjee's ξ, so it is populated only
  in `mode="deep"` (`None` otherwise). `y_of_x` means Y is a (noisy) function
  of X but not the reverse — the signature of a one-way mapping like Y = X².
  `neither_direction` is reserved for pairs that genuinely lack a functional
  direction (a circle: dependence exists, but neither variable is a function of
  the other). A strong *monotone* pair whose ξ merely sits below the 0.35 bar
  reports `None`, not `neither_direction` — ξ is only ≈ 0.30 at ρ = 0.7 for a
  bivariate normal, so an obviously functional noisy-linear pair would otherwise
  be mislabeled as having no direction.
- **`outlier_sensitivity`** refines the trim-sensitivity verdict with row-level
  Cook's distance (`metrics/influence.py`): `single_point_driven` when one row
  dominates the fit, `high_leverage_cluster` when several do, `low` when none.
  The numbers behind it are `max_cook_distance` and `n_influential_points` on
  `result.diagnostics`. Because Cook's distance has no blind spot for a
  mid-range leverage cluster larger than the 1% trim fraction (see
  [Outlier-Sensitive Correlations](#outlier-sensitive-correlations)), this axis
  can flag `high_leverage_cluster` even when the trim check called Pearson
  stable — a case the primary label would miss. It uses the softer Cook &
  Weisberg `D > 0.5` cutoff rather than `D > 1`, because a tight cluster of
  outliers masks itself (each point's individual Cook's distance is deflated by
  the others).

Because the axes are derived from evidence rather than read off the label, they
are **orthogonal** to it. For example:

```text
Primary pattern: possible_outlier_or_leverage
  mean_shape          : linear          # the bulk trend is a straight line ...
  outlier_sensitivity : high            # ... but a few rows drive it
  dependence_type     : monotone

Primary pattern: near_linear
  mean_shape          : linear          # a clean straight-line trend ...
  variance_shape      : increasing_spread   # ... but the spread fans out with x

Primary pattern: near_linear
  mean_shape          : linear          # a clean straight-line trend ...
  variance_shape      : edge_high_spread   # ... but spread is high at both ends,
  bowtie_ratio        : 11.1               #     calm in the middle (symmetric)

Primary pattern: monotonic_nonlinear
  mean_shape          : step_or_threshold   # a jump, not a smooth curve ...
  breakpoint_x        : 0.02                 # ... located near x = 0

Primary pattern: possible_outlier_or_leverage
  outlier_sensitivity : single_point_driven   # one row moves the fit ...
  max_cook_distance   : 64.1                   # ... a lot
  n_influential_points: 1

Primary pattern: nonmonotonic_dependence
  mean_shape          : NA              # no y = f(x) mean trend
  dependence_type     : closed_loop_or_multivalued   # a ring ...
  functional_direction: neither_direction            # ... neither is a function
```

## Topics

### When Pearson Can Be Misleading

Pearson correlation answers a narrow question: how strongly does a
straight line fit? It is the right tool when the relationship is
genuinely linear, the data is roughly Gaussian, and there are no
high-leverage points. CorrSleuth surfaces the cases where one of those
assumptions breaks:

- **Curvature.** A monotonic but nonlinear relationship (`y = log(x)`,
  `y = x^2.5`) lowers Pearson while leaving Spearman strong — that's the
  `monotonic_nonlinear` story.
- **Nonmonotonicity.** A U-shape, circular/radial pattern, or cyclical shape
  can leave Pearson near zero even though the variables are tightly related
  — that's `nonmonotonic_dependence` (visible with distance correlation, or,
  for magnitude/radial dependence, the no-mode-gate `sq_corr` diagnostic).
- **Leverage.** A handful of extreme points can pull Pearson up
  dramatically while the rank metrics stay flat — that's
  `possible_outlier_or_leverage`.
- **Heteroskedasticity.** Pearson is still computable, but its standard
  error becomes unreliable. CorrSleuth doesn't flag this directly, but
  the diagnostic plot's scatter usually makes it obvious.

The `report.pearson_underrated()` method on a target scan ranks
variables where rank metrics or distance correlation exceed Pearson by
more than a configurable threshold — those are the variables most likely
to be discarded too early by a default correlation matrix.

### "Dependence may be understated" in a scan

A target scan's `summary()` and `to_markdown()` also emit a cross-cutting
**Dependence may be understated** section. It lists candidates whose headline
pattern is non-committal (`weak_or_no_relationship` or `mixed_or_ambiguous`)
yet whose diagnostics still carry strong nonmonotonic or radial dependence
evidence:

- **`sq_corr_robust`** — the leave-the-top-out squared correlation. This is
  **lite-computable** (no optional dependency), so a magnitude/radial link
  surfaces here even in the default `mode="lite"` scan where distance
  correlation and mutual information are unavailable. Because it is the *robust*
  value (the few most extreme squared points are dropped), a heavy-tailed
  variable's leverage artifact — which inflates the raw `sq_corr` but collapses
  under the drop — is excluded, matching the cascade's own gate.
- **distance correlation**, **Chatterjee's ξ**, and **mutual information** —
  available in `mode="standard"`/`"deep"`, these promote the per-pair "this
  label may understate the relationship" warning into a scan-level callout.

This is the safety net for one situation the primary cascade is deliberately
conservative about: a **symmetric shape on one-sided, heavy-tailed support**.
A U/V/circular relationship generated against a skewed, positive-only variable
(exponential, lognormal) is no longer symmetric in the observed sample — a few
large-magnitude points give it a strong *tail-inflated* Pearson while the rank
metrics stay near zero, so the pair reads `mixed_or_ambiguous` rather than
`nonmonotonic_dependence` (the nonmonotonic route requires both Pearson and
Spearman to be weak). The label is defensible — the shape genuinely degraded —
but the dependence is real, and this section keeps it from being silently
dropped. When a candidate appears here, inspect its scatter plot and, if the
data was engineered as `candidate = f(target)`, re-profile with
`direction="reverse"` (or scan with `direction="both"`), where the shape shows
in the `E[candidate | target]` orientation.

### Monotonic vs Nonmonotonic Relationships

A relationship is **monotonic** if `y` consistently increases (or
consistently decreases) with `x`, even if the rate changes. It is
**nonmonotonic** if `y` reverses direction at some point.

| Property | Monotonic | Nonmonotonic |
|---|---|---|
| Spearman magnitude | High | Low |
| Pearson magnitude | High to low (depends on curvature) | Low |
| Distance correlation | High | High |
| Common shapes | Logarithmic, exponential, power, threshold | U-shape, V-shape, parabolic, cyclical |
| Best fit family | Monotonic transforms, splines | Polynomials, splines, kernels, trees |

In `lite` mode CorrSleuth can detect monotonic-nonlinear relationships (via
the rank-vs-linear gap or the bin lack-of-fit diagnostic), magnitude/radial
nonmonotonic dependence such as U-shapes and circular data (via `sq_corr`),
oscillating/cyclical shapes (via the bin-reversal gate, reported as
`dependence_type = oscillating`), and single-bend V shapes (one robust
bin-mean reversal with a very high lack-of-fit gain, reported as
`dependence_type = nonmonotone`). The single-bend route exists because a
*linear-armed* V defeats `sq_corr` even when perfectly centered: on even point
density the vertex value sits far below the mean of |Y|, so the centered
square is minimized mid-arm rather than at the vertex, folding the squares.
A nonmonotonic shape outside those families
can still be missed in `lite` mode — if the label reads
`weak_or_no_relationship` but you suspect hidden structure, run with
`mode="standard"` or `mode="deep"` so distance correlation or Chatterjee's ξ
is available as a general-purpose dependence detector.

### Outlier-Sensitive Correlations

The `possible_outlier_or_leverage` label is gated by a sensitivity check:
CorrSleuth recomputes Pearson after dropping the outer 1% of `x` and `y`
and checks whether the value moves by more than 0.20. Only when it does
(or when the check could not run because `n_used` is too small) does the
label fire. The trimmed value lives at
`result.diagnostics.pearson_trimmed`; the size of the move lives at
`result.diagnostics.pearson_trim_delta`.

**Limitation: the gate trims only 1% per tail.** A leverage cluster larger
than roughly 1% of the rows (say, 2% of the data sitting at an extreme) is
only partly removed by the trim, so the trimmed Pearson can stay close to the
raw value and the `possible_outlier_or_leverage` label may not fire — even
though the relationship really is leverage-influenced. This is a deliberate,
conservative choice: a cluster that large is often closer to a subpopulation
or mixture than to a few stray outliers. When you suspect a wider leverage
cluster, do not rely on the label alone — inspect the deep-mode robust metrics
below (especially `biweight_midcorrelation` and `pearson_median_clipped_20pct`,
which down-weight far more than 1%); if they collapse toward zero while Pearson
stays high, leverage is doing the work regardless of the label.

The **`outlier_sensitivity` axis** partially covers this blind spot from the
other direction: it is driven by row-level Cook's distance
(`max_cook_distance`, `n_influential_points` on `result.diagnostics`), which
does not have the 1%-trim limitation. A mid-range leverage cluster that the
trim gate misses still shows up as `outlier_sensitivity = high_leverage_cluster`
with `n_influential_points` counting the rows — even when the primary label
stayed `near_linear`. A lone dominant row reads as `single_point_driven`.

`mode="deep"` adds four robust correlation diagnostics that you can
inspect alongside Pearson:

- **`pearson_trimmed_1pct`** — Pearson after dropping rows outside the
  1st/99th percentiles of either variable. The same value as
  `result.diagnostics.pearson_trimmed` (they're computed once and
  reused).
- **`pearson_winsorized_1pct`** — Pearson after clipping both variables
  at their 1st/99th percentiles. Less aggressive than trimming because
  the clipped values still contribute.
- **`biweight_midcorrelation`** — A median-based robust correlation
  using Tukey biweights.
- **`pearson_median_clipped_20pct`** — Pearson after clipping deviations
  from each median at the 80th percentile. More aggressive
  median-centered alternative to winsorizing.

If all four robust metrics agree with Pearson, the relationship is
probably not leverage-driven. If they collapse toward zero, leverage is
likely doing most of the work.

### Missing Data and Ties

CorrSleuth's three missing-data modes (`pairwise`, `listwise`, `raise`)
all currently behave the same way for a single pair: drop rows where
either variable is missing. The result records `n_used`, `missing_count`,
and `missing_ratio` in validation; high missingness emits a warning.

For ties, CorrSleuth tracks two related signals:

- **`x_unique_ratio` / `y_unique_ratio`** — fraction of distinct values
  in each column. The legacy `low_unique_ratio` warning fires when
  either falls below 5%.
- **`x_tie_rate` / `y_tie_rate`** — fraction of observations whose value
  is shared with at least one other row. The `high_tie_rate` warning
  fires per-variable when its rate exceeds 30%.

Heavy ties affect the rank-based metrics most: Spearman uses tie
correction but loses resolution; Kendall tau-b is the most robust of the
three rank measures under ties. Pearson is unaffected by ties as long as
the variance is non-zero. CorrSleuth's tie-rate warnings name the
specific column so you can decide whether the rank story for that pair
is reliable.

### Performance Modes

| Mode | Metrics added | Optional dependency | Typical use |
|------|---------------|---------------------|-------------|
| `lite` (default) | Pearson, Spearman, Kendall tau-b | None | Fast pairwise screening; safe to run on wide DataFrames. |
| `standard` | + Distance correlation, mutual information | `corrsleuth[standard]` (`dcor`, `scikit-learn`) | When you need to detect nonmonotonic dependence. |
| `deep` | + Everything in `standard`, plus robust Pearson variants and Chatterjee's ξ (both directions) | `corrsleuth[standard]` (`dcor`, `scikit-learn`) | When you need the full metric set plus leverage diagnostics or asymmetric functional dependence. |

Notes:

- `mode="deep"` is a **strict superset of `standard`**: it computes everything
  standard does (distance correlation, mutual information) *plus* the robust
  Pearson variants and Chatterjee's ξ. It therefore also requires the
  `corrsleuth[standard]` extras and raises `OptionalDependencyError` (naming
  *deep* mode) when `dcor`/`scikit-learn` are missing — run
  `pip install corrsleuth[standard]`.
- Deep mode's robust diagnostics need `n_used >= 50`; below that they
  return `None` with a single consolidated warning. Chatterjee's ξ has
  a lower floor of `n_used >= 20`.
- `bootstrap=…` works in any mode but defaults to *lite* metrics for
  the resampling pass, even when the main profile uses `standard`. Pass
  `bootstrap_metrics="standard"` to opt into resampling distance
  correlation and mutual information (slower).
- Distance correlation downsamples to 20 000 rows by default
  (`max_n_for_dcor=20000`). The downsample is seeded for reproducibility.
- The shape diagnostics (`bin_lof_r2_gain`(`_robust`), `bin_reversal_count`,
  `sq_corr`(`_robust`) —
  see [shape-diagnostics-design.md](development/shape-diagnostics-design.md);
  `segment_gain`, `segment_stepness`, `segment_jump_ratio`, `breakpoint_x`), the
  two-group / mixture diagnostics (`cluster_split_r2`, `cluster_valley_share`,
  `cluster_min_share`, `pearson_within_cluster` — what makes `two_group_shift`
  reachable in lite mode), the heteroscedasticity diagnostics (`bp_pvalue`,
  `gq_ratio`, `bowtie_ratio`), and the influence diagnostics (`max_cook_distance`,
  `n_influential_points`) run in every mode, including `lite` (all pure
  numpy/scipy, no optional dependency). They feed the
  `monotonic_nonlinear` / `nonmonotonic_dependence` labels and the secondary
  axes but never appear in the metrics table; they show up under
  `result.diagnostics`.
- `scan_target()` profiles columns **sequentially** — one `profile_pair`
  call at a time, with no parallelism. For typical EDA this is fine, but a
  very wide DataFrame (hundreds to thousands of columns) combined with
  `mode="deep"` or `bootstrap=…` can take a while. Bound the cost by
  narrowing the candidate set (`columns=`, `max_pairs=`) or downsampling
  rows (`sample_size=`). There is no built-in `joblib`/multiprocessing
  path today; if you need one, parallelize across columns at the call site
  (each `profile_pair` is independent) or open an issue.
- **Direction matters for shape, not for detection.** The shape diagnostics
  describe `E[y | x]`, so `scan_target(df, "Y")` (which profiles
  `profile_pair(candidate, target)`) characterizes each candidate as a *predictor*
  of the target — the right question for feature screening. But if a candidate was
  generated *from* the target (`candidate = f(target)` — a step, saturation,
  sigmoid, sinusoid, or fan of variance), its shape only shows in the reverse
  orientation. The association strength (Pearson/Spearman/dCor/MI) is the same
  either way — only the shape flips. Pass `direction="reverse"` to profile
  `E[candidate | target]`, or `direction="both"` to get a "Shape differs by
  direction" section that flags candidates whose reverse shape is structured while
  their predictive shape looks linear — a hint the candidate is driven by the
  target. Read a reverse shape as *how the candidate depends on the target*, not
  as predictive of it.

If you are not sure which mode to use: start with `lite`. Move to
`standard` when an analyst suspects nonmonotonic structure that the lite
metrics aren't catching. Use `deep` when leverage or asymmetric
dependence is the question and you want the fullest set of diagnostics —
it includes everything `standard` computes, so it needs the same
`corrsleuth[standard]` extras.

## Further Reading

- [README](../README.md) — installation, quickstart, full API surface.
- [Methodology](methodology.md) — the statistical "how it works": the pipeline,
  each measure's assumptions, the `disagreement_score`, the label cascade, and
  the bootstrap-stability approach. This guide is the field manual; that doc is
  the theory.
- [thresholds-and-rationale.md](thresholds-and-rationale.md) — every threshold
  in the package: what it gates, its value, the rationale, and how to override
  the label-driving ones.
- [Nonlinear metrics design note](development/nonlinear-metrics-design.md) —
  internal design note on why Chatterjee's ξ was chosen over HSIC, MGC, and MIC,
  and which other nonlinear measures were deferred.
- [Shape diagnostics design note](development/shape-diagnostics-design.md) —
  internal design note on why `bin_lof_r2_gain` and `sq_corr` were added, the
  misses they fix, and how the originally-deferred periodic/cyclical case was
  later closed (`bin_reversal_count`).
- [`corrsleuth/heuristics/classifier.py`](../corrsleuth/heuristics/classifier.py)
  — exact thresholds for each label in the cascade.
- [`corrsleuth/heuristics/explanations.py`](../corrsleuth/heuristics/explanations.py)
  — the short narrative each label gets via `result.explain()`.
