# CorrSleuth Documentation

User-facing documentation for the CorrSleuth package. Start with the
[main README](../README.md) for installation and quickstart.

## For analysts using CorrSleuth

- [Methodology](methodology.md) — for statisticians and data scientists: what
  CorrSleuth computes and how it turns those computations into a diagnosis — the
  pipeline, the association measures and their assumptions, the
  `disagreement_score`, the label cascade, bootstrap stability, reproducibility,
  and limitations. Start here if you want to evaluate the approach.
- [Interpretation Guide](interpretation-guide.md) — what each diagnostic
  label means, when each metric can mislead, and what to do next. Covers
  every label with meaning, typical metric pattern, common examples,
  recommended next steps, and caveats.
- [Thresholds and Rationale](thresholds-and-rationale.md) — every cut point
  that drives a label or warning, with its value, location, justification,
  and how to override the label-driving ones. Read this if any threshold
  looks arbitrary.

## For contributors and maintainers

- [development/](development/) — internal planning, architecture, design notes
  (metric and shape-diagnostic selection rationale), and the adoption ticket
  pack that drove the v0.x roadmap.
