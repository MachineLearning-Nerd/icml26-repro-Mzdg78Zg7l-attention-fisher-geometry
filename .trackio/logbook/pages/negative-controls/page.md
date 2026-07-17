# Negative controls


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_d265cfcc91b7", "created_at": "2026-07-17T04:55:59+00:00", "title": "Negative control: non-log-linear posterior is unrepresentable"}
-->
A single attention head is *log-linear* in the sufficient statistic, so it cannot represent a posterior with higher-order (e.g. quadratic) dependence on T(x).

**Construction:** two classes, log-odds = (a₀−a₁) + (w₀−w₁)T + (c₀−c₁)T² with nonzero curvature. The second finite-difference of the log-odds is **nonzero** (curved), confirming it is **not log-linear** and therefore **not single-head-representable** (by C2). ✅

This is the falsification counterpart to C2: the characterization is tight — log-linear is both sufficient and necessary.
