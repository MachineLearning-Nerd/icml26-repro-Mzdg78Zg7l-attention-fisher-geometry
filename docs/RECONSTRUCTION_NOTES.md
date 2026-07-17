# Source note

OpenReview (`Mzdg78Zg7l`) and arxiv were not programmatically reachable during
this reproduction (OpenReview returns an anti-bot challenge; no arxiv listing
found). The reproduction is built from:

* the paper's **claims as published** in the challenge `claims.json`, and
* the **abstract** ("...one attention head can implement the Bayes posterior
  and posterior means exactly, and that the posteriors representable by a single
  head are precisely log-linear. The standard exponential-family duality
  identity rewrites the likelihood as a negative Bregman divergence in
  mean/sufficient-statistic space..."),
* using **standard, named background** (exponential families, Bayes' rule,
  softmax attention, the exponential-family mean/duality identity).

The verification is objective (attention output vs an *independently* computed
Bayes posterior) and does not depend on the PDF framing.
