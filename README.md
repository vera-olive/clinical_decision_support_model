## The Problem

In clinical settings, the **same small set of symptoms** can map to **multiple common conditions**.

## The Model

This notebook demonstrates a simplified and transparent **decision support model** that could be used to aid healthcare workers' assessment of patients. It takes a symptom set and returns a ranked list of plausible conditions, normalized into probability-like scores. An optional score threshold can be applied to avoid suggesting low-confidence conditions. The scorer is **Naive Bayes–style** in the sense that it assumes symptom independence, making it easy to audit and explain to clinicians and non-technical stakeholders.

#### Why Naive Bayes?

Naive Bayes applies the Bayes’ theorem with a “naive” assumption of conditional independence between every pair of features. In this demo, we use a Naive Bayes–style evidence accumulation approach (multiplying symptom weights) to produce an interpretable ranking that doesn't require a large labeled dataset.

This approach provides:

- interpretability over raw performance,
- a strong baseline that works well in sparse-data environments.
 
This baseline could be improved over time by:

- refining symptom–condition likelihood estimates (e.g. from literature or available data),
- adding priors by region/season/age group,
- expanding the symptom vocabulary and condition set,
- replacing the feature independence assumption with richer models once data supports it.

#### Validation [future work]

- Predicted rankings are validated against a set of symptom combinations with expected condition rankings.
- [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall) are calculated for each prediction.

### Success criteria

- Produces sensible ranked conditions for symptom sets.
- Avoids suggesting irrelevant conditions.
- Is explainable enough that a stakeholder can understand why a condition is suggested.

> **Disclaimer**: This is a demo of a modelling approach for portfolio purposes and **not** a diagnostic tool meant for real clinical decision-making.