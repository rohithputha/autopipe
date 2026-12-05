# 0009 — Gate 1 agreement and spec revision

Status: accepted

The agreement score is `accepted / (accepted + fixed)`. Rejected items count as unusable media, not as label
disagreements. If agreement is below 80%, the run returns to the Spec Agent once, with the disagreements as
feedback; the eval set is then re-drafted and reviewed again. After one revision, or if the reviewer sets `force`,
the eval set freezes with the reviewer's corrections, and the report says agreement stayed low. The draft review queue
holds up to 50 items, picked round-robin across data strata.

Unattended mode (`gate_mode: auto`) exists only for tests and examples. A `SimulatedReviewer` answers Gate 1 from
the provided reference labels, and the Run Report says so prominently.
