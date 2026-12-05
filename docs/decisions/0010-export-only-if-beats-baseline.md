# 0010 — Export only when the winner beats the baseline

Status: accepted

The winner is the best experiment that meets the spec's constraints (latency, cost); if none does, the best overall
is used and the report says so. Packaging happens only when the winner's primary metric is strictly greater than the
baseline's on the frozen eval set. If not, the run completes with a report and no export. A human at Gate 2 may still
approve a specific experiment explicitly (`experiment_id`) to export it anyway; that override is recorded and shown
in the report. Unattended runs never override.
