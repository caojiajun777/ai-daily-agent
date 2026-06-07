# Failure Modes

This document lists the failure modes the evaluation layer is designed to surface.

## Candidate Selection

- `low_source_reliability`: item relies on weak or anonymous evidence.
- `stale_duplicate`: item repeats old news or overlaps with a stronger candidate.
- `marketing_without_signal`: item is mostly launch language without technical or reader value.
- `overpromoted_minor_update`: a big-company update is ranked too highly despite low impact.
- `underpromoted_benchmark_or_policy`: high-value benchmark, safety, policy, or pricing signal is missed.

## Report Quality

- `hallucinated_claim`: report adds claims, numbers, or links not supported by inputs.
- `weak_uncertainty_handling`: rumor or secondary reporting is written as confirmed fact.
- `low_information_density`: prose is generic or repetitive.
- `missing_reader_implication`: report does not say who is affected or what to watch next.
- `poor_platform_fit`: report is hard to scan or unsuitable for daily/social publishing.

## Agent Trajectory

- `incomplete_workflow_trace`: required stages are missing.
- `missing_step_rationales`: decisions are recorded without explanations.
- `missing_evidence_usage`: trace does not show source or evidence propagation.
- `no_filtered_items_recorded`: selection cannot be audited because dropped items are invisible.
- `critique_without_revision`: critique exists but no repair step follows.
- `missing_final_acceptance_reason`: final report is accepted without a clear reason.

## Why These Matter

For agent evaluation, the final answer is not enough. A system can produce a plausible report while making poor ranking decisions, ignoring weak evidence, or skipping self-correction. These failure modes make that behavior visible and testable.
