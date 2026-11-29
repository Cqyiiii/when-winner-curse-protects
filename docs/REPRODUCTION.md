# Reproduction notes

## Evidence source

The release is derived from the final manuscript source bundle supplied by the
authors, `winner_curse_manuscript_v5_arxiv_final_source.zip`, and its reviewed
paper-writing pack. Only released outcomes are included. The original experiment
directories remain unchanged.

The JSON fact file retains numerical evidence needed for the paper and plotting.
Operational event logs, cloud-instance records, budgets, local absolute paths,
source-code snapshots embedded in JSON, and unrelated historical planning metadata
were removed from this distribution. No numerical result was changed.

## Correctness-array schema

All arrays load with `numpy.load(..., allow_pickle=False)`. `N` is the number of
cohorts. `s_parent` is `[N, 3, 256]`; `s_child`, `f_parent`, and `f_child` are
`[N, 256]`; `t_parent` and `t_child` are `[N, 2048]`.

`s_child` belongs to the selected parent's preassigned child. Select the parent
with `s_parent.sum(axis=2).argmax(axis=1)`, preserving the lowest-index tie rule.
The occurrence order in each stream is the frozen audit order. Reused items cost
one new child evaluation; fresh pairs are atomic and cost two new evaluations.
Subtract binary arrays only after converting to a signed dtype.

`v2_released_compact.npz` has 64 cohorts (40 Qwen3-8B and 24 Mistral-7B),
policy actions `[64, 8]`, and primary budget 334. `FreshExact256` is an
over-budget uncurtailed diagnostic, not a same-budget comparator.

`banking77_released_compact.npz` has 48 Qwen3-8B cohorts, five budgets
`[256, 300, 334, 400, 512]`, and actions `[48, 5, 7]`. Its primary budget is
256, prespecified secondary budget is 334, and intermediate-budget curves are
descriptive. The two studies' prospective samples sum to 112, not 224;
the other 112 LLM cohorts in the paper are historical.

Training/split assignments and seeds are in the compressed JSON manifests in
`configs/`. Their prospective status fields describe the original freeze time;
the distributed correctness arrays were released later under the original gates.
No still-quarantined stream is included.

## Inference

Deployment accuracy is the selected parent accuracy plus the policy's binary
acceptance action times the paired child-minus-parent test gain. The unit for
primary inference is a cohort. The inflection family has 12 contrasts (four
comparators in each of pooled/Qwen/Mistral populations), adjusted separately for
one- and two-sided tests. Banking77 uses separate four-contrast families at its
primary and secondary budgets. Conditional Hoeffding intervals isolate independent
test-item sampling with fitted models and actions held fixed.

`cohort_statistics.py` retains undefined nonzero-mean zero-variance tests as
undefined; Holm consumes such a slot with p = 1. It does not fabricate p = 0.

The theory maps average binomial discordance counts and exact repair tails under
the stated iid law. Rational Bernstein calibration certifies fresh cutoffs over
the entire discordance interval [0,1]. Such an enlarged fresh cutoff must not be
transferred to reused observations. The selected-winner theorem is established
by the paper's proof, not by the synthetic tests or observed cohort counts.

## What a successful quick start establishes

- Every released policy action agrees with the reconstructed S/F-only policy.
- Exact audit actions and query costs match the frozen complete-stream replay.
- Released deployment means, primary t intervals/p-values, Holm adjustments, and
  conditional intervals are reproduced from paired test correctness arrays.
- Both power maps and all included null curves match the reviewed arrays.
- Small exhaustive tests independently check completion extrema and pair costs.

These checks do not retrain the original LLMs or establish generalization to new
model families, task mixtures, dependent evaluation rows, or adaptive children.
No new scientific result is claimed by the cleanup and repository upload.
