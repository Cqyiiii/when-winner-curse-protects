<div align="center">

<img src="website/assets/mark.svg" width="52" height="52" alt="HybridCertified">

# When the Winner’s Curse Protects

### Exact Update Audits After LLM Model Selection

**Qianyi Chen · Bo Li**

School of Economics and Management, Tsinghua University

**[arXiv:2611.41071](https://arxiv.org/abs/2611.41071)** &nbsp; · &nbsp;
**[PDF](https://arxiv.org/pdf/2611.41071)** &nbsp; · &nbsp;
**[HTML](https://arxiv.org/html/2611.41071v1)** &nbsp; · &nbsp;
**[Project Page](https://cqyiiii.github.io/winner-curse/)** &nbsp; · &nbsp;
**[Reproduction Guide](docs/REPRODUCTION.md)** &nbsp; · &nbsp;
**[Citation](#citation)**

Research code · Released evaluation arrays · Offline CPU reproduction

</div>

<br>

<a href="https://cqyiiii.github.io/winner-curse/#idea">
  <img src="docs/assets/audit-overview.svg" width="100%" alt="At a budget of 334 new evaluations, a fresh audit gets 167 pairs. HybridCertified combines 256 cached parent scores with 39 fresh pairs for 295 paired comparisons. Completion certificates preserve the fixed-endpoint decision.">
</a>

## In brief

Picking the best LLM checkpoint on a validation set inflates its score—the *winner’s curse*—so standard practice throws those evaluations away before testing a follow-up update. We prove that for upgrade certification, this bias flips into an exact finite-sample safeguard against false upgrades, letting teams reuse cached scores for up to 2× more paired comparisons and zero-distortion early stopping.

| Reuse the evidence | Certify the update | Stop when the decision is fixed |
| :--- | :--- | :--- |
| Score only the child on cached items; spend the remaining budget on fresh pairs. | Apply an exact one-sided McNemar gate, with finite-sample validity conditional on the selected winner. | Skip unread evaluations only when every possible completion gives the same endpoint action. |

The guarantee requires iid evaluation rows, maximum-score selection with a fixed
tie rule, preassigned potential children, and independent fresh rows from the
same law. Candidate dependence **within each item** may be arbitrary.

## Evidence at a glance

The paper covers **224 LLM cohorts**: 112 historical cohorts and 112 prospective
cohorts across two model families and two task domains. This release includes
the correctness arrays for both prospective studies.

**Historical, power-limited updates.** Across 112 historical inflection cohorts,
HybridCertified improves deployment accuracy over calibrated Fresh by
**+1.03 pp** (95% cohort interval **[0.31, 1.75] pp**), accepting **99/112 updates
(88.4%)** versus **86/112 (76.8%)**. Here the sample-size dividend outweighs
selection drag. This comparison is **retrospective**; historical token caps and
recovery constraints differ from the prospective acquisition protocols. The
[interactive Power map](https://cqyiiii.github.io/winner-curse/#power) explores
the complementary trade-off between more pairs and conservative drag.

**Prospective, mixed-regime updates.** Two outcome-blinded studies combine
beneficial, forgetting, and overfitting recipes. Their primary-budget results are:

| Prospective study | Cohorts | New-evaluation budget | Hybrid gain over retaining the parent | Hybrid minus calibrated Fresh |
| :--- | ---: | ---: | ---: | ---: |
| SIGMORPHON-Mixed | 64 | 334 | +4.51 pp | −0.22 pp [−0.72, +0.27] |
| Banking77-Mixed | 48 | 256 | +5.37 pp | +0.23 pp [−0.90, +1.36] |

Differences are in accuracy percentage points; brackets are approximate 95%
cohort t intervals, without multiplicity adjustment. Calibrated Fresh denotes
`FreshUnconditional`, calibrated for iid fresh pairs. Hybrid also improves over
AlwaysUpdate by **+1.92 pp** in SIGMORPHON-Mixed and **+16.80 pp** in Banking77-Mixed.
The inflection contrast against AlwaysUpdate passes the prespecified one-sided
Holm-12 gate, but not the two-sided gate. See the
[interactive evidence](https://cqyiiii.github.io/winner-curse/#evidence) for
recipe groups, alternative policies, and the original Holm-adjusted tests.

> **When extra pairs have less room to help.** Beneficial updates gain about
> +10–12 pp, and calibrated Fresh already accepts 87.5% of G1 updates in each
> primary prospective study. Hybrid's observed accuracy is close to Fresh's,
> while completion certificates still save more queries. Neither prospective
> study establishes accuracy superiority over calibrated Fresh;
> nonsignificance does not establish equivalence.

**Query savings: what the headline measures.** Completion certificates preserve
each policy's fixed-endpoint decisions while skipping unread evaluations.
One query means one model scored on one item.

| Prospective study | Budget | Hybrid mean calls saved | Fresh mean calls saved | Saved-call ratio |
| :--- | ---: | ---: | ---: | ---: |
| SIGMORPHON-Mixed | 334 | 45.5 | 25.6 | 1.77× |
| Banking77-Mixed | 256 | 96.1 | 48.2 | 2.00× |

The **1.77–2.00×** headline is the ratio of **mean calls saved** by Hybrid to
those saved by calibrated Fresh, computed before rounding. It is not a ratio of
total costs: Banking77's 2.00× saved-call ratio corresponds to **23.1% fewer
remaining audit calls** relative to completion-enabled Fresh. The **71.4%**
headline is **mean savings as a share of the full budget for Banking77 G2b at
B = 256**, a degrading-update recipe group, not the average across all cohorts.
All savings are **virtual replays of frozen query orders**, not measured
training-cost or wall-clock reductions. See the
[evidence scope](https://cqyiiii.github.io/winner-curse/#scope) for details.

<details>
<summary><strong>View the prospective figure panels</strong></summary>

<br>

<table>
  <tr>
    <td width="50%" align="center"><strong>SIGMORPHON · deployment gain</strong></td>
    <td width="50%" align="center"><strong>Banking77 · update acceptance</strong></td>
  </tr>
  <tr>
    <td><img src="website/assets/figures/fig_inflect_net_gain.png" alt="SIGMORPHON policy deployment gains with cohort intervals"></td>
    <td><img src="website/assets/figures/fig_b77_acceptance.png" alt="Banking77 policy acceptance counts by assigned update recipe"></td>
  </tr>
</table>

All twenty manuscript panels are available in the
[figure browser](https://cqyiiii.github.io/winner-curse/#figures), with vector PDFs
and scope notes. G1/G2 are assigned recipe groups, not population truth labels.

</details>

## Reproduce the results

**Python 3.11 · NumPy · SciPy · Matplotlib.** The default workflow runs offline
on a CPU. Model weights, API keys, and training infrastructure are unnecessary.

```sh
git clone https://github.com/Cqyiiii/when-winner-curse-protects.git
cd when-winner-curse-protects

conda run -n ml python -m pip install -r requirements.txt
conda run -n ml python scripts/reproduce_results.py
conda run -n ml python scripts/reproduce_theory.py
conda run -n ml python -m unittest discover -s tests -v
```

If the `ml` environment does not exist, first create it with
`conda create -n ml python=3.11`. Any equivalent Python environment also works.

The scripts write a standalone **`results/reproduction.html`**, JSON evidence,
and a CSV. They check reconstructed decisions and statistics against the
reviewed manuscript evidence.

| Validated in this release | Coverage |
| :--- | :--- |
| Policy replay | 112 cohorts · 2,192 policy decisions |
| Completion certificates | 912 audit actions and query costs |
| Statistical inference | 20 contrasts, including original Holm families |
| Exact theory | 24,462 power-map cells · 18,972 null-curve points |
| Fresh calibration | 2 rational certificates |
| Figure reproduction | 20 panels matched to the final manuscript |

The recorded environment and checks are in [the validation receipt](docs/VALIDATION.json).
The [reproduction guide](docs/REPRODUCTION.md) explains the data schema, estimands,
and exactly what a successful run verifies.

## Repository map

| Entry point | Purpose |
| :--- | :--- |
| [`hybridcert.py`](hybridcert.py) | Integer-exact cutoffs, completion certificates, rational calibration, and iid power |
| [`cohort_statistics.py`](cohort_statistics.py) | Paired cohort inference, stratified sensitivity, conditional intervals, and Holm adjustment |
| [`scripts/`](scripts/) | Empirical replay, theory reproduction, plotting, simulation, and website data export |
| [`data/`](data/) | Released correctness arrays, reviewed numerical facts, plotting arrays, and CSV summaries |
| [`configs/`](configs/) | Frozen seeds, split IDs, model revisions, policies, and simulation design |
| [`tests/`](tests/) | Independent tail checks, exhaustive small completion cases, and atomic-pair cost checks |
| [`website/`](website/) | Project-page source, local assets, twenty figure panels, and the manuscript PDF |

## Further workflows

<details>
<summary><strong>Regenerate all twenty manuscript panels</strong></summary>

```sh
conda run -n ml python scripts/plot_figures.py
```

Requires `pdflatex` and `pdftoppm` on `PATH`, plus the TeX packages `type1cm`,
`amsmath`, `amssymb`, and `contour`. Outputs include vector PDFs, 300-DPI PNGs,
captions, and a numerical manifest in `results/figures/`.

The reviewed figure files are already included in `website/assets/figures/`.

</details>

<details>
<summary><strong>Rerun the frozen synthetic simulation</strong></summary>

```sh
# One original cell: its frozen seed and 50,000 replicates.
conda run -n ml python scripts/simulate_null.py 0

# Full frozen grid: 240 cells, 12,000,000 replicates.
conda run -n ml python scripts/simulate_null.py all
```

Completed cells are reused from `results/null_replay/`. The archived aggregate
results are included, so plotting requires no new simulations. To reproduce the
original Monte Carlo draws, use NumPy 1.26.4 and SciPy 1.16.0. The full simulation
was not rerun as part of the code-release validation.

</details>

<details>
<summary><strong>Preview or update the project page</strong></summary>

Open `website/index.html` directly, or serve it locally:

```sh
conda run -n ml python -m http.server 8000 --directory website
```

Refresh its numerical data from the included evidence with:

```sh
conda run -n ml python scripts/export_website_data.py
```

The public page is hosted at **[cqyiiii.github.io/winner-curse/](https://cqyiiii.github.io/winner-curse/)**
from the personal-homepage repository. Its URL is independent of this code
repository’s name.

</details>

## Reproduction scope

This release reproduces **statistical analyses and figures from released
evidence**. It includes frozen designs and correctness arrays, but not model
weights, raw benchmark text, generated responses, or a turnkey retraining
pipeline for all 224 LLM cohorts.

- The power maps use an iid mean-shift surrogate, rather than the exact selected joint law.
- Historical pooling and non-primary budget sweeps remain retrospective or descriptive.
- Cohort t intervals are approximate; observed nonpositive test gains are not known population nulls.

## Citation

```bibtex
@misc{chen2026winnercurse,
  title = {When the Winner's Curse Protects:
           Exact Update Audits After LLM Model Selection},
  author = {Chen, Qianyi and Li, Bo},
  year = {2026},
  eprint = {2611.41071},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  doi = {10.48550/arXiv.2611.41071},
  url = {https://arxiv.org/abs/2611.41071}
}
```

The paper is available as **arXiv:2611.41071 [cs.AI]** (v1, 30 November 2026).
Machine-readable citations are provided in [`CITATION.cff`](CITATION.cff)
and [`CITATION.bib`](CITATION.bib).

<sub>Third-party font and KaTeX licenses are retained under <code>website/assets/</code>.
A license for the research code has not yet been selected.</sub>
