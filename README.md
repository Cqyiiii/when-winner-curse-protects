# When the Winner’s Curse Protects

**Exact Update Audits After LLM Model Selection**  
Qianyi Chen and Bo Li · Tsinghua University

[Project page](https://cqyiiii.github.io/winner-curse/) · [Paper PDF](https://cqyiiii.github.io/winner-curse/paper.pdf)

This first code release contains the exact audit methods, deterministic statistical
reproduction from released correctness arrays, the final manuscript figure code,
the frozen synthetic simulator, and the complete project-page source.

## Quick start

Python 3.11 is recommended. On the originating machine, use the Conda `ml` environment.

```sh
conda run -n ml python -m pip install -r requirements.txt
conda run -n ml python -m unittest discover -s tests -v
conda run -n ml python scripts/reproduce_results.py
conda run -n ml python scripts/reproduce_theory.py
```

The default workflow is offline and CPU-only. It does not download model weights,
train a model, request API credentials, or make model calls. Results are written
to `results/`, including a standalone `reproduction.html`, full JSON, and a CSV.

The empirical replay rebuilds every stored policy action for the **64 inflection
and 48 Banking77 prospective cohorts**, verifies exact completion actions/costs,
and recomputes deployment gains, cohort t intervals, conditional Hoeffding
intervals, and the original Holm families. The theory replay recomputes both
power maps, the displayed independent-pair null curves, and two rational fresh
calibration certificates.

## What is included

| Path | Purpose |
| --- | --- |
| `hybridcert.py` | Integer-exact McNemar cutoffs, endpoint audits, completion certificates, rational Bernstein calibration, iid power |
| `cohort_statistics.py` | Paired cohort inference, stratified sensitivity, conditional intervals, Holm adjustment |
| `scripts/reproduce_results.py` | Independent replay from the released binary arrays; comparison with reviewed manuscript facts |
| `scripts/reproduce_theory.py` | Exact binomial-sum power and null-curve reproduction |
| `scripts/plot_figures.py` | All twenty final manuscript panels, using native LaTeX/PGF |
| `scripts/simulate_null.py` | Optional rerun of the frozen 240-cell correlated-candidate simulation |
| `scripts/export_website_data.py` | Refresh project-page JSON/JavaScript/CSV from the included reviewed evidence |
| `data/` | Released correctness arrays, reviewed numerical facts, plotting arrays, and CSV summaries |
| `configs/` | Frozen cohort seeds/split IDs, policy specifications, model revisions, and simulation design |
| `website/` | Static project page, local fonts/KaTeX, figures, data, and the supplied final PDF |
| `docs/REPRODUCTION.md` | Data schema, scope, scientific boundaries, and execution notes |
| `tests/` | Independent tail checks, exhaustive small completion cases, and atomic-pair cost checks |

## Regenerate the manuscript figures

```sh
conda run -n ml python scripts/plot_figures.py
```

This requires `pdflatex` and `pdftoppm` on `PATH`, plus the TeX packages
`type1cm`, `amsmath`, `amssymb`, and `contour`. It writes vector PDFs, 300-DPI PNG
previews, captions, and a numerical manifest to `results/figures/`.
The already reviewed figures are included in `website/assets/figures/`.

## Optional synthetic rerun

```sh
# One original cell, using its frozen seed and 50,000 replicates:
conda run -n ml python scripts/simulate_null.py 0

# All 240 cells, 12,000,000 replicates; deliberately not part of quick start:
conda run -n ml python scripts/simulate_null.py all
```

Completed cells are reused from `results/null_replay/`. The archived 240-cell
aggregates are already included, so figure regeneration needs no new simulations.
For byte-level Monte Carlo reproduction, use the original NumPy 1.26.4 and SciPy
1.16.0 environment. Analytical results do not depend on Monte Carlo random draws.

## Project page

Open `website/index.html` directly, or run:

```sh
conda run -n ml python -m http.server 8000 --directory website
```

The public copy is served at `cqyiiii.github.io/winner-curse/` from the personal
homepage repository. This research repository is private in the first release.
To regenerate its numerical data, run `conda run -n ml python scripts/export_website_data.py`.

## Scope and interpretation

- **This release reproduces the statistical analysis and figures.** It does not
  bundle model weights, raw benchmark text, generated responses, or a turnkey
  retraining pipeline for all 224 historical/prospective LLM cohorts. The frozen
  design and released score arrays are included; new model-generation runs need
  separate execution resources and the original task preparation.
- Selected-winner validity requires iid binary rows, maximum-score selection,
  a fixed tie rule, preassigned potential children, and independent fresh rows
  from the same law. Arbitrary dependence is allowed within an item, not across items.
- The power diagram is an iid mean-shift surrogate, not the exact selected joint law.
- Neither prospective study establishes superiority over FreshUnconditional.
  The inflection Hybrid-minus-AlwaysUpdate contrast passes one-sided Holm-12
  but not two-sided Holm-12. Other non-primary budgets and historical pooling
  remain retrospective/descriptive.
- Cohort t intervals are approximate. Observed nonpositive test gains are not
  known population nulls. Saved calls are virtual incremental audit endpoints,
  not measured training costs or wall-clock speedups.

## Citation

```bibtex
@misc{chen2026winnercurse,
  title = {When the Winner's Curse Protects:
           Exact Update Audits After LLM Model Selection},
  author = {Chen, Qianyi and Li, Bo},
  year = {2026},
  note = {Preprint}
}
```

No arXiv identifier was supplied for this release. Third-party font and KaTeX
licenses are retained under `website/assets/`. A license for the research code
has not yet been selected; repository visibility does not grant reuse rights.
