# Fashion-MNIST final report (`reports/Latex_report/v1_fashion_mnist_final/`)

The whole Fashion-MNIST study in one report, with the same sections as the MNIST final report
(`../v1_mnist_final/`): the CNN baseline, the SOM and its error patterns, novelty detection (SVHN and
unseen clothing classes), guided retraining with the SOM re-analysis and novelty after retraining, an end-to-end
comparison, a Fashion-MNIST/MNIST comparison table, leakage control and limitations. Every number is copied from
the recorded results in `src/v1_fashion_mnist/docs/` (one protocol per phase, with its recorded outcome) and the result
files in `outputs/v1_fashion_mnist/`.

| Path | What it is |
|---|---|
| `fashion_mnist_final_report.tex` / `fashion_mnist_final_report.pdf` | Source and compiled report |
| `File_Setup.tex` | Packages and page style (same as MNIST) |
| `references.bib` | Every cited work (the MNIST final report's list) |
| `fig/` | The figures (PDF), copied from `outputs/v1_fashion_mnist/`. Names start with the phase (`p2_…` to `p4_…`). |
| `tables/` | Tables kept in their own `.tex` files |

In the retraining table, the new-SOM values of the least-confident arm (marked †) come from the secondary
re-analysis run, as on MNIST; n/a marks values that were not part of a run.

## How to build

The reports use `biblatex` with the `biber` back end. From this folder:

```bash
latexmk -pdf fashion_mnist_final_report.tex
```

(or `pdflatex fashion_mnist_final_report`, `biber fashion_mnist_final_report`, then `pdflatex fashion_mnist_final_report` twice). Build files (`.aux`,
`.bbl`, `.bcf`, …) are ignored by git.

The final report covering both datasets, built from this one, is in [`../v1_mnist_fashion_mnist_report/`](../v1_mnist_fashion_mnist_report/README.md).
