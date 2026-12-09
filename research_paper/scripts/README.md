# Paper scripts (`research_paper/scripts/`)

Scripts that prepare the figures and the submission files of the journal paper. They only read saved results in
`outputs/`; none of them runs a new experiment or changes a result value. Run them from the repository root.

| File | What it does |
|---|---|
| `label_error_maps.py` | Adds a bold outline and a "true class → predicted class" label to every hotspot cell of the validation error maps, and a key below each map. The original maps are kept unchanged. |
| `paper_figures.py` | Redraws three wide figures at print size: the SVHN overlay maps, the CF1/CF2 confusion matrices and the hotspot examples, for both datasets. |
| `package_submission.py` | Prepares the journal upload in three steps: `strip-titles` (moves figure titles into the captions), `highlights` (writes `Highlights.docx`) and `package` (writes `../submission_package/`). `all` runs the three steps. |
| `diagrams/` | TikZ sources of the paper's explanatory diagrams: the study pipeline (`fig_pipeline.tex`), how the SOM works (`fig_som.tex`) and the end-to-end comparison (`fig_endtoend.tex`). `pipeline.tex`, `som.tex` and `endtoend.tex` build each diagram on its own page. |

## Usage

```bash
python research_paper/scripts/label_error_maps.py --out research_paper/Latex/Fig
python research_paper/scripts/paper_figures.py --out research_paper/Latex/Fig
python research_paper/scripts/package_submission.py all
```

Build the paper first (see [`../Latex/README.md`](../Latex/README.md)) so that the `.bbl` file is current before
running `package_submission.py package`.

The two figure scripts were written with Claude Sonnet 5.5 (Anthropic) and checked by the authors, as stated in the
paper's declaration of generative AI use.
