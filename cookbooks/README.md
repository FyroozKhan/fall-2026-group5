# Notebooks (`cookbooks/`)

One Jupyter notebook per phase of the project proposal. Each one reads the saved results of the pipeline and shows
that phase's main tables and a chart, for MNIST or Fashion-MNIST. Nothing is trained or recomputed, so each notebook
runs in a few seconds on a laptop.

| Notebook | Phase | What it shows |
|---|---|---|
| `p1_model_training_baseline.ipynb` | 1. Model training baseline | Split sizes, test accuracy with its 95% Wilson interval, per-class precision, recall and F1 |
| `p2_som_training_visualization.ipynb` | 2. SOM training and visualization | Map purity against shuffled labels, hotspot cells and the held-out concentration ratio, a map of the error rate per cell, the most common confusions, the SOM against simpler error detectors |
| `p3_novelty_detection.ipynb` | 3. Novelty detection | SVHN detection by every score (AUROC, AUPR, FPR@95) with paired differences, and the held-out-class test per split with its four pre-registered statements |
| `p4_guided_retraining.ipynb` | 4. Guided retraining | The hard-example pools, test error of every augmentation and curriculum arm, paired comparisons, the new SOMs and novelty detection after retraining |

## How to run

From the repository root, after installing the packages in `requirements.txt`:

```bash
jupyter notebook cookbooks/
```

Open a notebook and run all cells. To switch dataset, set `DATASET` in the first code cell to `"v1_mnist"` or
`"v1_fashion_mnist"`.

The notebooks need only the small result files (`.json`, `.csv`) under `outputs/`, which are kept in git, so
`dvc pull` is not needed for them. They find every result through the dataset's configuration files in
`src/<DATASET>/component/configs/` (the headline SOM from `som.yaml`, run folders from each step's config), so no
run ID or path is written in a notebook.

## Notes

- The notebooks are committed with their outputs stripped. Run them to see the tables and charts.
- The charts are drawn for reading in the notebook only; the figures used in the reports and the paper are the PDF
  files made by the pipeline in `outputs/`.
- To reproduce the results themselves, run the pipeline as described in the root [README](../README.md).
