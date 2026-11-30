<h1 align="center">Where do accurate CNNs fail?</h1>
<h3 align="center">Post-Training Analysis and Novelty Detection Using Neural Network Self-Organizing Maps (NNSOM)</h3>

<p align="center">
  <a href="https://github.com/nazishatta/fall-2026-group5/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/nazishatta/fall-2026-group5/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c">
  <img alt="Datasets" src="https://img.shields.io/badge/datasets-MNIST%20%7C%20Fashion--MNIST-informational">
</p>

<p align="center">
  Fyrooz Anika Khan · Nazish Atta · Dr. Amir Hossein Jafari<br>
  The George Washington University · DATS 6501 Data Science Capstone · Group 5
</p>

---

A neural network can score high accuracy and still fail in a systematic way. Saliency maps, LIME and SHAP explain
one prediction at a time. This project asks a different question: **where in a trained network's feature space do
its mistakes and its unfamiliar inputs gather?** We train a LeNet-5 CNN, take its 84-dimensional features, fit a
self-organizing map (SOM) on them with the [NNSOM](https://amir-jafari.github.io/SOM/) library, and use the map for
three tasks: error analysis, novelty detection and guided retraining. The same pipeline runs on MNIST and
Fashion-MNIST.

The full write-up is the paper in [`research_paper/`](research_paper/Latex/neurocomputing_paper.pdf); the combined
report is [`combined_report_v2.pdf`](reports/Latex_report/v1_mnist_fashion_mnist_report/combined_report_v2.pdf).

## At a glance

- **The map shows where errors fall.** Classes form distinct map regions (purity 98.2% on MNIST, 89.3% on
  Fashion-MNIST, against about 17% with shuffled labels), and 11 hotspot cells hold 11.1 and 3.9 times their share
  of the mistakes.
- **The map is not the best detector.** Network confidence ranks mistakes better, and the energy score detects far
  novelty (SVHN) better. On unseen clothing classes the map's quantization error beats confidence (+0.046 AUROC).
- **Guided retraining helps a little.** On MNIST the hotspot error falls from 11.4% to 7.8% (suggestive across
  seeds); on Fashion-MNIST the gain is not significant. Choosing the least-confident images works about as well.

## Pipeline

<p align="center">
  <img src="demo/project_pipeline/nnsom_project_pipeline.drawio.svg"
       alt="NNSOM project pipeline"
       width="100%">
</p>

## What works, what does not, and what works best

Values are MNIST / Fashion-MNIST. LeNet-5 reaches 99.18% / 90.90% test accuracy.

| Task                                   | SOM result                                                                     | What works best                                         |
| -------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------- |
| Class structure and error location     | Works: purity 98.2% / 89.3%; errors 11.1 / 3.9 times their share in 11 cells   | The map itself                                          |
| Error detection (AUROC)                | Does not beat simpler methods: 0.685 / 0.811 (k-means 0.693 / 0.812)           | Network confidence (0.981 / 0.906)                      |
| Far novelty, SVHN (AUROC)              | Detects it, but weaker: QE 0.981 / 0.789                                       | Energy score (0.9998 / 0.982)                           |
| Near novelty, unseen classes (AUROC)   | Higher than max-softmax on Fashion-MNIST (+0.046); inconclusive on MNIST       | Nearest-neighbor distance (0.966 / 0.842)               |
| Guided retraining (hotspot test error) | MNIST 11.4% → 7.8% (suggestive); Fashion-MNIST 36.0% → 34.0% (not significant) | Least-confident selection (not significantly different) |
| Curriculum learning                    | Does not work: accuracy falls on both datasets                                 | Plain training                                          |

All results come from five retraining seeds, with success criteria and thresholds fixed before the test split was
used. See the paper for intervals, controls and the caveats.

## Quick start

```bash
git clone https://github.com/nazishatta/fall-2026-group5.git
cd fall-2026-group5
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "dvc[s3]"
```

Data, models and large outputs are stored with DVC on S3 (`s3://dats-capstone/shared/group5/dvc-cache`). To download
them you need AWS access to the `dats-capstone` bucket (run `aws configure`), then:

```bash
dvc pull
```

Then, from the project root:

```bash
python -m pytest src -q                                                          # tests, both datasets
python src/v1_mnist/component/pipeline/run_all.py --from data_pipeline --dry-run # list every step, run nothing
python src/v1_mnist/component/pipeline/run_all.py --skip-training                # MNIST analysis steps
bash src/v1_fashion_mnist/shellscripts/run_pipeline.sh                           # the same pipeline, Fashion-MNIST
```

MNIST and Fashion-MNIST download through torchvision on first run. Which runners to use, and the Phase 4 test-split
stop point, are explained in [`src/v1_mnist/component/pipeline/README.md`](src/v1_mnist/component/pipeline/README.md).

## Repository map

Every folder has a README that says what is in it.

| Folder                                                         | Contents                                                                                      |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [`src/v1_mnist/`](src/v1_mnist/docs/README.md)                 | Code, protocols and tests, by phase and step (p1 baseline, p2 SOM, p3 novelty, p4 retraining) |
| [`src/v1_fashion_mnist/`](src/v1_fashion_mnist/docs/README.md) | Fashion-MNIST settings, protocols and tests; it runs the same step code                       |
| [`outputs/`](outputs/README.md)                                                     | Results for each dataset, in the same phase and step folders (large files in DVC)             |
| [`reports/`](reports/README.md)                                | LaTeX reports and the progress report                                                         |
| [`research_paper/`](research_paper/Latex/README.md)            | The journal paper: LaTeX source, figures and submission package                               |
| [`presentation/`](presentation/README.md)                      | Slides, poster and video notes                                                                |
| [`demo/`](demo/README.md)                                      | Pipeline diagram and interactive HTML plots                                                   |
| [`proposals/`](proposals/README.md)                            | The project proposal and the group proposal                                                   |
| [`.github/workflows/`](.github/workflows/README.md)                                           | The automatic test run on every push and pull request                                         |

## Reproducibility

Every reported number traces back through config → raw result → processed metric → table or figure. All settings
are in `component/configs/*.yaml`, all package versions are pinned in `requirements.txt`, and each run has an ID
and records its seed, config, library versions and input hashes. Every change to a written rule is logged in
[`src/v1_mnist/docs/DEVIATIONS.md`](src/v1_mnist/docs/DEVIATIONS.md) and
[`src/v1_fashion_mnist/docs/DEVIATIONS.md`](src/v1_fashion_mnist/docs/DEVIATIONS.md). The full statement is in
[`src/v1_mnist/docs/REPRODUCIBILITY.md`](src/v1_mnist/docs/REPRODUCIBILITY.md).

Figures are saved as PDF only. Small results (`.json`, `.csv`) are kept in git; large files are tracked with DVC.

## Limitations

- One CNN (LeNet-5) and two small grayscale datasets; the results may not carry over to other networks or data.
- The headline SOM and the SVHN results use one network and one SOM seed. SVHN differs from the normal images
  mainly in embedding length, which partly explains the novelty scores.
- Hotspots are defined by the SOM, which gives the SOM-guided retraining arms a built-in advantage on hotspot error.
- With five seeds, only large differences can be resolved; the MNIST retraining gain is suggestive, not conclusive.
- The training loop of NNSOM was modified (the winning cells are recomputed every epoch); this is stated in the paper.

## Technologies

PyTorch, [NNSOM](https://amir-jafari.github.io/SOM/), scikit-learn, NumPy, Matplotlib, Plotly, pytest, DVC (S3), LaTeX

## Team

|                                              | Fyrooz Anika Khan | Nazish Atta |
| -------------------------------------------- | :---------------: | :---------: |
| Repository, DVC/S3 versioning, CI            |         ⬤         |             |
| Phase 1 · Model training baseline            |         ⬤         |      ◦      |
| Phase 2 · SOM training and visualization     |         ⬤         |      ◦      |
| Phase 2 · Cluster and error-pattern analysis |         ⬤         |      ◦      |
| Phase 3 · Novelty detection                  |         ◦         |      ⬤      |
| Phase 4 · Guided retraining                  |         ⬤         |             |
| Fashion-MNIST study (all phases)             |         ⬤         |             |
| Reports and journal paper                    |         ⬤         |      ◦      |
| Pipeline diagram, presentation and poster    |         ◦         |      ⬤      |

⬤ led &nbsp; ◦ contributed. MNIST was done first; Fashion-MNIST reuses the same step code with its own settings.

<details>
<summary>Details by phase</summary>

- **Phase 1:** Fyrooz wrote the data pipeline and LeNet-5 and the final evaluation and embedding code; Nazish did the
  first evaluation and embedding extraction.
- **Phase 2:** Nazish built the first NNSOM pipeline, the interactive convergence plots and the first cluster and
  error-pattern analysis. Fyrooz built the official 15x15 SOM, batch trainer, grid comparison, Optuna tuning,
  feature-layer ablation and official interactive plot report, and adapted and extended the cluster and error-pattern analysis
  (robustness checks, error-detector baselines).
- **Phase 3:** Nazish built the QE and U-Matrix scores, the classical and distance baselines, the SVHN benchmark and
  its provenance checks. Fyrooz added the held-out-class test, the embedding-length diagnostics and the
  dataset-generic code.
- **Phase 4 and Fashion-MNIST:** Fyrooz.
- **Revisions after each review** were made by the author of that part: Nazish for Phase 3, Fyrooz for the rest.

</details>

Supervisor and co-author: **Dr. Amir Hossein Jafari**, The George Washington University, Data Science Program.
Developed as a capstone project in the GWU MS Data Science program.
