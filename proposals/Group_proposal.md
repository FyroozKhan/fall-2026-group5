# Capstone Proposal: Where Do Neural Networks Fail?

## Post-Training Analysis and Novelty Detection Using Neural Network Self-Organizing Maps (NNSOM)

|                |                                                                 |
| -------------- | --------------------------------------------------------------- |
| **Course**     | DATS 6501 Capstone, Fall 2026, The George Washington University |
| **Group**      | Group 5                                                         |
| **Team**       | Fyrooz Anika Khan, Nazish Atta                                  |
| **Supervisor** | Dr. Amir Hossein Jafari (supervisor and co-author)              |
| **Repository** | https://github.com/nazishatta/fall-2026-group5                  |
| **Version**    | Group proposal, revised 2026-12-06 (final)                      |

The original topic description is kept in [`Project_proposal.md`](Project_proposal.md). This document is the
group's own plan: the questions, data, method, success criteria, roles and timeline, and the outcome of each
question. The full results are in the journal paper (`research_paper/Latex/neurocomputing_paper.pdf`) and the final
report (`reports/Latex_report/Final_Report/Final_report.pdf`); one notebook per phase in `cookbooks/` shows the saved
results, and the code of release v1.0.0 is archived on Zenodo (DOI 10.5281/zenodo.24875729).

---

## 1. Summary

A neural network can score high accuracy and still fail in a systematic way. Saliency maps, LIME and SHAP explain
one prediction at a time; they do not show where in the network's feature space the failures gather. We train a
LeNet-5 CNN, take its 84-dimensional penultimate-layer features (fc2), train a self-organizing map (SOM) on them
with the NNSOM library, and use the map for three tasks: error analysis, novelty detection and guided retraining.
The same pipeline and pre-registered criteria are applied to MNIST and Fashion-MNIST.

**Hypothesis.** SOM topology and quantization signals expose regions of model failure, detect novel inputs, and
can guide retraining that measurably improves the model or its representation. Parts the evidence does not support
are reported as unsupported.

**Outcome in one line.** The map shows _where_ a network fails (supported on both datasets), but the network's own
confidence and the energy score beat it as detectors, and map-guided retraining gave a small, suggestive gain on
MNIST only.

---

## 2. Research questions and outcomes

|         | Question                                                       | MNIST                                                                       | Fashion-MNIST                                                                              |
| ------- | -------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **RQ1** | What does the CNN's feature space look like on the map?        | Purity 98.2% (shuffled labels 17.4%)                                        | Purity 89.3% (17.3%)                                                                       |
| **RQ2** | Do mistakes sit in identifiable map regions?                   | **Supported:** 11 hotspot cells hold 11.1× their share of errors            | **Supported:** 3.9×                                                                        |
| **RQ3** | Do SOM scores detect out-of-distribution (SVHN) images?        | **Supported:** QE AUROC 0.981                                               | **Supported:** QE AUROC 0.789                                                              |
| **RQ4** | Is SOM novelty detection competitive with established methods? | **Not supported:** energy 0.9998, max-softmax 0.9985                        | **Not supported** for SVHN (energy 0.982); on unseen classes QE beats max-softmax (+0.046) |
| **RQ5** | Do SOM-chosen images improve retraining over a random control? | Hotspot error 11.4% → 7.8%; met at image level, **suggestive** across seeds | **Not supported:** 36.0% → 34.0%, interval includes zero                                   |
| **RQ6** | Is the map better organized after retraining?                  | **Not supported:** cells not purer; the hotspots hold fewer mistakes (0.175 vs 0.229) | **Not supported:** no change in purity or order beyond seed noise                          |

Also found: as an error detector a SOM cell is no better than a k-means cell (AUROC 0.685 vs 0.693 on MNIST,
0.811 vs 0.812 on Fashion-MNIST), and confidence is better (0.981, 0.906). Choosing the least-confident images
for retraining works about as well as choosing them from the map. A curriculum ordered by SOM difficulty lowered
accuracy on both datasets.

---

## 3. Data

| Dataset           | Role                                             | Size                                               | Terms                                                                                                      |
| ----------------- | ------------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **MNIST**         | Main dataset                                     | 70,000 grayscale 28×28 digits, 10 classes          | Widely used for research; cite LeCun et al. (1998). Confirm the terms on the original page before release. |
| **Fashion-MNIST** | Second dataset, same pipeline                    | 70,000 grayscale 28×28 clothing images, 10 classes | MIT licence; cite Xiao et al. (2017)                                                                       |
| **SVHN**          | Outside (novelty) set for both; never trained on | 26,032 test images, converted to 28×28 grayscale   | Non-commercial use only; cite Netzer et al. (2011)                                                         |

- **Splits:** 70 / 15 / 15% train, validation, test (49,000 / 10,500 / 10,500), stratified by class, seed 42, saved
  so every experiment uses the same split. Pixels scaled to [0, 1].
- **Leakage control:** scaling, the SOM, reference embeddings and the novelty threshold are fitted on training data
  only. Validation chooses checkpoints and settings. The test split is read once for the baseline and once in
  Phase 4, after the protocol was stamped. SVHN is used for evaluation only.
- **Generated data:** checkpoints, embeddings, SOMs and figures are tracked with DVC (S3); small metrics tables
  (`.csv`, `.json`) are kept in git. How to download the data and the trained models is in the README, section
  "Data and model download".

---

## 4. Method

The pipeline diagram is in the README (`demo/project_pipeline/nnsom_project_pipeline.drawio.svg`).

1. **Phase 1, baseline.** LeNet-5 with Adam (learning rate 0.001, weight decay 0.0001, batch 64, 20 epochs, seed
   42); the best validation checkpoint is kept and frozen. The 84 fc2 activations of every image are saved with its
   label, prediction and confidence.
2. **Phase 2, SOM and error analysis (RQ1, RQ2).** A hexagonal 15×15 SOM on the training embeddings, 250 epochs,
   radius 11 → 1, seed 42, trained with a modified NNSOM loop that recomputes each image's best-matching cell every
   epoch. Per-cell purity and error rates; the 11 hotspots are ranked by the Wilson lower bound of their error rate
   on validation data and checked on held-out halves against a label-shuffled baseline, k-means cells and
   max-softmax confidence. The grid-selection rule was not stable (it chose 20×20, then 10×10 after the maps were
   retrained), so 15×15 was adopted by project decision and checked with an equal-budget comparison (no difference
   from 20×20 on MNIST; 15×15 better on Fashion-MNIST); 10×10 and 20×20 reproduce the error clustering. This
   deviation is recorded in `src/v1_mnist/docs/DEVIATIONS.md`.
3. **Phase 3, novelty detection (RQ3, RQ4).** Quantization error (QE) and U-Matrix scores, compared on the same
   embeddings with max-softmax, energy, Mahalanobis, nearest-neighbour distance, Isolation Forest, One-Class SVM
   and an autoencoder. Far novelty: SVHN. Near novelty: five splits with 6 known and 4 held-out classes.
4. **Phase 4, guided retraining (RQ5, RQ6).** A hard pool of training images (hotspot cell, cell purity below 0.95,
   or QE above the 95th percentile), with random and least-confident control pools of the same size and class mix.
   Three augmented copies per image, or a curriculum; five seeds per arm. A new SOM is trained for each retrained
   network.

Every run has an ID that encodes its settings and records its seed, config, library versions and input hashes.
Runs are never overwritten, and unmeasured values are never guessed.

---

## 5. Related work and how this project differs

| Existing work                                                                                        | What it gives                                                | What this project adds                                                                          |
| ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| Saliency, LIME, SHAP (Simonyan et al., 2014; Ribeiro et al., 2016; Lundberg and Lee, 2017)           | Explanation of one prediction                                | A map of where failures gather over the whole dataset                                           |
| Domino and slice discovery (Eyuboglu et al., 2022)                                                   | Groups of hard data, described in text                       | A fixed 2-D map built on the classifier's own features, re-measured after retraining            |
| SOM-VAE and DESOM (Fortuin et al., 2019; Forest et al., 2021)                                        | Better features by training the network and the SOM together | Diagnosis of a fixed network, kept separate from feature learning                               |
| OOD detectors: max-softmax, Mahalanobis, energy, nearest neighbours, Isolation Forest, One-Class SVM | A novelty score                                              | The same map gives a novelty score and the location of errors, compared against those detectors |
| Hard-example mining and curriculum learning                                                          | Retraining schedules                                         | Retraining images chosen from the map, tested against random and least-confident controls       |

ODIN, Deep SVDD and ViM, named in the first version of this proposal, were not run; the paper states this.
The full literature review is in the paper and the final report.

---

## 6. Success criteria

The criteria below were fixed in the phase protocols before the test split was used (RQ2:
`ERROR_PATTERN_ROBUSTNESS_CRITERIA.md`; RQ5: `RETRAINING_PROTOCOL.md`, stamped 2026-11-03 for MNIST and 2026-11-22 for
Fashion-MNIST) and copied here unchanged on 2026-11-15. Any change is logged in `src/v1_mnist/docs/DEVIATIONS.md`.

|         | Counts as supported if                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Counts as not supported if                                                            |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| **RQ1** | Descriptive only: report cluster purity, class overlap, quantization and topographic error. No pass/fail.                                                                                                                                                                                                                                                                                                                                                                                                  | n/a                                                                                   |
| **RQ2** | Some cells have an error rate whose Wilson lower bound is above the overall error rate, **and** the top 5% of cells (k = max(5, 5% of neurons), picked by Wilson lower bound on one half of validation) hold more than their share of errors on the other half: the median held-out ratio beats the label-shuffled baseline (p < 0.05) and its 2.5th percentile is above 1 (`ERROR_PATTERN_ROBUSTNESS_CRITERIA.md` §3). No fixed percentage is used, so the rule means the same on every dataset and grid. | Errors are spread across cells about as expected by chance.                           |
| **RQ3** | AUROC for the SOM score is above 0.5 with a bootstrap 95% interval that excludes 0.5, on every ID/OOD pair.                                                                                                                                                                                                                                                                                                                                                                                                | The interval includes 0.5.                                                            |
| **RQ4** | Reported honestly against all baselines. "Competitive" means within 0.01 AUROC of the best baseline: the lower end of the 95% paired bootstrap interval for (SOM AUROC minus best-baseline AUROC) must be above -0.01. Margin fixed on 2026-11-10, after the development results were seen (see `src/v1_mnist/docs/DEVIATIONS.md`). "Better" needs non-overlapping intervals over at least 5 seeds.                                                                                                        | SOM score is clearly worse than simple baselines such as maximum softmax probability. |
| **RQ5** | SOM-guided selection beats the random control on hotspot error rate, as a paired difference over at least 5 seeds with an interval excluding 0, **and** macro-F1 drops by no more than **0.00157** on MNIST and **0.0033** on Fashion-MNIST (2 × the seed-to-seed standard deviation of the `standard` arm's validation macro-F1, measured by the same rule on each dataset before any arms were compared; `RETRAINING_PROTOCOL.md`, stamped 2026-11-03 and 2026-11-22).                                   | Guided and random selection are indistinguishable.                                    |
| **RQ6** | Before/after quantization error, topographic error and purity improve in the direction predicted, beyond seed-to-seed variation.                                                                                                                                                                                                                                                                                                                                                                           | No change beyond noise.                                                               |

---

## 7. Team and roles

Each stage has one lead, and each pull request is reviewed by the other member. Work moves from a feature branch
to `develop` to `main`. MNIST was done first; Fashion-MNIST reuses the same step code with its own settings.

| Stage                                                                 | Lead                           | Contributed       | Reviewer          |
| --------------------------------------------------------------------- | ------------------------------ | ----------------- | ----------------- |
| Repository maintenance, proposal, DVC/S3 versioning, CI               | Fyrooz Anika Khan              | —                 | Nazish Atta       |
| Phase 1: data pipeline, CNN baseline, embedding extraction            | Fyrooz Anika Khan              | Nazish Atta       | Nazish Atta       |
| Phase 2: SOM training, grid selection, static and interactive figures | Fyrooz Anika Khan              | Nazish Atta       | Nazish Atta       |
| Phase 2: cluster analysis and error-pattern analysis (RQ1, RQ2)       | Fyrooz Anika Khan              | Nazish Atta       | Nazish Atta       |
| Phase 3: novelty scoring with SOM and OOD baselines (RQ3, RQ4)        | Nazish Atta                    | Fyrooz Anika Khan | Fyrooz Anika Khan |
| Phase 4: SOM-guided retraining and before/after comparison (RQ5, RQ6) | Fyrooz Anika Khan              | —                 | Nazish Atta       |
| Fashion-MNIST study (all phases)                                      | Fyrooz Anika Khan              | —                 | Nazish Atta       |
| LaTeX reports, literature review and journal paper                    | Fyrooz Anika Khan              | Nazish Atta       | Nazish Atta       |
| Pipeline diagram, final presentation and poster                       | Fyrooz Anika Khan, Nazish Atta | Both              | Both              |
| README and video                                                      | Fyrooz Anika Khan              | —                 | Nazish Atta       |

Revisions after each review were made by the author of that part: Nazish for Phase 3, Fyrooz for the rest.

---

## 8. Timeline

| Date           | Milestone                                                                | Status  |
| -------------- | ------------------------------------------------------------------------ | ------- |
| 2026-09-22     | MNIST baseline, embeddings, first SOM and figures                        | Done    |
| 2026-10-06     | Proposal, literature review draft, success criteria fixed                | Done    |
| 2026-10-20     | Preliminary presentation: RQ1 and RQ2 on MNIST, first RQ3 results        | Done    |
| 2026-11-03     | RQ3 and RQ4: SOM novelty scores and baselines on MNIST                   | Done    |
| 2026-11-10     | RQ5: guided retraining with controls, five seeds (MNIST)                 | Done    |
| 2026-11-22     | Fashion-MNIST Phases 1–4; results frozen                                 | Done    |
| 2026-11-26     | Journal paper (Neurocomputing template) and final report on `main`       | Done    |
| 2026-12-01     | Final deck, poster and dry run; all pull requests merged                 | Done    |
| 2026-12-05     | Release v1.0.0 on Zenodo; DOI, licence and citation file added           | Done    |
| 2026-12-06     | One notebook per phase, data and model download guide, repository layout | Done    |
| **2026-12-08** | **Final presentation, journal submission, 1-minute video**               | Planned |

---

## 9. Deliverables and risks

**Deliverables:** a reusable pipeline (data, CNN, embeddings, SOM, analysis, novelty detection, retraining) with
pinned requirements, tests and CI; results tables and PDF figures for both datasets; one notebook per phase; the
final report; the journal paper; the final presentation, poster and one-minute video; the code archived on Zenodo.

| Risk                                      | How it was handled                                                                               |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Few MNIST errors (92 validation, 86 test) | Wilson bounds, label-shuffled baseline, held-out hotspots, replication on Fashion-MNIST          |
| SOM does not beat strong OOD methods      | Compared with established baselines and reported as found; the error-location result still holds |
| Unstable grid choice                      | 15×15 adopted and the deviation recorded; 10×10 and 20×20 checked for robustness                 |
| One far-OOD set; embedding length         | Length-matched check reported; stated as a limitation                                            |
| Retraining instability                    | Pre-training augmentation check, validation monitoring, random and least-confident controls      |
| Large files and reproducibility           | DVC for large outputs; seeds, run IDs and input hashes recorded; runs never overwritten          |

---

## 10. References

**Explanation and error discovery**

1. Simonyan, K., Vedaldi, A., Zisserman, A. (2014). Deep inside convolutional networks: Visualising image classification models and saliency maps. _ICLR Workshop_.
2. Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. _KDD_.
3. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. _NeurIPS_.
4. Eyuboglu, S., et al. (2022). Domino: Discovering systematic errors with cross-modal embeddings. _ICLR_.

**Self-Organizing Maps**

5. Kohonen, T. (1990). The self-organizing map. _Proceedings of the IEEE_, 78(9).
6. Vesanto, J., Alhoniemi, E. (2000). Clustering of the self-organizing map. _IEEE Transactions on Neural Networks_, 11(3).
7. Fortuin, V., Huser, M., Locatello, F., Strathmann, H., Ratsch, G. (2019). SOM-VAE: Interpretable discrete representation learning on time series. _ICLR_.
8. Forest, F., Lebbah, M., Azzag, H., Lacaille, J. (2021). Deep embedded self-organizing maps for joint representation learning and topology-preserving clustering. _Neural Computing and Applications_, 33.
9. Jafari, A. NNSOM: Neural-network self-organizing map library. https://amir-jafari.github.io/SOM/

**Novelty and out-of-distribution detection**

10. Hendrycks, D., Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. _ICLR_.
11. Liang, S., Li, Y., Srikant, R. (2018). Enhancing the reliability of out-of-distribution image detection in neural networks. _ICLR_.
12. Lee, K., Lee, K., Lee, H., Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. _NeurIPS_.
13. Liu, W., Wang, X., Owens, J., Li, Y. (2020). Energy-based out-of-distribution detection. _NeurIPS_.
14. Ruff, L., et al. (2018). Deep one-class classification. _ICML_.
15. Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation forest. _ICDM_.
16. Scholkopf, B., et al. (2001). Estimating the support of a high-dimensional distribution. _Neural Computation_, 13(7).
17. Sun, Y., Ming, Y., Zhu, X., Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. _ICML_.
18. Wang, H., Li, Z., Feng, L., Zhang, W. (2022). ViM: Out-of-distribution with virtual-logit matching. _CVPR_.
19. Yang, J., et al. (2022). OpenOOD: Benchmarking generalized out-of-distribution detection. _NeurIPS Datasets and Benchmarks_.

**Model and datasets**

20. LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied to document recognition. _Proceedings of the IEEE_, 86(11).
21. Xiao, H., Rasul, K., Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv:1708.07747.
22. Netzer, Y., et al. (2011). Reading digits in natural images with unsupervised feature learning. _NIPS Workshop on Deep Learning and Unsupervised Feature Learning_.
