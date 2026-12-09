# Final presentation (`presentation/final_presentation/`)

| File | What it is |
|---|---|
| [`Capstone_Group5_final_presentation.pdf`](Capstone_Group5_final_presentation.pdf) | The final presentation as PDF (19 slides) |
| `Capstone_Group5_final_presentation.pptx` | The same slides as PowerPoint |

## What the slides cover

| Slides | Topic |
|---|---|
| 1–3 | Title, research motivation (where do accurate networks fail?) and related work |
| 4 | Phase 1: the LeNet-5 classifier (99.18% on MNIST, 90.90% on Fashion-MNIST) |
| 5–6 | Methodology: from images to embeddings to a self-organizing map, and how the SOM works |
| 7–9 | Phase 2: error analysis on both datasets (map purity 98.2% and 89.3%, 11 error hotspots) and the comparison with network confidence |
| 10–12 | Phase 3: novelty detection, far novelty (SVHN) and near novelty (unseen classes, +0.046 AUROC on Fashion-MNIST) |
| 13–15 | Phase 4: guided retraining (MNIST hotspot error 11.4% → 7.8%), curriculum learning and the new maps after retraining |
| 16 | Contributions and conclusion |
| 17 | Live demo of the interactive SOM maps ([`demo/interactive_plots/`](../../demo/interactive_plots/README.md)) |
| 18 | Thank you and questions |
| 19 | Appendix (for questions only): project delivery and key references |

All numbers come from the paper in [`research_paper/`](../../research_paper/Latex/neurocomputing_paper.pdf).
