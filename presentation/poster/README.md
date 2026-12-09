# Poster (`presentation/poster/`)

| File | What it is |
|---|---|
| [`Capstone_Group5_Final_Poster_48x36.pdf`](Capstone_Group5_Final_Poster_48x36.pdf) | The project poster as PDF, 48 × 36 in (one page) |
| `Capstone_Group5_Final_Poster_48x36.pptx` | The same poster as PowerPoint, for editing |

## What the poster shows

- **Objective and method:** can a map of a fixed CNN's features locate systematic errors, detect unfamiliar images
  and guide retraining? MNIST and Fashion-MNIST → fixed LeNet-5 → 84-dimensional embeddings → 15 × 15 SOM.
- **Error maps:** the digit and garment confusions on the SOM, with map purity (98.2% and 89.3%) and the held-out
  hotspot ratio (11.1× and 3.9×), next to a short explanation of how the map works.
- **01 Error detection:** SOM cell error rate against network confidence and k-means (AUROC).
- **02 Novelty detection:** unseen Fashion-MNIST classes and SVHN images, with the SOM distance (QE) compared with
  confidence, nearest-neighbor distance and the energy score.
- **03 Guided retraining:** hotspot test error before and after SOM-guided retraining (MNIST 11.4% → 7.8%).
- **Takeaway:** the SOM is most useful for showing where, and between which classes, a CNN fails. The poster also
  lists the main limits and the sources.

All numbers come from the paper in [`research_paper/`](../../research_paper/Latex/neurocomputing_paper.pdf).
