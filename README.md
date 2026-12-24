# jaguar-reid-learning

A structured learning journal and code workspace for the **Jaguar Re-Identification Challenge** — teaching a machine to recognize *individual* jaguars from photographs (Pantanal, Brazil, 31 known individuals).

## Why this project exists

Not "is this a jaguar?" but "which jaguar is this?". That is **re-identification (Re-ID)**: given a *query* image, retrieve other images of the same individual from a *gallery*. It is a retrieval problem, not a classification problem — a distinction that decides whether your pipeline works at all.

## Challenge facts (as of 2026-12)

| Item | Value |
|---|---|
| Training data | 1,895 images, 31 identities |
| Identity distribution | long tail: Marcela (183), Ousado (179), Medrosa (170) ... Bernard/Ipepo (13) |
| Test set | 137,270 image *pairs* (371 x 370 all-vs-all), predict a similarity score per pair |
| Metric | identity-balanced mAP (retrieval, higher = better) |
| Scored by | pairwise similarity, **not** class labels |

Public dataset: [jaguaridentification/jaguars on Hugging Face](https://huggingface.co/datasets/jaguaridentification/jaguars) (CC-BY, Porto Jofre / Pantanal, images courtesy of the Jaguar ID Project).

## Repository layout

```
docs/
  ROADMAP.md                 # phased study plan, start here
  notes/                     # concept notes written while learning
src/
  reid/metrics.py            # mAP / identity-balanced mAP / CMC, implemented from scratch
  reid/splits.py             # stratified per-identity train/val split
  reid/protocol.py           # frozen query/gallery validation protocol
  reid/reranking.py          # k-reciprocal re-ranking (Zhong et al., simplified)
  reid/losses.py             # batch-hard triplet + ArcFace losses for metric learning
  reid/tta.py                # GeM pooling + flip / multi-scale TTA
  reid/embeddings.py         # torchvision embedding extractor (optional dependency)
  reid/error_analysis.py     # per-identity AP, worst queries, impostor pairs
  reid/real_data.py          # Parquet loader for the public jaguar dataset
  baseline/run_synthetic_baseline.py  # end-to-end retrieval demo, runs without GPU
  experiments/run_patterned_images_experiment.py  # simulated coat-pattern Re-ID, 3 extractors compared
  experiments/run_triplet_training.py  # metric-learning fine-tuning + blend sweep (Phase 4/5)
  experiments/run_real_jaguar_experiment.py  # real-data baseline + trick re-measurement + error analysis
tests/
  test_*.py                  # metrics, protocol, reranking, losses, TTA, error analysis, embeddings, real data
journal/                     # one dated study log per session
.github/workflows/ci.yml     # runs the tests on every push
```

## How to study with this repo

1. Read `docs/ROADMAP.md` and pick the current phase.
2. Do the phase's exercise **in code**, not just in your head — every phase has a concrete deliverable in `src/`.
3. Write concept notes in `docs/notes/` in your own words (notes explain the *why*, code proves the *how*).
4. Log the session in `journal/YYYY-MM-DD.md`: what was learned, what broke, what is next.
5. Commit and push — small, frequent, honest commits.

## Quick start

```bash
python -m pip install numpy pytest   # torch/torchvision optional, see src/reid/embeddings.py
python -m pytest tests/ -v           # metric implementations are tested
python src/baseline/run_synthetic_baseline.py
```

## References

- Jaguar ID Project (citizen science source of the data): https://www.jaguaridproject.com
- HotSpotter — patterned species instance recognition (classic local-feature animal Re-ID)
- Kaggle "Jaguar Re-ID" competition notes: retrieval-first pipelines (embedding + similarity + reranking) vastly outperform classification heads on this metric

## License

All rights reserved for now. The license will be decided as the project evolves.
Feedback, issues and discussions are welcome.
For permission to use, please open an issue or contact me.
