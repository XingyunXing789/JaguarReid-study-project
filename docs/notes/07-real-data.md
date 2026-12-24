# Real-data baseline and trick re-measurement (Phase 3 + Phase 5 + Phase 6)

Verified by `src/experiments/run_real_jaguar_experiment.py`, 2026-12-24.
All numbers use the SAME frozen `ValidationProtocol` (seed 0,
`val_fraction=0.25`, `min_val_per_identity=2`), and every arm passes the
protocol-preservation check (per-identity APs re-aggregate to the reported
balanced mAP within float64 rounding, `<= 1e-12`; zero skipped queries).

## Dataset

`jaguaridentification/jaguars`, `cropped_head` split (2 Parquet shards,
3,098 images, 32 named identities, 19..297 images per identity, median 64.5,
long-tail ratio 15.6x). Head: Medrosa (297); tail: Kasimir (19). Note the
public dataset has 32 named identities while the competition describes 31 —
the split/identity set must be checked before using these numbers as a
leaderboard proxy.

Downloaded through the `hf-mirror.com` mirror (the direct `huggingface.co`
endpoint still times out through the local proxy). `src/reid/real_data.py`
decodes the embedded JPEG bytes into `data/jaguars/images/<identity>/` once
(idempotent cache, gitignored) and returns ordinary paths.

ImageNet-pretrained ResNet-18 weights were mirrored from OpenMMLab
(`resnet18_batch256_imagenet_20200708-34ab8f90.pth`) and converted to the
torchvision state-dict layout in `~/.cache/torch/hub/checkpoints/`. This also
exposed a real bug in `build_backbone`: it hardcoded `weights="IMAGENET1K_V2"`
which raises `KeyError` for `resnet18` (only V1 exists); fixed by using
`"DEFAULT"` so each model selects its own default ImageNet weights.

## Phase 3: the first REAL number

| Backbone | balanced mAP | unbalanced mAP | CMC rank-1 | CMC rank-5 |
|---|---|---|---|---|
| ImageNet-pretrained ResNet-18 @224 | **0.3101** | 0.2931 | 0.8067 | 0.8918 |
| Random-init ResNet-18 @224 | 0.2099 | 0.2000 | — | — |

Pretraining adds +0.1002 balanced mAP. The striking gap between CMC rank-1
(0.8067) and balanced mAP (0.3101) is the story of this dataset: the correct
individual is often the *first* match, yet many other photos of the same
jaguar sit far down the 776-image ranking. Rank-1 alone would hide a weak
full-ranking descriptor; the identity-balanced mAP metric exposes it.

## Phase 5 tricks, re-measured on real photographs

| Trick | balanced mAP | Delta vs pretrained@224 |
|---|---|---|
| Pretrained baseline @224 | 0.3101 | — |
| k-reciprocal rerank (blend 1.0 / 0.7 / 0.5 / 0.3) | 0.3101 | 0.0000 (neutral) |
| k-reciprocal rerank (blend 0.0, pure rerank) | 0.1281 | -0.1820 |
| GeM pooling (p=3) | 0.2993 | **-0.0107** |
| Multi-scale TTA (224 + 256) | **0.3227** | **+0.0126** |
| Resolution 112 | 0.2577 | -0.0524 |
| Resolution 320 | **0.3306** | **+0.0205** |

Lessons that only real data could teach:

1. **"Low resolution is better" was a random-init artifact.** With pretrained
   weights the trend reverses monotonically: 112 (0.2577) < 224 (0.3101) <
   320 (0.3306). Spot detail survives and helps when the filters are
   meaningful. This settles the open question from notes 05 and 06.
2. **GeM pooling hurts here** (-0.0107), reversing the +0.054 synthetic
   random-init gain. A trick validated on one feature regime must be
   re-measured on real/pretrained features, never assumed portable.
3. **Multi-scale TTA helps** (+0.0126), consistent with the triplet-trained
   synthetic result and consistent with the theory that plausible rescaling
   (unlike horizontal mirroring) stays in-distribution for wildlife photos.
4. **k-reciprocal re-ranking is neutral** at blend >= 0.3 on this 776-image
   gallery; pure reranking (blend 0.0) collapses the score. Its synthetic
   gains did not transfer; keep it as an optional, always-swept knob.

## Phase 6: real long-tail and worst-query inspection

- **count-vs-AP correlation: -0.125** (weak negative). This is much weaker
  than the synthetic dry run's -0.498: rarity alone does not explain failure.
  The worst identity is Abril (8 queries, AP 0.0937), while the best is
  Pollyanna (6 queries, AP 0.7017) — similarly rare identities at opposite
  ends. Individual appearance, pose, and image quality matter more than
  head/tail membership.
- **Dominant impostor pairs** (queries whose top-1 match was another
  identity): Marcela -> Kamaikua (4), Medrosa -> Kwang (4), Ousado -> Medrosa
  (3), Medrosa -> Alira (3), Ariely -> Pixana (3). These are the concrete
  sibling/look-alike candidates to inspect visually.
- **Worst queries** (real filenames, for human inspection): `01670.jpg`
  (Bernard, AP 0.0034, top-1 Tomas), `01673.jpg` (Bernard, AP 0.0036, top-1
  Ipepo), `02921.jpg` (Pollyanna, AP 0.0069, top-1 Alira), `00341.jpg`
  (Bororo, AP 0.0100, top-1 Solar), `02061.jpg` (Abril, AP 0.0104, top-1
  Ousado).

## Reproduce

```bash
# Place cropped_head-0000{0,1}-of-00002.parquet in data/jaguars/ first
python src/experiments/run_real_jaguar_experiment.py
python src/experiments/run_real_jaguar_experiment.py --max-per-identity 10  # quick smoke test
```

Machine note: all 7 full passes take ~15 minutes on CPU (16 threads) for
3,098 images.
