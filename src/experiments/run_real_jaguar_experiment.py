"""Phase 3 + Phase 6 experiment on the REAL jaguar dataset.

Dataset: `jaguaridentification/jaguars`, cropped_head split (3,098 images,
32 identities, long tail 19..297 images per jaguar). Shards are downloaded
separately into `data/jaguars/` (gitignored); see docs/notes/07-real-data.md.

This script closes the questions that synthetic data could not answer:

1. Phase 3: off-the-shelf ImageNet backbone -> cosine similarity -> frozen
   validation protocol -> identity-balanced mAP (the real number).
2. Phase 5: do GeM pooling, multi-scale TTA, and k-reciprocal re-ranking
   help on REAL photographs, or only on synthetic spots?
3. Phase 6: real long-tail count-vs-AP correlation, worst queries by
   filename, and dominant impostor pairs.
4. Phase 6: does "low resolution is better" survive pretrained weights?

Every arm uses the SAME frozen ValidationProtocol and verifies the
protocol-preservation invariant (per-identity APs re-aggregate exactly to
the reported balanced mAP).

Usage:
    python src/experiments/run_real_jaguar_experiment.py
    python src/experiments/run_real_jaguar_experiment.py --max-per-identity 40
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from reid.embeddings import build_backbone, extract_embeddings
from reid.error_analysis import analyze_protocol_errors, per_identity_stats
from reid.protocol import ValidationProtocol
from reid.real_data import (
    describe_dataset,
    discover_parquet_files,
    load_jaguar_dataset,
)
from reid.reranking import k_reciprocal_rerank
from reid.tta import (
    build_multiscale_views,
    extract_embeddings_multiview,
    swap_in_gem_pool,
)

SEED = 0
VAL_FRACTION = 0.25
MIN_VAL_PER_IDENTITY = 2  # every identity has >= 19 images, so partners exist


def score_and_check(
    embeddings: np.ndarray, protocol: ValidationProtocol, tag: str
) -> dict:
    """Evaluate one embedding matrix and enforce the analysis invariant."""
    sims = embeddings @ embeddings.T
    result = protocol.evaluate(sims)
    view = protocol.analysis_view(sims)
    stats = per_identity_stats(
        np.asarray(view["sub"]),
        np.asarray(view["query_labels"]),
        np.asarray(view["gallery_labels"]),
        view["self_positions"],
    )
    recomputed = float(np.mean([s.mean_ap for s in stats]))
    # On 3,000+ rows the two aggregation orders differ only by float64 rounding.
    assert abs(recomputed - result["balanced_mAP"]) <= 1e-12, (
        f"{tag}: per-identity analysis must re-aggregate exactly to balanced mAP "
        f"({recomputed} vs {result['balanced_mAP']})"
    )
    assert result["n_skipped_queries"] == 0, (
        f"{tag}: protocol must have no partnerless queries "
        f"(min_val_per_identity={MIN_VAL_PER_IDENTITY})"
    )
    return {"result": result, "sims": sims, "bundle": analyze_protocol_errors(sims, protocol, k=10)}


def timed_extract(fn, tag: str):
    t0 = time.time()
    emb = fn()
    print(f"  [{tag}] {len(emb)} embeddings in {time.time() - t0:.1f}s")
    return emb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/jaguars")
    parser.add_argument("--image-dir", default="data/jaguars/images")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-per-identity", type=int, default=None)
    parser.add_argument("--skip-random", action="store_true")
    args = parser.parse_args()

    import torch

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    shards = discover_parquet_files(args.data_dir)
    if not shards:
        raise SystemExit(
            f"No parquet shards found in '{args.data_dir}'. Download the "
            "cropped_head shards from jaguaridentification/jaguars first."
        )

    dataset = load_jaguar_dataset(
        shards, args.image_dir, max_per_identity=args.max_per_identity
    )
    summary = describe_dataset(dataset)
    print("Real jaguar dataset:", summary)
    protocol = ValidationProtocol(
        dataset.labels,
        val_fraction=VAL_FRACTION,
        min_val_per_identity=MIN_VAL_PER_IDENTITY,
        seed=SEED,
    )
    print("Frozen protocol:", protocol.describe())

    # --- Arm 1: ImageNet-pretrained ResNet-18 (Phase 3 baseline) --------- #
    torch.manual_seed(SEED)
    model, dim = build_backbone("resnet18", pretrained=True)
    print(f"\nBackbone: ImageNet-pretrained resnet18, dim={dim}")
    emb_pre = timed_extract(
        lambda: extract_embeddings(
            model, dataset.image_paths, batch_size=args.batch_size, image_size=224
        ),
        "pretrained@224",
    )
    pre = score_and_check(emb_pre, protocol, "pretrained@224")
    print(
        "Phase 3 REAL baseline: balanced mAP {:.4f} | unbalanced mAP {:.4f} | "
        "CMC r1 {:.4f} r5 {:.4f}".format(
            pre["result"]["balanced_mAP"],
            pre["result"]["mAP_unbalanced"],
            pre["result"]["CMC_rank-1"],
            pre["result"]["CMC_rank-5"],
        )
    )
    summary["pretrained_224"] = pre["result"]

    # --- Arm 2: random-init reference (same protocol) -------------------- #
    if not args.skip_random:
        torch.manual_seed(SEED)
        model_r, _ = build_backbone("resnet18", pretrained=False)
        emb_rand = timed_extract(
            lambda: extract_embeddings(
                model_r, dataset.image_paths, batch_size=args.batch_size, image_size=224
            ),
            "random-init@224",
        )
        rnd = score_and_check(emb_rand, protocol, "random-init@224")
        print(
            "Random-init reference: balanced mAP {:.4f} | unbalanced mAP {:.4f}".format(
                rnd["result"]["balanced_mAP"], rnd["result"]["mAP_unbalanced"]
            )
        )
        assert pre["result"]["balanced_mAP"] > rnd["result"]["balanced_mAP"], (
            "ImageNet pretraining must beat random-init on this protocol"
        )
        summary["random_init_224"] = rnd["result"]

    # --- Phase 5: k-reciprocal re-ranking blend sweep (no extra forward) - #
    print("\nRe-ranking blend sweep (blend = raw weight):")
    rerank_scores = {}
    for blend in (1.0, 0.7, 0.5, 0.3, 0.0):
        blended = k_reciprocal_rerank(pre["sims"], blend=blend)
        r = protocol.evaluate(blended)
        rerank_scores[blend] = r["balanced_mAP"]
        print(f"  blend={blend:.1f}: balanced mAP {r['balanced_mAP']:.4f}")
    summary["rerank_blend"] = rerank_scores

    # --- Phase 5: GeM pooling on the pretrained backbone ----------------- #
    swap_in_gem_pool(model, p=3.0)
    emb_gem = timed_extract(
        lambda: extract_embeddings(
            model, dataset.image_paths, batch_size=args.batch_size, image_size=224
        ),
        "pretrained+GeM@224",
    )
    gem = score_and_check(emb_gem, protocol, "pretrained+GeM@224")
    print(
        "GeM pooling: balanced mAP {:.4f} (delta {:+.4f} vs avg pool)".format(
            gem["result"]["balanced_mAP"],
            gem["result"]["balanced_mAP"] - pre["result"]["balanced_mAP"],
        )
    )
    summary["pretrained_gem_224"] = gem["result"]

    # --- Phase 6: resolution with pretrained weights --------------------- #
    torch.manual_seed(SEED)
    model_res, _ = build_backbone("resnet18", pretrained=True)
    res_scores = {224: pre["result"]["balanced_mAP"]}
    for size in (112, 320):
        emb = timed_extract(
            lambda size=size: extract_embeddings(
                model_res, dataset.image_paths, batch_size=args.batch_size, image_size=size
            ),
            f"pretrained@{size}",
        )
        res_scores[size] = score_and_check(emb, protocol, f"pretrained@{size}")["result"][
            "balanced_mAP"
        ]
    print("\nPretrained resolution sweep:", res_scores)
    summary["pretrained_resolution"] = {str(k): v for k, v in res_scores.items()}

    # --- Phase 5: multi-scale TTA (real images, pretrained features) ----- #
    views = build_multiscale_views(scales=(224, 256), flips=(False,))
    emb_tta = timed_extract(
        lambda: extract_embeddings_multiview(
            model_res,
            dataset.image_paths,
            views,
            batch_size=args.batch_size,
        ),
        "pretrained multiscale TTA",
    )
    tta = score_and_check(emb_tta, protocol, "pretrained multiscale TTA")
    print(
        "Multi-scale TTA: balanced mAP {:.4f} (delta {:+.4f} vs single view)".format(
            tta["result"]["balanced_mAP"],
            tta["result"]["balanced_mAP"] - pre["result"]["balanced_mAP"],
        )
    )
    summary["pretrained_multiscale_tta"] = tta["result"]

    # --- Phase 6: real-data error analysis ------------------------------- #
    bundle = pre["bundle"]
    print("\n=== Real-data error analysis (pretrained@224) ===")
    print("worst identity:", bundle["worst_identity"])
    print("best identity:", bundle["best_identity"])
    print("count-vs-AP correlation (REAL long tail):", bundle["count_ap_correlation"])
    print("per-identity AP (worst first):")
    for s in bundle["per_identity"]:
        print(f"  {s.identity:<12} n={s.n_queries:>3}  AP {s.mean_ap:.4f}")
    flat = [
        (q, imp, c)
        for q, imps in bundle["impostors"].items()
        for imp, c in imps.items()
    ]
    print("top impostor pairs:")
    for q, imp, c in sorted(flat, key=lambda x: -x[2])[:10]:
        print(f"  {q} -> {imp}: {c}")
    print("worst queries (filename, identity, AP, top-1):")
    for e, ds_idx in zip(
        bundle["worst_queries"], bundle["worst_queries_dataset_index"]
    ):
        print(
            f"  {dataset.filenames[ds_idx]:<12} {e.identity:<12} "
            f"AP {e.ap:.4f}  top1 {e.top1_gallery_label} "
            f"{'OK' if e.top1_correct else 'X'}"
        )
    summary["count_ap_correlation"] = bundle["count_ap_correlation"]
    summary["worst_identity"] = bundle["worst_identity"].identity
    summary["best_identity"] = bundle["best_identity"].identity

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / "real_jaguar_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nAll consistency checks passed. Results saved to outputs/real_jaguar_results.json")


if __name__ == "__main__":
    main()
