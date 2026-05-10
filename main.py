#!/usr/bin/env python3
"""Stage 1: SupCon encoder training. Stage 2: RandomForest on frozen embeddings + KPIs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytorch_lightning as pl
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from cesnet_datazoo.datasets.datasets import CESNET_QUIC22

from src.data_loader import (
    build_label_to_category_indices,
    default_quic_config,
    get_device,
    prepare_training_loaders,
)
from src.model import DualPathEncoder
from src.trainer import FlowEncoderModule
from src.utils import (
    collect_embeddings,
    cosine_similarity_kpis,
    measure_forward_latency_ms,
    plot_embedding_umap,
    stage2_stream_test_evaluation,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Context-aware QUIC flow encoder")
    p.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Directory where cesnet-datazoo stores downloaded HDF5 (parent of size folder).",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--train-size",
        type=str,
        default="all",
        help="Training samples: positive integer or 'all' (see cesnet-datazoo DatasetConfig).",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU instead of CUDA/MPS (for debugging or no accelerator).",
    )
    p.add_argument("--stage", choices=["1", "2", "all"], default="all")
    p.add_argument(
        "--encoder-weights",
        type=str,
        default="",
        help="Stage 2: path to encoder state dict (.pt). Default: <output-dir>/encoder.pt",
    )
    p.add_argument("--limit-train-batches", type=int, default=None)
    p.add_argument(
        "--normalizer-max-batches",
        type=int,
        default=None,
        help="Cap batches when fitting context min-max stats (memory friendly).",
    )
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument(
        "--rf-train-subset",
        type=int,
        default=500_000,
        help=(
            "Stage 2: max training rows for RandomForest fit (reduces RAM). "
            "Uses stratified subsampling when possible. Use 0 for no limit (memory intensive)."
        ),
    )
    p.add_argument(
        "--rf-verbose",
        type=int,
        default=1,
        help="Stage 2: RandomForest verbosity (0=quiet, 1+=tree construction progress).",
    )
    p.add_argument(
        "--rf-n-jobs",
        type=int,
        default=-1,
        help="Stage 2: RandomForest n_jobs during fit (default: all cores).",
    )
    p.add_argument(
        "--rf-predict-n-jobs",
        type=int,
        default=None,
        help=(
            "Stage 2: RandomForest n_jobs during predict / streaming. "
            "Default: same as --rf-n-jobs. Use 1 on low-RAM hosts (e.g. Kaggle) to avoid OOM."
        ),
    )
    p.add_argument(
        "--stage2-max-train-embed",
        type=int,
        default=None,
        help=(
            "Stage 2: max train rows to embed (saves RAM). "
            "Default: same as --rf-train-subset when >0; else embed full train split."
        ),
    )
    p.add_argument(
        "--stage2-materialize-test",
        action="store_true",
        help=(
            "Stage 2: load full test embeddings into RAM (legacy; very large). "
            "Default: stream test predictions + UMAP sample without storing full Z_test."
        ),
    )
    p.add_argument(
        "--stage2-kpi-test-samples",
        type=int,
        default=50_000,
        help=(
            "Stage 2: embed at most this many test rows in a second pass for test cosine KPIs. "
            "0 skips test cosine KPI."
        ),
    )
    p.add_argument(
        "--stage2-umap-max",
        type=int,
        default=8000,
        help="Stage 2: test flows (loader order) collected during streaming for UMAP.",
    )
    return p.parse_args()


def parse_train_size(raw: str) -> int | str:
    if raw.lower() == "all":
        return "all"
    return int(raw)


def lightning_accelerator(*, force_cpu: bool) -> str:
    """Trainer accelerator: GPU (CUDA), MPS, or CPU."""
    if force_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "gpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu") if args.cpu else get_device(allow_cpu=args.cpu)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(
        "\n*** Dataset notice ***\n"
        "The first run downloads CESNET-QUIC22-XS under your data root (large download).\n"
        "Ensure free disk space and a stable network before continuing.\n"
    )

    ds = CESNET_QUIC22(str(Path(args.data_root).expanduser()), size="XS", silent=False)

    cfg = default_quic_config(
        ds,
        batch_size=args.batch_size,
        train_size=parse_train_size(args.train_size),
    )
    ds.set_dataset_config_and_initialize(cfg)
    print("Dataset splits configured.", flush=True)

    label_to_cat, _ = build_label_to_category_indices(ds)

    print(
        "Building dataloaders and fitting context normalizer on train data "
        "(can take many minutes on full XS before any embedding progress bar)...",
        flush=True,
    )
    train_loader, _val_loader, test_loader, _norm, _idx = prepare_training_loaders(
        ds,
        normalizer_max_batches=args.normalizer_max_batches,
        device=device,
        allow_cpu=args.cpu,
    )
    print("Dataloaders ready.", flush=True)

    weights_path = Path(args.encoder_weights) if args.encoder_weights else out / "encoder.pt"

    if args.stage in ("1", "all"):
        module = FlowEncoderModule(label_to_category=label_to_cat, lr=args.lr)
        accelerator = lightning_accelerator(force_cpu=args.cpu)
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            accelerator=accelerator,
            devices=1,
            default_root_dir=str(out / "lightning"),
            limit_train_batches=args.limit_train_batches,
            logger=pl.loggers.CSVLogger(str(out / "csv_logs")),
        )
        trainer.fit(module, train_dataloaders=train_loader)
        torch.save(module.encoder.state_dict(), weights_path)
        print(f"\nSaved encoder weights to {weights_path}\n")

    if args.stage in ("2", "all"):
        if not weights_path.is_file():
            raise SystemExit(
                f"Encoder weights not found at {weights_path}. Run stage 1 first or pass --encoder-weights."
            )
        print(f"\n--- Stage 2: loading encoder from {weights_path} ---", flush=True)
        encoder = DualPathEncoder()
        encoder.load_state_dict(torch.load(weights_path, map_location=device))
        encoder.to(device)
        encoder.eval()
        print(
            "Encoder loaded. Extracting train embeddings (tqdm). "
            "Test set is not fully materialized unless --stage2-materialize-test.\n",
            flush=True,
        )

        train_embed_cap = args.stage2_max_train_embed
        if train_embed_cap is None:
            train_embed_cap = args.rf_train_subset if args.rf_train_subset > 0 else None

        Z_train, y_train = collect_embeddings(
            encoder,
            train_loader,
            device,
            desc="Stage2 train embeddings",
            max_samples=train_embed_cap,
        )
        print(
            f"Train embeddings: {Z_train.shape[0]} samples × {Z_train.shape[1]} dims "
            f"(cap={train_embed_cap}).",
            flush=True,
        )

        ci = ds.class_info
        assert ci is not None
        unk = ci.unknown_class_label

        tr_ok = y_train != unk
        n_available = int(tr_ok.sum())
        Xt = Z_train[tr_ok]
        yt = y_train[tr_ok]

        cap = args.rf_train_subset
        if cap > 0 and len(Xt) > cap:
            try:
                Xt, _, yt, _ = train_test_split(
                    Xt, yt, train_size=cap, stratify=yt, random_state=42
                )
            except ValueError:
                idx = np.random.default_rng(42).choice(len(Xt), size=cap, replace=False)
                Xt, yt = Xt[idx], yt[idx]
            print(
                f"RandomForest train subset: {len(Xt)} / {n_available} labeled flows "
                f"(cap={cap}; unknown bucket={unk} excluded from pool).",
                flush=True,
            )
        else:
            print(
                f"RandomForest using all labeled train flows in memory: {len(Xt)} "
                f"(unknown bucket={unk} excluded).",
                flush=True,
            )

        print(
            f"Fitting RandomForest (n_jobs={args.rf_n_jobs}, verbose={args.rf_verbose})...",
            flush=True,
        )
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced_subsample",
            n_jobs=args.rf_n_jobs,
            random_state=42,
            verbose=max(0, args.rf_verbose),
        )
        rf.fit(Xt, yt)
        pred_jobs = (
            args.rf_predict_n_jobs if args.rf_predict_n_jobs is not None else args.rf_n_jobs
        )
        rf.n_jobs = pred_jobs
        print(
            f"RandomForest fit complete. Predict/streaming will use n_jobs={pred_jobs}.",
            flush=True,
        )

        cat_lookup = label_to_cat.numpy()

        if args.stage2_materialize_test:
            print("Embedding full test set (--stage2-materialize-test)...", flush=True)
            Z_test, y_test = collect_embeddings(
                encoder, test_loader, device, desc="Stage2 test embeddings"
            )
            print(
                f"Test embeddings: {Z_test.shape[0]} samples × {Z_test.shape[1]} dims.\n",
                flush=True,
            )
            te_ok = y_test != unk
            pred = rf.predict(Z_test[te_ok])
            acc = accuracy_score(y_test[te_ok], pred)
            print(f"Stage-2 RandomForest test accuracy (known APP labels): {acc:.4f}\n")
            print(classification_report(y_test[te_ok], pred, digits=3))

            print("Computing cosine similarity KPIs (subsampling pairs)...", flush=True)
            kpis_te = cosine_similarity_kpis(Z_test, y_test, cat_lookup[y_test])
            kpis_tr = cosine_similarity_kpis(Z_train, y_train, cat_lookup[y_train])
            print("Cosine similarity KPIs (train):", kpis_tr)
            print("Cosine similarity KPIs (test):", kpis_te)

            max_umap = min(len(Z_test), args.stage2_umap_max)
            print(
                f"Rendering UMAP for {max_umap} test points (may take a few minutes)...",
                flush=True,
            )
            plot_embedding_umap(
                Z_test[:max_umap],
                y_test[:max_umap],
                dataset=ds,
                output_path=out / "umap_test.png",
            )
            print(f"Wrote UMAP plot to {out / 'umap_test.png'}", flush=True)
        else:
            print(
                "Scoring test set with streaming (no full Z_test in RAM).",
                flush=True,
            )
            y_te_true, y_te_pred, Z_umap, y_umap = stage2_stream_test_evaluation(
                encoder,
                test_loader,
                rf,
                device,
                unk,
                umap_max=args.stage2_umap_max,
            )
            if len(y_te_true) == 0:
                print("No known-label test samples; skipping accuracy and report.", flush=True)
            else:
                acc = accuracy_score(y_te_true, y_te_pred)
                print(f"Stage-2 RandomForest test accuracy (known APP labels): {acc:.4f}\n")
                print(classification_report(y_te_true, y_te_pred, digits=3))

            print("Computing cosine similarity KPIs for train (subsampling pairs)...", flush=True)
            kpis_tr = cosine_similarity_kpis(Z_train, y_train, cat_lookup[y_train])
            print("Cosine similarity KPIs (train):", kpis_tr)

            if args.stage2_kpi_test_samples > 0:
                print(
                    f"Second pass: embedding up to {args.stage2_kpi_test_samples} test rows "
                    f"for cosine KPIs...",
                    flush=True,
                )
                Z_te_kpi, y_te_kpi = collect_embeddings(
                    encoder,
                    test_loader,
                    device,
                    desc="Stage2 KPI test sample",
                    max_samples=args.stage2_kpi_test_samples,
                )
                kpis_te = cosine_similarity_kpis(
                    Z_te_kpi, y_te_kpi, cat_lookup[y_te_kpi]
                )
                print("Cosine similarity KPIs (test, capped sample):", kpis_te)
            else:
                print(
                    "Skipping test cosine KPI (use --stage2-kpi-test-samples > 0 to enable).",
                    flush=True,
                )

            if len(Z_umap) == 0:
                print("Skipping UMAP (no points collected; try --stage2-umap-max > 0).", flush=True)
            else:
                print(
                    f"Rendering UMAP from {len(Z_umap)} streamed test points...",
                    flush=True,
                )
                plot_embedding_umap(
                    Z_umap,
                    y_umap,
                    dataset=ds,
                    output_path=out / "umap_test.png",
                )
                print(f"Wrote UMAP plot to {out / 'umap_test.png'}", flush=True)

        print("Measuring encoder forward latency...", flush=True)
        lat = measure_forward_latency_ms(encoder, device)
        print(f"Mean encoder forward latency ({device.type}): {lat:.3f} ms / batch\n")


if __name__ == "__main__":
    main()
