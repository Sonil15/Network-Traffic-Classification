"""Jitter proxy, embedding KPIs, UMAP plot, and embedding extraction."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from tqdm import tqdm

if TYPE_CHECKING:
    from cesnet_datazoo.datasets.datasets import CESNET_QUIC22


def jitter_from_ppi(ppi: torch.Tensor) -> torch.Tensor:
    """
    Simple jitter proxy: population standard deviation of the IPT channel (index 0)
    across the 30 packet positions (already log-scaled in the dataloader).
    Returns shape ``(B,)``.
    """
    ipt = ppi[:, 0, :]
    return ipt.std(dim=1)


@torch.no_grad()
def collect_embeddings(
    model: nn.Module,
    dataloader,
    device: torch.device,
    *,
    desc: str = "Embeddings",
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run the encoder and collect ``(embeddings, app_labels)`` on CPU numpy.

    If ``max_samples`` is set, stop once at least that many rows are collected
    (truncates the last batch). Reduces RAM versus embedding the full split.
    """
    model.eval()
    zs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    try:
        total = len(dataloader)
    except TypeError:
        total = None
    iterator = tqdm(dataloader, desc=desc, total=total, unit="batch")
    for batch in iterator:
        ppi = batch["ppi"].to(device)
        ctx = batch["context"].to(device)
        z = model(ppi, ctx)
        zs.append(z.cpu().numpy())
        ys.append(batch["app"].cpu().numpy())
        if max_samples is not None:
            if sum(x.shape[0] for x in zs) >= max_samples:
                break
    z_cat = np.concatenate(zs, axis=0)
    y_cat = np.concatenate(ys, axis=0)
    if max_samples is not None and len(z_cat) > max_samples:
        z_cat = z_cat[:max_samples]
        y_cat = y_cat[:max_samples]
    return z_cat, y_cat


def _consolidate_arr_list(parts: list[np.ndarray], *, every: int = 32) -> list[np.ndarray]:
    """Merge many small arrays to cut Python overhead and RAM fragmentation (long test streams)."""
    if len(parts) >= every:
        return [np.concatenate(parts, axis=0)]
    return parts


@torch.no_grad()
def stage2_stream_test_evaluation(
    model: nn.Module,
    dataloader,
    rf: Any,
    device: torch.device,
    unknown_label: int,
    *,
    umap_max: int = 8000,
    desc: str = "Stage2 test stream",
    consolidate_every: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single pass over the test loader: ``rf.predict`` on known-label rows only;
    also collect the first ``umap_max`` embedding rows (all labels) for UMAP.

    Returns ``y_true_known``, ``y_pred_known``, ``Z_umap``, ``y_umap``.
    """
    model.eval()
    yt_parts: list[np.ndarray] = []
    yp_parts: list[np.ndarray] = []
    umap_z: list[np.ndarray] = []
    umap_y: list[np.ndarray] = []
    umap_n = 0
    embed_dim = 128

    try:
        total = len(dataloader)
    except TypeError:
        total = None
    iterator = tqdm(dataloader, desc=desc, total=total, unit="batch")
    for batch in iterator:
        app = batch["app"].cpu().numpy()
        ppi = batch["ppi"].to(device)
        ctx = batch["context"].to(device)
        z = model(ppi, ctx).cpu().numpy()
        embed_dim = z.shape[1]

        mk = app != unknown_label
        if mk.any():
            zk = z[mk]
            yp_parts.append(rf.predict(zk))
            yt_parts.append(app[mk])
            yt_parts = _consolidate_arr_list(yt_parts, every=consolidate_every)
            yp_parts = _consolidate_arr_list(yp_parts, every=consolidate_every)

        if umap_max > 0 and umap_n < umap_max:
            need = umap_max - umap_n
            take = min(len(app), need)
            umap_z.append(z[:take])
            umap_y.append(app[:take])
            umap_n += take
            umap_z = _consolidate_arr_list(umap_z, every=consolidate_every)
            umap_y = _consolidate_arr_list(umap_y, every=consolidate_every)

    zu = np.concatenate(umap_z, axis=0) if umap_z else np.zeros((0, embed_dim), dtype=np.float32)
    yu = np.concatenate(umap_y, axis=0) if umap_y else np.array([], dtype=np.int64)

    if not yt_parts:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            zu,
            yu,
        )
    return (
        np.concatenate(yt_parts, axis=0),
        np.concatenate(yp_parts, axis=0),
        zu,
        yu,
    )


def measure_forward_latency_ms(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    warmup: int = 5,
    repeats: int = 20,
) -> float:
    """Mean wall-clock time for one ``forward`` on random tensors (encoder only)."""
    model.eval()
    ppi = torch.randn(batch_size, 3, 30, device=device)
    ctx = torch.randn(batch_size, 9, device=device)
    for _ in range(warmup):
        model(ppi, ctx)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(ppi, ctx)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000.0)


def cosine_similarity_kpis(
    embeddings: np.ndarray,
    app_labels: np.ndarray,
    category_ids: np.ndarray,
    *,
    max_pairs_per_group: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """
    Approximate intra-APP and inter-category cosine similarity (embeddings L2-normalized).
    """
    rng = np.random.default_rng(seed)
    z = embeddings.astype(np.float64)
    norms = np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-12)
    z = z / norms

    intra_vals: list[float] = []
    apps = np.unique(app_labels)
    for a in apps:
        idx = np.where(app_labels == a)[0]
        if len(idx) < 2:
            continue
        if len(idx) > 64:
            idx = rng.choice(idx, size=64, replace=False)
        sub = z[idx]
        sim = sub @ sub.T
        tri = np.triu_indices(len(idx), k=1)
        intra_vals.extend(sim[tri].tolist())

    inter_vals: list[float] = []
    cats = np.unique(category_ids)
    if len(cats) > 1:
        for c1 in cats:
            for c2 in cats:
                if c2 <= c1:
                    continue
                i1 = np.where(category_ids == c1)[0]
                i2 = np.where(category_ids == c2)[0]
                if len(i1) == 0 or len(i2) == 0:
                    continue
                if len(i1) > 32:
                    i1 = rng.choice(i1, size=32, replace=False)
                if len(i2) > 32:
                    i2 = rng.choice(i2, size=32, replace=False)
                cross = z[i1] @ z[i2].T
                flat = cross.ravel()
                if len(flat) > max_pairs_per_group:
                    flat = rng.choice(flat, size=max_pairs_per_group, replace=False)
                inter_vals.extend(flat.tolist())

    return {
        "cosine_intra_app_mean": float(np.mean(intra_vals)) if intra_vals else float("nan"),
        "cosine_inter_category_mean": float(np.mean(inter_vals)) if inter_vals else float("nan"),
    }


def plot_embedding_umap(
    embeddings: np.ndarray,
    app_labels: np.ndarray,
    *,
    dataset: "CESNET_QUIC22",
    output_path: str | Path = "embeddings_umap.png",
    seed: int = 42,
) -> None:
    """2D UMAP scatter colored by service category from the servicemap."""
    try:
        import umap
    except ImportError as e:
        raise ImportError("Install umap-learn to plot UMAP: pip install umap-learn") from e

    from src.data_loader import build_label_to_category_indices

    cat_ids, class_names = build_label_to_category_indices(dataset)
    ca = cat_ids.numpy()
    hue = np.array([class_names[int(ca[i])] for i in app_labels], dtype=object)

    reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
    xy = reducer.fit_transform(embeddings.astype(np.float32))

    plt.figure(figsize=(10, 8))
    uniq = np.unique(hue)
    palette = sns.color_palette("husl", n_colors=max(len(uniq), 3))
    color_map = {u: palette[i % len(palette)] for i, u in enumerate(uniq)}
    colors = [color_map[h] for h in hue]
    plt.scatter(xy[:, 0], xy[:, 1], c=colors, s=8, alpha=0.7)
    plt.title("Flow embeddings (UMAP)")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color_map[u], markersize=8, label=str(u))
        for u in uniq
    ]
    plt.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def tsne_embedding_plot(
    embeddings: np.ndarray,
    hue: np.ndarray,
    output_path: str | Path = "embeddings_tsne.png",
    seed: int = 42,
) -> None:
    """Optional t-SNE visualization (structure note in ``INSTRUCTIONS.md``)."""
    from sklearn.manifold import TSNE

    xy = TSNE(n_components=2, random_state=seed, perplexity=30).fit_transform(
        embeddings.astype(np.float64)
    )
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=hue.astype(str), s=12, alpha=0.7, linewidth=0)
    plt.title("Flow embeddings (t-SNE)")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
