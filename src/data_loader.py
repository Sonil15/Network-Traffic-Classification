"""
CESNET-QUIC22 DataZoo wrapper: PPI triplet tensor (B, 3, 30), context features,
and PyTorch DataLoader outputs on Apple MPS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from cesnet_datazoo.config import DataLoaderOrder, DatasetConfig
from cesnet_datazoo.constants import PHIST_BIN_COUNT, UNKNOWN_STR_LABEL
from cesnet_datazoo.datasets.datasets import CESNET_QUIC22
from cesnet_datazoo.datasets.loaders import collate_fn_simple
from cesnet_datazoo.pytables_data.pytables_dataset import worker_init_fn


def get_device(*, allow_cpu: bool = False) -> torch.device:
    """Pick CUDA (Linux/cloud), MPS (Apple Silicon), or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError(
        "No CUDA/MPS GPU found. Pass allow_cpu=True for CPU execution (e.g. CI or debugging)."
    )


class FlowBatch(TypedDict):
    """One batch from `build_collate_fn`."""

    ppi: torch.Tensor
    """Log-scaled IPT + raw DIR + SIZE, shape ``(B, 3, 30)``."""
    context: torch.Tensor
    """Min-max scaled ``PHIST_SRC_IPT`` (8) and ``PPI_ROUNDTRIPS`` (1), shape ``(B, 9)``."""
    app: torch.Tensor
    """Encoded APP label indices, shape ``(B,)``."""


@dataclass(frozen=True)
class FlowstatsIndex:
    """Column indices into the flattened flowstats vector from DataZoo."""

    ppi_roundtrips: int
    phist_src_ipt: slice

    @classmethod
    def from_dataset(cls, dataset: CESNET_QUIC22) -> FlowstatsIndex:
        cfg = dataset.dataset_config
        if cfg is None:
            raise ValueError("Call set_dataset_config_and_initialize() before resolving indices.")
        names = cfg.get_flowstats_feature_names_expanded()
        rt = names.index("PPI_ROUNDTRIPS")
        start = names.index("IPT_BIN1")
        return cls(ppi_roundtrips=rt, phist_src_ipt=slice(start, start + PHIST_BIN_COUNT))


class ContextNormalizer:
    """
    Min-max scales ``PHIST_SRC_IPT`` bins and ``PPI_ROUNDTRIPS`` using running min/max
    over the training split (fit on CPU).
    """

    def __init__(self) -> None:
        self._min: torch.Tensor | None = None
        self._max: torch.Tensor | None = None
        self._fitted = False

    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit_from_dataloader(
        self,
        dataloader: DataLoader,
        idx: FlowstatsIndex,
        max_batches: int | None = None,
    ) -> None:
        """Accumulate global min/max for the 9 context dimensions on CPU."""
        mins = torch.full((PHIST_BIN_COUNT + 1,), float("inf"))
        maxs = torch.full((PHIST_BIN_COUNT + 1,), float("-inf"))
        for b_i, batch in enumerate(dataloader):
            # ``collate_stack_tuple`` yields a single stacked tuple per step.
            if (
                isinstance(batch, tuple)
                and len(batch) == 4
                and isinstance(batch[0], pd.DataFrame)
            ):
                _, _, fs, _ = batch
            else:
                stacked = _stack_samples(batch)
                if stacked is None:
                    continue
                _, _, fs, _ = stacked
            if isinstance(fs, torch.Tensor):
                fs_t = fs.detach().cpu().float()
            else:
                fs_t = torch.from_numpy(fs).float()
            hist = fs_t[:, idx.phist_src_ipt]
            rt = fs_t[:, idx.ppi_roundtrips]
            block = torch.cat([hist, rt.unsqueeze(1)], dim=1)
            mins = torch.minimum(mins, block.min(dim=0).values)
            maxs = torch.maximum(maxs, block.max(dim=0).values)
            if max_batches is not None and (b_i + 1) >= max_batches:
                break
        span = maxs - mins
        span = torch.where(span > 1e-8, span, torch.ones_like(span))
        self._min = mins
        self._max = maxs
        self._fitted = True

    def transform_block(self, hist: torch.Tensor, rt: torch.Tensor) -> torch.Tensor:
        """hist: (B, 8), rt: (B,) -> (B, 9) on same device as inputs."""
        block = torch.cat([hist, rt.unsqueeze(1)], dim=1)
        if not self._fitted or self._min is None or self._max is None:
            return block
        mn = self._min.to(block.device, dtype=block.dtype)
        mx = self._max.to(block.device, dtype=block.dtype)
        span = mx - mn
        span = torch.where(span > 1e-8, span, torch.ones_like(span))
        return (block - mn) / span


def load_servicemap(dataset: CESNET_QUIC22) -> pd.DataFrame:
    """Load ``servicemap.csv`` (indexed by ``Tag`` / APP id) for reporting."""
    return pd.read_csv(dataset.servicemap_path, index_col="Tag")


def build_label_to_category_indices(
    dataset: CESNET_QUIC22,
) -> tuple[torch.Tensor, list[str]]:
    """
    Map each encoded APP label index (including the unknown bucket) to an integer
    service-category id using ``class_info.categories_mapping`` and the servicemap.
    """
    from sklearn.preprocessing import LabelEncoder

    ci = dataset.class_info
    if ci is None:
        raise ValueError("Call set_dataset_config_and_initialize() first.")
    raw: list[str] = []
    for app in ci.target_names:
        if app == UNKNOWN_STR_LABEL:
            raw.append("__unknown_category__")
            continue
        cat = ci.categories_mapping.get(app)
        if cat is None or (isinstance(cat, float) and np.isnan(cat)):
            raw.append("missing_category")
        else:
            raw.append(str(cat))
    le = LabelEncoder()
    ids = le.fit_transform(raw)
    return torch.tensor(ids, dtype=torch.long), list(le.classes_)


def default_quic_config(
    dataset: CESNET_QUIC22,
    *,
    batch_size: int = 128,
    test_batch_size: int = 512,
    train_workers: int = 0,
    val_workers: int = 0,
    test_workers: int = 0,
    use_packet_histograms: bool = True,
    return_tensors: bool = True,
    **kwargs: Any,
) -> DatasetConfig:
    """Baseline ``DatasetConfig`` for QUIC22 with PPI + histogram flowstats as tensors."""
    return DatasetConfig(
        dataset=dataset,
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        train_workers=train_workers,
        val_workers=val_workers,
        test_workers=test_workers,
        use_packet_histograms=use_packet_histograms,
        return_tensors=return_tensors,
        **kwargs,
    )


def _stack_samples(batch: Any) -> tuple[pd.DataFrame, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """
    CESNET DataZoo passes a list of per-sample tuples from the fetcher.
    Stack them into batch tensors on CPU.
    """
    if not batch:
        return None
    if not isinstance(batch, list):
        batch = [batch]
    dfs, ppis, fss, labs = zip(*batch)
    df_out = pd.concat(dfs, ignore_index=True) if not dfs[0].empty else pd.DataFrame()
    if isinstance(ppis[0], torch.Tensor):
        ppi = torch.cat(ppis, dim=0)
    else:
        ppi = torch.from_numpy(np.stack(ppis))
    if isinstance(fss[0], torch.Tensor):
        fs = torch.cat(fss, dim=0)
    else:
        fs = torch.from_numpy(np.stack(fss))
    if isinstance(labs[0], torch.Tensor):
        lab = torch.cat(labs, dim=0)
    else:
        lab = torch.from_numpy(np.stack(labs)).long()
    return df_out, ppi.float(), fs.float(), lab


def collate_stack_tuple(batch: Any) -> tuple[pd.DataFrame, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate used for fitting normalizers (CPU tensors, no MPS)."""
    stacked = _stack_samples(batch)
    if stacked is None:
        raise RuntimeError("Empty batch")
    return stacked


def build_collate_fn(
    idx: FlowstatsIndex,
    device: torch.device,
    normalizer: ContextNormalizer | None = None,
) -> Any:
    """Collate: stack raw samples, log-scale IPT, min-max context, move to ``device``."""

    def collate(batch: Any) -> FlowBatch:
        stacked = _stack_samples(batch)
        if stacked is None:
            raise RuntimeError("Empty batch")
        _, ppi, fs, app = stacked
        # PPI triplet (B, 3, 30): log inter-packet times on channel 0
        ppi = ppi.to(device)
        ppi[:, 0] = torch.log1p(torch.clamp(ppi[:, 0], min=0.0))

        hist = fs[:, idx.phist_src_ipt].to(device)
        rt = fs[:, idx.ppi_roundtrips].to(device)
        if normalizer is not None:
            context = normalizer.transform_block(hist, rt).to(device)
        else:
            context = torch.cat([hist, rt.unsqueeze(1)], dim=1).to(device)

        return FlowBatch(ppi=ppi, context=context, app=app.to(device))

    return collate


def create_dataloader(
    dataset: CESNET_QUIC22,
    split: Literal["train", "val", "test"],
    *,
    collate_fn: Any | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> DataLoader:
    """
    Build a ``DataLoader`` mirroring CESNET splitting/samplers but using a custom ``collate_fn``.
    Default ``collate_fn_simple`` from the library does not stack batches; prefer
    ``build_collate_fn`` + this factory for tensor batches.
    """
    cfg = dataset.dataset_config
    if cfg is None:
        raise ValueError("Initialize the dataset with set_dataset_config_and_initialize() first.")

    collate = collate_fn if collate_fn is not None else collate_fn_simple

    if split == "train":
        if cfg.need_train_set is False or dataset.train_dataset is None:
            raise ValueError("Train set is disabled or unavailable.")
        ds = dataset.train_dataset
        bs = batch_size if batch_size is not None else cfg.batch_size
        nw = cfg.train_workers if num_workers is None else num_workers
        if cfg.train_dataloader_order == DataLoaderOrder.RANDOM:
            gen = (
                torch.Generator().manual_seed(int(cfg.train_dataloader_seed))
                if cfg.train_dataloader_seed is not None
                else None
            )
            samp = RandomSampler(ds, generator=gen)
            drop_last = True
        else:
            samp = SequentialSampler(ds)
            drop_last = False
        batch_sampler = BatchSampler(samp, batch_size=bs, drop_last=drop_last)
        loader = DataLoader(
            ds,
            num_workers=nw,
            worker_init_fn=worker_init_fn if nw > 0 else None,
            collate_fn=collate,
            persistent_workers=nw > 0,
            batch_size=None,
            sampler=batch_sampler,
        )
        if nw == 0:
            ds.pytables_worker_init()
        return loader

    if split == "val":
        if cfg.need_val_set is False or dataset.val_dataset is None:
            raise ValueError("Validation set is disabled or unavailable.")
        ds = dataset.val_dataset
        bs = batch_size if batch_size is not None else cfg.test_batch_size
        nw = cfg.val_workers if num_workers is None else num_workers
    else:
        if cfg.need_test_set is False or dataset.test_dataset is None:
            raise ValueError("Test set is disabled or unavailable.")
        ds = dataset.test_dataset
        bs = batch_size if batch_size is not None else cfg.test_batch_size
        nw = cfg.test_workers if num_workers is None else num_workers

    batch_sampler = BatchSampler(SequentialSampler(ds), batch_size=bs, drop_last=False)
    loader = DataLoader(
        ds,
        num_workers=nw,
        worker_init_fn=worker_init_fn if nw > 0 else None,
        collate_fn=collate,
        persistent_workers=nw > 0,
        batch_size=None,
        sampler=batch_sampler,
    )
    if nw == 0:
        ds.pytables_worker_init()
    return loader


def prepare_training_loaders(
    dataset: CESNET_QUIC22,
    *,
    data_root: str | Path | None = None,
    normalizer: ContextNormalizer | None = None,
    fit_normalizer: bool = True,
    normalizer_max_batches: int | None = None,
    device: torch.device | None = None,
    allow_cpu: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, ContextNormalizer, FlowstatsIndex]:
    """
    High-level helper: resolve indices, optionally fit ``ContextNormalizer`` on the train loader,
    then return train/val/test loaders with MPS tensor batches.

    Pass ``dataset`` after ``set_dataset_config_and_initialize``. ``data_root`` is unused;
    it is kept for API symmetry with scripts that pass paths explicitly.
    """
    _ = data_root
    device = device or get_device(allow_cpu=allow_cpu)
    idx = FlowstatsIndex.from_dataset(dataset)
    norm = normalizer if normalizer is not None else ContextNormalizer()

    train_for_fit = create_dataloader(dataset, "train", collate_fn=collate_stack_tuple)
    if fit_normalizer and not norm.fitted:
        norm.fit_from_dataloader(train_for_fit, idx, max_batches=normalizer_max_batches)

    collate_mps = build_collate_fn(idx, device, normalizer=norm if norm.fitted else None)
    train_loader = create_dataloader(dataset, "train", collate_fn=collate_mps)
    val_loader = create_dataloader(dataset, "val", collate_fn=collate_mps)
    test_loader = create_dataloader(dataset, "test", collate_fn=collate_mps)
    return train_loader, val_loader, test_loader, norm, idx
