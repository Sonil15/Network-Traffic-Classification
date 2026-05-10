# Network Traffic Classification — Context-Aware QUIC Flow Encoder

Train a **dual-path encoder** (Transformer over per-packet sequences + MLP on flow context) on **CESNET-QUIC22** using **supervised contrastive learning**, then classify flows with a **Random Forest** on **128-dimensional** embeddings. Designed for **Apple Silicon (MPS)** and low-RAM use with the **XS** dataset slice.

---

## What this project does (pipeline)

| Step | What runs | You get |
|------|------------|--------|
| **Data** | `cesnet-datazoo` downloads **CESNET-QUIC22-XS** under your data root | HDF5 + `servicemap.csv` |
| **Stage 1** | PyTorch Lightning trains the encoder (SupCon + category repulsion) | `outputs/encoder.pt` (and Lightning logs) |
| **Stage 2** | Frozen encoder → embeddings → `RandomForestClassifier` | Test accuracy, classification report, cosine KPIs, latency, UMAP figure |

Target KPIs (from the project brief): **intra-APP cosine similarity** high, **inter-category** low, **classification accuracy** high, **encoder forward** &lt; **100 ms** per batch (see `main.py` / `utils.py` for how this is measured).

---

## Repository layout

```text
├── data/                  # Recommended local root for DataZoo (create empty; downloads go to data/XS/…)
├── outputs/               # Default: encoder weights, UMAP, Lightning/CSV logs (created on run)
├── src/
│   ├── data_loader.py     # QUIC22 loaders, PPI/context tensors, MPS collate, servicemap helpers
│   ├── model.py           # DualPathEncoder (Transformer + context MLP → 128-D L2 embeddings)
│   ├── loss.py            # SupCon + cross-category repulsion
│   ├── trainer.py         # Lightning module for Stage 1
│   └── utils.py           # Jitter proxy, embedding KPIs, UMAP, latency timing
├── main.py                # CLI: Stage 1 / Stage 2 / both
├── requirements.txt
├── INSTRUCTIONS.md        # Original design notes / KPI targets
└── README.md              # This file
```

---

## Prerequisites — **your actions**

### Step A — Hardware / Python

- **Recommended:** Mac with **Apple Silicon** and **PyTorch MPS** (Metal). Training defaults to **`mps`**.
- **Python:** Use a dedicated environment (the original brief uses Conda env **`network_ai`** and interpreter  
  `/opt/anaconda3/envs/network_ai/bin/python`). Any Python **3.10+** with matching CUDA-free PyTorch for Mac is fine.

### Step B — Disk and network

- **First run downloads several GB** (CESNET-QUIC22-XS). Ensure **enough free disk space** and a **stable network**.
- Download happens automatically when you first run `main.py` (DataZoo).

---

## Setup — **your actions**

### Step 1 — Clone / enter the project

```bash
cd /path/to/Network-Traffic-Classification
```

### Step 2 — Create or activate your environment

Example with Conda:

```bash
conda activate network_ai
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

**You need:** `torch`, `pytorch-lightning`, `cesnet-datazoo`, `scikit-learn`, `umap-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `pyyaml`.

### Step 4 — (Optional) Create a data folder

```bash
mkdir -p data
```

The **`--data-root`** flag points to the **parent** directory where **`cesnet-datazoo`** stores **`XS`** (and files like `CESNET-QUIC22-XS.h5`). Default is **`data`** in the project → artifacts appear under `data/XS/`.

---

## Running the pipeline — **your actions by step**

### Step 5 — Full pipeline (Stage 1 + Stage 2)

From the **project root** (same folder as `main.py`):

```bash
python main.py --data-root data --output-dir outputs
```

**What you should do:**

1. Wait for the **dataset download** on first run (can take a long time).
2. Let Stage 1 finish (**20 epochs** by default).
3. Stage 2 runs automatically and prints **accuracy**, **reports**, **cosine KPIs**, **latency**, and writes **`outputs/umap_test.png`**.

**Artifacts:**

| Path | Meaning |
|------|---------|
| `outputs/encoder.pt` | Stage 1 encoder weights (`state_dict`) |
| `outputs/lightning/` | Lightning default checkpoints/logs |
| `outputs/csv_logs/` | CSV metrics from Lightning |
| `outputs/umap_test.png` | UMAP of test embeddings (category-colored) |

---

### Step 6 — Stage 1 only (encoder training)

Use this if you want to train without RF / UMAP yet:

```bash
python main.py --data-root data --output-dir outputs --stage 1 --epochs 20
```

**Your actions:** Confirm **`outputs/encoder.pt`** exists before running Stage 2 later.

---

### Step 7 — Stage 2 only (RF + KPIs + UMAP)

Requires **`encoder.pt`** from Stage 1 (default path **`outputs/encoder.pt`**):

```bash
python main.py --data-root data --output-dir outputs --stage 2
```

Or a custom checkpoint:

```bash
python main.py --data-root data --stage 2 --encoder-weights /path/to/encoder.pt
```

**Your actions:** If Stage 2 fails with “weights not found”, run Stage 1 first or pass **`--encoder-weights`** explicitly.

**Progress output:** The console prints **dataset / normalizer / dataloader** milestones first (these can take a long time on full XS). Then **`tqdm`** for **train embeddings** (capped by **`--stage2-max-train-embed`** / **`--rf-train-subset`**). By default, **test embeddings are not fully loaded**: one **streaming** pass scores the test set and samples rows for UMAP. **RandomForest** uses **`verbose`** (default **1**). An optional **second short pass** embeds up to **`--stage2-kpi-test-samples`** test rows for cosine KPIs.

---

### Step 8 — Memory-friendly options (fanless / low RAM Mac)

**Your actions:** If you run out of RAM or want shorter experiments:

```bash
python main.py \
  --data-root data \
  --batch-size 64 \
  --train-size 50000 \
  --normalizer-max-batches 50 \
  --limit-train-batches 200 \
  --output-dir outputs
```

| Flag | Why |
|------|-----|
| `--batch-size` | Smaller batches use less MPS RAM |
| `--train-size` | Integer caps training samples (see DataZoo docs); **`all`** uses full XS split |
| `--normalizer-max-batches` | Caps batches used to fit min–max stats for context features |
| `--limit-train-batches` | Caps Lightning steps per epoch (debug / smoke tests) |

---

### Step 9 — CPU-only machines

If you do **not** have MPS (e.g. Linux CI):

```bash
python main.py --cpu --data-root data --output-dir outputs
```

**Your actions:** Expect slower training; still install the same **`requirements.txt`**.

---

## Command-line reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--data-root` | `data` | Parent directory for DataZoo storage |
| `--epochs` | `20` | Stage 1 epochs |
| `--batch-size` | `128` | Train batch size |
| `--train-size` | `all` | Training subset size or `all` |
| `--lr` | `1e-3` | Adam learning rate |
| `--cpu` | off | Force CPU instead of MPS |
| `--stage` | `all` | `1` = encoder only, `2` = RF+metrics only, `all` = both |
| `--encoder-weights` | `""` | Stage 2 load path; default resolves to `<output-dir>/encoder.pt` |
| `--limit-train-batches` | off | Limit train batches per epoch |
| `--normalizer-max-batches` | off | Limit batches for context normalizer fitting |
| `--output-dir` | `outputs` | Where `encoder.pt`, logs, UMAP are written |
| `--rf-train-subset` | `500000` | Stage 2: cap RF training rows (stratified when possible). **`0`** = use all rows (high RAM) |
| `--rf-verbose` | `1` | Stage 2: `RandomForestClassifier` verbosity (tree build progress) |
| `--stage2-max-train-embed` | *(see help)* | Cap train rows embedded before RF; default matches `--rf-train-subset` when >0 |
| `--stage2-materialize-test` | off | Embed **full** test set in RAM (legacy; ~multi‑GB). Default streams test scoring |
| `--stage2-kpi-test-samples` | `50000` | Second pass: embed up to this many **test** rows for cosine KPIs; **`0`** skips |
| `--stage2-umap-max` | `8000` | Test flows collected during streaming for UMAP |

---

## How components map to the design (`INSTRUCTIONS.md`)

| Component | Role |
|-----------|------|
| **`data_loader.py`** | **`CESNET_QUIC22(size='XS')`**, PPI **`(B, 3, 30)`** with **log IPT**, **`PHIST_SRC_IPT` + `PPI_ROUNDTRIPS`** context with **train-fitted min–max**, **`servicemap.csv`** for APP/category mapping |
| **`model.py`** | Transformer path (**64-d**, **4 heads**, **2 layers**) + **GAP**; context MLP **9 → 32 → 32**; fusion → **128-D L2** embedding |
| **`loss.py`** | **SupCon** on APP labels + **repulsion** across different **service categories** (τ = **0.07**) |
| **`trainer.py`** | Lightning **`FlowEncoderModule`** |
| **`utils.py`** | **Jitter** proxy on PPI, **cosine KPIs**, **UMAP** (`umap-learn`), **streaming Stage 2 test** (`stage2_stream_test_evaluation`), **forward latency** timing |
| **`main.py`** | Wires dataset → Stage 1 → save **`encoder.pt`** → Stage 2 **RandomForest**, metrics, **UMAP** |

---

## Advanced: using the API from Python

You can build loaders and train outside the CLI by importing **`prepare_training_loaders`**, **`FlowEncoderModule`**, and **`build_label_to_category_indices`** from **`src/`**. Run scripts with the **project root** on **`PYTHONPATH`** (same as running **`python main.py`** from the repo root).

---

## Troubleshooting

| Issue | What to do |
|-------|------------|
| **MPS not available** | Use **`--cpu`** or run on Apple Silicon with a recent PyTorch Mac build |
| **Download fails / corrupt DB** | Delete the dataset folder under **`data/XS/`** (or your `--data-root`) and rerun |
| **`encoder.pt` missing for Stage 2** | Run **`--stage 1`** first or set **`--encoder-weights`** |
| **Out of memory** | Use defaults (**streaming test**, capped train embed). Avoid **`--stage2-materialize-test`** and **`--rf-train-subset 0`**. Lower **`--rf-train-subset`**, **`--stage2-max-train-embed`**, **`--stage2-kpi-test-samples`** (or **`0`**), **`--batch-size`**, **`--train-size`**, **`--normalizer-max-batches`** |
| **UMAP import error** | `pip install umap-learn` |

---

## Citation / dataset

Use the citations bundled with **cesnet-datazoo** and the official **CESNET-QUIC22** references when publishing or presenting. The **`servicemap.csv`** shipped with the dataset maps APP tags to provider and category names for reports and plots.

---

## License

Add your license here if applicable. Third-party data and libraries (CESNET, PyTorch, etc.) remain under their respective licenses.
