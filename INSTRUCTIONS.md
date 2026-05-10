## 0. Environment & Hardware (CRITICAL)

* **Python Path:** `/opt/anaconda3/envs/network_ai/bin/python` (Conda: `network_ai`)
* **Hardware:** Apple M1 Air (8-core GPU).
* **Backend:** Use `torch.device("mps")` for all tensor operations.
* **Memory Management:** User is on a fanless M1 Air. Optimize for memory efficiency; use `size='XS'` in `cesnet-datazoo` to keep RAM usage low.

---

## 1. Project Overview & Tech Stack

**Goal:** Build a Context-Aware Flow Encoder for 5G/QUIC traffic classification using Contrastive Learning.

* **Dataset:** `CESNET-QUIC22` via `cesnet-datazoo`.
* **Frameworks:** PyTorch (with MPS), PyTorch Lightning, Scikit-Learn, Pandas, Matplotlib/Seaborn.

---

## 2. Project Directory Structure

```text
network_ai/
├── data/               # Local storage (automatically handled by DataZoo)
├── src/
│   ├── data_loader.py  # DataZoo wrapper, PPI splitting, and Normalization
│   ├── model.py        # Dual-Path Encoder (Transformer + MLP)
│   ├── loss.py         # Supervised Contrastive Loss (SupCon)
│   ├── trainer.py      # PyTorch Lightning Module & Training Loop
│   └── utils.py        # Jitter calculation & t-SNE Visualization
├── main.py             # Orchestration script
└── requirements.txt    # (Already installed in network_ai env)

```

---

## 3. Detailed Component Instructions for Cursor

### Step 1: Data Loading (`data_loader.py`)

* Initialize `CESNET_QUIC22(size='XS')`.
* **PPI Parsing:** The `PPI` column contains `[[inter-packet times], [directions], [packet sizes]]`. Split these into a 3-channel sequence tensor of shape `(Batch, 3, 30)`.
* **Context Features:** Extract `PHIST_SRC_IPT` (source histograms) and `PPI_ROUNDTRIPS`.
* **Normalization:** Log-scale the Inter-Packet Times; Min-Max scale the histograms.
* **Mapping:** Use `servicemap.csv` to map `APP` IDs to human-readable names for final reports.

### Step 2: The Encoder Architecture (`model.py`)

* **Path A (Temporal):** Transformer Encoder. Input: `(3, 30)`. `d_model=64`, `nhead=4`, `num_layers=2`. Use a `Flatten` or `GlobalAveragePooling` layer after the transformer.
* **Path B (Context):** MLP. Input: `PPI_ROUNDTRIPS` + `PHIST_SRC_IPT`. Two hidden layers of 32 nodes.
* **Fusion:** Concatenate Path A & B outputs.
* **Projection Head:** A final MLP that maps the fused features to a **128-dimensional embedding vector**. Normalize the output vector ($L2$ norm).

### Step 3: Contrastive Loss (`loss.py`)

* Implement **Supervised Contrastive (SupCon) Loss**.
* Function should maximize similarity for flows with the same `APP` label and minimize it for different `CATEGORY` labels.
* Set default temperature $\tau = 0.07$.

### Step 4: Training & Evaluation (`trainer.py` & `main.py`)

* **Stage 1:** Train the Encoder for 20 epochs using SupCon loss.
* **Stage 2:** Freeze the Encoder. Train a `RandomForestClassifier` on the generated 128-d embeddings to predict the `APP` labels.
* **KPI Tracking:** 1.  Cosine Similarity: Target $>0.7$ (Intra-class) and $<0.3$ (Inter-class).
2.  Accuracy: Target $>90\%$.
3.  Latency: Measure `time.time()` for one forward pass (Target $<100ms$).

### Step 5: Visualization (`utils.py`)

* Implement a function to generate a **UMAP plot** of the 128-d embeddings, colored by `CATEGORY` (e.g., Video, Web, Gaming). This is critical for the hackathon presentation.

---
