# Knowledge-Augmented Recommender System (KAR + Local Gemma 4 E2B + GNResHEA)

<div align="center">

🌐 **[English](README.md)** • **[فارسی](README_FA.md)**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Reference-ACM%20RecSys%20'24-B31B1B?style=flat-square&logo=acm)](https://doi.org/10.1145/3640457.3688104)
[![Dataset](https://img.shields.io/badge/Dataset-MovieLens--1M-blue?style=flat-square)](https://grouplens.org/datasets/movielens/1m/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

PyTorch implementation of a local, zero-API-cost **Knowledge-Augmented Recommender System** inspired by **KAR** (*ACM RecSys '24*, [arXiv:2306.10933](https://arxiv.org/abs/2306.10933)). It replaces paid cloud APIs with local **Gemma 4 E2B** (`$0` cost) using anti-hallucination item prompts and contrastive user-preference prompts (`4–5★` vs. `1–3★`), extracts offline semantic features via **`Laya`'s frozen `ModernBERT-large` backbone (1024D)**, and introduces **`GNResHEA`** (Scale-Preserving Gated Bottleneck Residual Hybrid-Expert Adaptor) to prevent cold-user overfitting on high-dimensional embeddings.

The codebase includes two complementary evaluation tracks and an interactive **Streamlit** studio:
- **Track B (Cold-User CTR Protocol):** Reproduces the official KAR User-ID 90/10 cold-user benchmark across `DeepFM`, `DCNv2`, `AutoInt`, and `DIN` (`max_hist_len=10`, `Laya 1024D`) against the official `gpt-3.5-turbo` baseline.
- **Track A (`KAR-NCF`, Warm Chronological Split):** Integrates LLM knowledge into a dual-branch NeuMF (`GMF` + `MLP`) collaborative filtering model over a per-user chronological Train/Val/Test split (`all-MiniLM-L6-v2` 384D, `HybridExpertAdaptor` with linear residual), backed by adversarial ablations and full-catalog Top-$K$ inference.

---

## Architecture

```mermaid
graph LR
    A[MovieLens-1M<br/>Pre-Cutoff History & Genres] --> B[Local Gemma 4 E2B<br/>Item Fact & User Reasoning]
    B --> C[Offline Frozen Feature Extractor<br/>Track B: Laya Backbone 1024D<br/>Track A: MiniLM 384D]
    C --> D[Supervised MoE Adaptor<br/>GNResHEA · Hybrid MoE]
    D --> E[CTR / CF Backbones<br/>DeepFM · DCNv2 · AutoInt · DIN · NCF]
```

> **Note on using `Laya` as an encoder:** Although `Laya` is originally trained as a decision model, its decision head is discarded here. We use only its frozen `ModernBERT-large` backbone (`1024D`, mean-pooled and L2-normalized) as an **offline semantic feature extractor**—*not* for zero-shot cosine-similarity retrieval. The downstream `GNResHEA` adaptor learns a supervised projection from this high-dimensional space into the CTR backbone space (`--encoder minilm` is also supported as a lightweight auto-downloaded fallback).

---

## Main Results (MovieLens-1M, Track B Cold-User Protocol)

Evaluated on the leak-free User-ID 90/10 split (`4,893` train / `543` val / `604` unseen test users, `max_hist_len=10`, `Laya 1024D` encoder, `seed=1234`):

| Backbone | Base (AUC / LogLoss) | Official `gpt-3.5-turbo` + Std HEA | Local `Gemma 4 E2B` + `GNResHEA` (Proposed) |
| :--- | :---: | :---: | :---: |
| **DeepFM** | `0.7814` / `0.5527` | `0.7859` / `0.5488` | **`0.7871` / `0.5475`** (`+0.72%`) |
| **DCNv2** | `0.7814` / `0.5534` | `0.7866` / `0.5489` | **`0.7873` / `0.5474`** (`+0.75%`) |
| **AutoInt** | `0.7817` / `0.5528` | `0.7861` / `0.5487` | **`0.7868` / `0.5476`** (`+0.65%`) |
| **DIN** | `0.7845` / `0.5497` | `0.7907` / `0.5445` | **`0.7907` / `0.5437`** (`+0.79%`) |

> Full Track B results—including `Standard HEA` vs. `Naive Residual HEA`, `RQ5` knowledge synergy (`Fact` / `Reas` / `Both`), `RQ6` inference latency (`w/ apt` vs. `w/o apt`), and paired $t$-tests—are tracked in `data/processed/kar_protocol_benchmark.csv` and `kar_protocol_ablation.csv`.

### Track A — `KAR-NCF` (Chronological Warm-User Split)

On the per-user chronological Train/Val/Test split (~81% / 9% / 10%, `seed=42`) with `all-MiniLM-L6-v2` (384D) and `HybridExpertAdaptor` (`3` shared + `3` dedicated experts per tower + residual skip), **KAR-NCF** fuses adapted user/item knowledge into both the `GMF` element-wise product and `MLP` branch, with automatic Train-only structured-profile fallback for entities outside the 100-item / 100-user Gemma sample:

| Model | Test AUC ↑ | Test LogLoss ↓ | Note |
| :--- | :---: | :---: | :--- |
| **Base NCF** | `0.8100` | `0.5350` | ID-only NeuMF baseline |
| **KAR-NCF** | **`0.8141`** | **`0.5285`** | `+0.50%` AUC ($t = 8.84$, $p = 9.96\times 10^{-19}$) |

Adversarial knowledge corruptions (`Zeroed`: `0.7893`, `Gaussian Noise`: `0.7800`, `Shuffled`: `0.7654`) all drop below Base NCF (`data/processed/ablation_stats_results.csv`), verifying genuine semantic utilization; full-catalog GPU scoring (`3,883` items) runs in `4.00 ms` mean.

---

## Project Structure

```text
Phase2_Knowledge_Augmented_RecSys/
├── app/main.py                  # Interactive Streamlit dashboard (Track A & Track B)
├── configs/kar_ml1m_config.yaml # Model, LLM, and split configuration
├── data/processed/              # Tracked benchmark CSVs (raw ML-1M & caches generated locally, gitignored)
├── src/
│   ├── data/                    # Track A chronological & Track B User-ID 90/10 preprocessors
│   ├── knowledge/               # Local Gemma 4 E2B extractors & Laya/MiniLM encoders
│   ├── models/                  # KAR-NCF, HybridExpertAdaptor, FlexibleHEA (GNResHEA), CTR backbones
│   └── evaluation/              # Benchmark runners, RQ5/RQ6 audits, paired t-tests, metrics
├── tests/test_kar_models.py     # PyTorch unit & integration tests (13 tests)
└── requirements.txt
```

---

## Setup

**Requirements:** Python `3.11+` and a CUDA GPU (`8 GB+ VRAM` tested; CPU works for tests and small runs). Run all commands from the repository root (`Phase2_Knowledge_Augmented_RecSys/`).

### 1. Environment & Dependencies

```bash
git clone https://github.com/AmirGhz-2030/Phase2_Knowledge_Augmented_RecSys.git
cd Phase2_Knowledge_Augmented_RecSys

python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate

# PyTorch with CUDA 12.1 (or use `pip install torch` for CPU-only)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Dataset (`MovieLens-1M`)

Download [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) (`ml-1m.zip`) and place the three `.dat` files **directly** inside `data/raw/ml-1m/` (avoid an extra nested `ml-1m/` folder):

```text
data/raw/ml-1m/
├── movies.dat
├── ratings.dat
└── users.dat
```

### 3. Pretrained Encoders & Local LLM

- **Track B Feature Extractor (`Laya`, ~843 MB):** Download [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) into `models/laya/` so `--encoder laya` loads locally:
  ```bash
  python -c "from huggingface_hub import snapshot_download; snapshot_download('convaiinnovations/laya', local_dir='models/laya')"
  ```
  *(Expected files: `models/laya/model.safetensors`, `models/laya/encoder/config.json`, `models/laya/tokenizer/`.)*  
  **Alternative:** Skip downloading `Laya` and pass `--encoder minilm` in Track B Step 3; `sentence-transformers/all-MiniLM-L6-v2` (also used in Track A) downloads automatically on first run.
- **Local LLM (`Gemma 4 E2B` via LM Studio — required only for LLM extraction):**
  1. In [LM Studio](https://lmstudio.ai/), download `lmstudio-community/gemma-4-E2B-it-GGUF` (`gemma-4-E2B-it-Q8_0.gguf`, ~5 GB).
  2. Load it and start the local server on `http://localhost:1234/v1` with model identifier `google/gemma-4-e2b`.
  3. Set **GPU Offload** = `100%`, **Context Length** = `8192` (min `4096`), **Max Concurrent Predictions** `>= 8` (or lower `--workers`), and enable **Separate `reasoning_content` in API** (also mirrored in `configs/kar_ml1m_config.yaml`).
- **Official KAR Baseline Files (Optional):** Track B runs **100% standalone** from `data/raw/ml-1m/`. To also reproduce the `Official gpt-3.5-turbo` competitor rows, place `item.klg`, `user.klg`, and `begin_index.json` (MovieLens-1M) from the [Official KAR Repo](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation) under `data/kar_protocol/official_knowledge/`.

---

## Usage

### Track B — Official KAR Cold-User Protocol (`DeepFM`, `DCNv2`, `AutoInt`, `DIN`)

```bash
# 1. Leak-free User-ID 90/10 preprocessing (max_hist_len=10) -> data/kar_protocol/proc_data/
python -m src.data.kar_protocol_preprocessor

# 2. Extract full ML-1M knowledge via LM Studio (3,706 items + 6,040 users)
#    Resumable (checkpoints every 100 entries); use --limit 20 for a quick smoke test
python -m src.knowledge.extract_full_ml1m_gemma --part all --workers 8 --max-tokens 180

# 3. Encode knowledge matrices -> data/kar_protocol/embeddings/
#    Use `--encoder laya` (1024D, requires models/laya/) or `--encoder minilm` (384D, auto-downloaded)
python -m src.knowledge.encode_kar_protocol --source gemma --encoder laya --batch-size 16
# Optional (only if official_knowledge/{item,user}.klg are present):
# python -m src.knowledge.encode_kar_protocol --source official --encoder laya --batch-size 16

# 4. Run 4-backbone benchmark + RQ5 ablations + RQ6 latency -> data/processed/kar_protocol_*.csv
# Standalone (Gemma 4 E2B only):
python -m src.evaluation.kar_protocol_benchmark --algos DeepFM DCNv2 AutoInt DIN --sources gemma --epochs 15 --seed 1234
# With Official GPT-3.5 baseline (requires Step 3 --source official):
# python -m src.evaluation.kar_protocol_benchmark --algos DeepFM DCNv2 AutoInt DIN --sources official gemma --epochs 15 --seed 1234
```

### Track A — `KAR-NCF` Chronological Warm-User Prototype (Optional)

```bash
# 1. Per-user chronological 90/10 split -> data/processed/{train,test,movies_clean,users_clean}.csv
python -m src.data.preprocessor

# 2. (Optional) Extract 100 item & 100 Train-only user profiles via LM Studio (Gemma 4 E2B)
#    Skip this step if LM Studio is not running; Step 3 falls back to Train-only structured profiles.
python -m src.knowledge.production_gemma_pipeline

# 3. Encode 384D knowledge vectors (auto-downloads all-MiniLM-L6-v2) -> data/knowledge/*.pt
python -m src.knowledge.build_gemma_embeddings

# 4. Train & evaluate Base NCF vs. KAR-NCF (carves 10% chronological Val) -> checkpoints + kar_benchmark_results.csv
python -m src.evaluation.benchmark

# 5. Run adversarial ablations (Zero / Noise / Shuffled), paired t-test & full-catalog latency audit
python -m src.evaluation.ablation_and_stats
```

### Interactive Dashboard & Tests

```bash
# Optional: export Track B DIN checkpoints (requires Track B Steps 1–3) for the live playground
python -m src.evaluation.export_track_b_demo --epochs 15 --seed 1234

# Launch Streamlit studio (http://localhost:8502)
# Benchmark leaderboards load immediately from tracked CSVs; live playgrounds use exported checkpoints
streamlit run app/main.py --server.port 8502

# Run unit & integration tests (standalone — no dataset, GPU, or LM Studio required)
pytest tests/ -v
```

---

## References

- **KAR:** Xi et al., *Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models*, **ACM RecSys '24** ([arXiv:2306.10933](https://arxiv.org/abs/2306.10933) · [Official Repo](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation)).
- **Backbones & Encoders:** `NCF` (WWW '17), `DeepFM` (IJCAI '17), `DIN` (KDD '18), `AutoInt` (CIKM '19), `DCNv2` (WWW '21), `ModernBERT` (ACL '25), `Laya` (frozen `ModernBERT-large` backbone).
- **Dataset & LLM:** MovieLens-1M (GroupLens), Gemma 4 E2B.

---

<div align="center">
  <sub>MIT License • <a href="https://github.com/AmirGhz-2030">@AmirGhz-2030</a></sub>
</div>
