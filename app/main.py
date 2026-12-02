"""
Streamlit Interactive Dashboard for Phase 2: Knowledge-Augmented Recommender Systems (KAR)
========================================================================================
Features:
1. Executive Overview & Dataset KPI Metrics (MovieLens 1M).
2. Interactive Benchmark Leaderboard & Plotly Comparison Charts (Track B Official KAR Protocol + Track A KAR-NCF).
3. LLM Knowledge Inspector (Gemma 4 E2B User Reasoning & Film Open-World Factual Knowledge).
4. Live Recommendation & Inference Playground (GPU-Accelerated via CUDA).
5. Academic Reference & Methodology Guide for Phase 2 (Huawei KAR Framework).

Developer: AmirGhz-2030 (https://github.com/AmirGhz-2030)
Project: Phase 2 - Knowledge-Augmented Recommender Systems (KAR)
"""

import os
import sys
import time
import json
import yaml
import torch
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.evaluation.benchmark import split_train_val_chronological
from src.evaluation.kar_protocol_benchmark import _build_model
from src.evaluation.metrics import calculate_auc, calculate_logloss
from src.models.kar_ncf import KARNCF

CONFIG_PATH = os.path.join(BASE_DIR, "configs", "kar_ml1m_config.yaml")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "data", "knowledge")
PROTO_DIR = os.path.join(BASE_DIR, "data", "kar_protocol")

# 1. Page Configuration
st.set_page_config(
    page_title="Phase 2: KAR Benchmarking Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 2. Cached Data Loaders
@st.cache_resource
def load_trained_kar_model(n_users, n_items):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = KARNCF(num_users=n_users, num_items=n_items, use_knowledge=True)
    ckpt_path = os.path.join(PROCESSED_DIR, "best_kar_ncf.pt")
    ckpt_loaded = os.path.exists(ckpt_path)
    if ckpt_loaded:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model, device, ckpt_loaded

@st.cache_data
def load_dataset_stats():
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    movies_path = os.path.join(PROCESSED_DIR, "movies_clean.csv")
    users_path = os.path.join(PROCESSED_DIR, "users_clean.csv")

    if not (os.path.exists(train_path) and os.path.exists(movies_path)):
        return None

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    movies_df = pd.read_csv(movies_path)
    users_df = pd.read_csv(users_path)

    n_users = len(users_df)
    n_items = len(movies_df)
    n_interactions = len(train_df) + len(test_df)
    sparsity = (1.0 - (n_interactions / (n_users * n_items))) * 100.0

    # Mirror production_gemma_pipeline.py: carve chronological Val out of train.csv
    # so Page 2 displays strictly Train-only prompt history (excluding Val & Test).
    val_ratio = 0.1
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as cf:
            cfg = yaml.safe_load(cf) or {}
            val_ratio = float(cfg.get("dataset", {}).get("val_ratio", 0.1))
    prompt_train_df, _ = split_train_val_chronological(train_df, val_ratio=val_ratio)

    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": n_interactions,
        "sparsity_pct": sparsity,
        "val_ratio": val_ratio,
        "train_df": train_df,
        "prompt_train_df": prompt_train_df,
        "test_df": test_df,
        "movies_df": movies_df,
        "users_df": users_df
    }


@st.cache_data
def load_benchmark_results():
    res_path = os.path.join(PROCESSED_DIR, "kar_benchmark_results.csv")
    if os.path.exists(res_path):
        return pd.read_csv(res_path)
    return None


@st.cache_data
def load_ablation_results():
    res_path = os.path.join(PROCESSED_DIR, "ablation_stats_results.csv")
    if os.path.exists(res_path):
        return pd.read_csv(res_path)
    return None


@st.cache_data
def load_track_b_results():
    bench_path = os.path.join(PROCESSED_DIR, "kar_protocol_benchmark.csv")
    ab_path = os.path.join(PROCESSED_DIR, "kar_protocol_ablation.csv")
    b_df = pd.read_csv(bench_path, keep_default_na=False) if os.path.exists(bench_path) else None
    a_df = pd.read_csv(ab_path, keep_default_na=False) if os.path.exists(ab_path) else None
    return b_df, a_df


@st.cache_resource
def load_knowledge_embeddings():
    u_path = os.path.join(KNOWLEDGE_DIR, "user_reasoning_embeddings.pt")
    i_path = os.path.join(KNOWLEDGE_DIR, "item_factual_embeddings.pt")
    u_emb = torch.load(u_path, weights_only=False) if os.path.exists(u_path) else {}
    i_emb = torch.load(i_path, weights_only=False) if os.path.exists(i_path) else {}
    return u_emb, i_emb


@st.cache_data
def load_knowledge_data():
    item_path = os.path.join(KNOWLEDGE_DIR, "gemma_item_knowledge.json")
    user_path = os.path.join(KNOWLEDGE_DIR, "gemma_user_reasoning.json")

    item_data = {}
    user_data = {}
    if os.path.exists(item_path):
        with open(item_path, "r", encoding="utf-8") as f:
            item_data = json.load(f)
    if os.path.exists(user_path):
        with open(user_path, "r", encoding="utf-8") as f:
            user_data = json.load(f)

    return item_data, user_data


@st.cache_data
def load_track_b_knowledge():
    paths = {
        "gemma_item": os.path.join(PROTO_DIR, "gemma_knowledge", "item.klg"),
        "gemma_user": os.path.join(PROTO_DIR, "gemma_knowledge", "user.klg"),
        "official_item": os.path.join(PROTO_DIR, "official_knowledge", "item.klg"),
        "official_user": os.path.join(PROTO_DIR, "official_knowledge", "user.klg"),
    }
    loaded = {}
    for key, path in paths.items():
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                loaded[key] = json.load(f)
        else:
            loaded[key] = {}
    return loaded


@st.cache_data
def load_track_b_meta_and_test():
    meta_path = os.path.join(PROTO_DIR, "proc_data", "meta.json")
    test_path = os.path.join(PROTO_DIR, "proc_data", "test_tensors.pt")
    if not (os.path.exists(meta_path) and os.path.exists(test_path)):
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    test_tensors = torch.load(test_path, weights_only=True)

    uids_np = test_tensors["uid"].numpy()
    labels_np = test_tensors["label"].numpy()
    order = np.argsort(uids_np, kind="stable")
    sorted_uids = uids_np[order]
    split_pts = np.flatnonzero(np.diff(sorted_uids)) + 1
    uid_groups = np.split(order, split_pts)
    unique_uids = sorted_uids[np.concatenate(([0], split_pts))]

    id2user = meta.get("id2user", {})
    test_uid_to_rows = {}
    test_user_summaries = []
    test_raw_uids = set()
    for uid_val, rows_idx in zip(unique_uids, uid_groups):
        uid_int = int(uid_val)
        raw_uid = str(id2user.get(str(uid_int), str(uid_int)))
        lbl_slice = labels_np[rows_idx]
        n_pos = int((lbl_slice >= 0.5).sum())
        n_samples = int(len(rows_idx))
        test_uid_to_rows[uid_int] = rows_idx
        test_raw_uids.add(raw_uid)
        test_user_summaries.append({
            "uid": uid_int,
            "raw_uid": raw_uid,
            "n_samples": n_samples,
            "n_pos": n_pos,
            "n_neg": n_samples - n_pos,
        })

    test_user_summaries.sort(key=lambda s: int(s["raw_uid"]) if s["raw_uid"].isdigit() else 0)
    return {
        "meta": meta,
        "test_tensors": test_tensors,
        "test_uid_to_rows": test_uid_to_rows,
        "test_user_summaries": test_user_summaries,
        "test_raw_uids": test_raw_uids,
    }


@st.cache_resource
def load_track_b_embeddings():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    u_path = os.path.join(PROTO_DIR, "embeddings", "gemma_user_mat.pt")
    i_path = os.path.join(PROTO_DIR, "embeddings", "gemma_item_mat.pt")
    if not (os.path.exists(u_path) and os.path.exists(i_path)):
        return None, None, device
    u_mat = torch.load(u_path, map_location=device, weights_only=True)
    i_mat = torch.load(i_path, map_location=device, weights_only=True)
    return u_mat, i_mat, device


@st.cache_resource
def load_trained_track_b_din(num_items, num_attrs, num_ratings, max_hist_len, knowledge_dim=1024):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta_min = {
        "num_items": int(num_items),
        "num_attrs": int(num_attrs),
        "num_ratings": int(num_ratings),
        "max_hist_len": int(max_hist_len),
    }
    kar_model = _build_model("DIN", meta_min, int(knowledge_dim), adaptor_type="gated_res", knowledge_mode="both")
    base_model = _build_model("DIN", meta_min, int(knowledge_dim), adaptor_type="standard", knowledge_mode="none")

    kar_ckpt = os.path.join(PROCESSED_DIR, "best_kar_din_gnreshea.pt")
    base_ckpt = os.path.join(PROCESSED_DIR, "best_base_din.pt")
    kar_loaded = os.path.exists(kar_ckpt)
    base_loaded = os.path.exists(base_ckpt)

    if kar_loaded:
        kar_model.load_state_dict(torch.load(kar_ckpt, map_location=device, weights_only=True))
    if base_loaded:
        base_model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))

    kar_model.to(device).eval()
    base_model.to(device).eval()
    return kar_model, base_model, device, kar_loaded, base_loaded


@st.cache_data
def compute_track_b_knowledge_stats():
    klg = load_track_b_knowledge()
    gi, gu = klg["gemma_item"], klg["gemma_user"]
    oi, ou = klg["official_item"], klg["official_user"]
    common_items = sorted(set(gi.keys()) & set(oi.keys()))
    common_users = sorted(set(gu.keys()) & set(ou.keys()))
    if not (common_items and common_users):
        return None
    return {
        "n_items": len(gi),
        "n_users": len(gu),
        "item_gemma_words": [len(str(gi[k].get("ans", "")).split()) for k in common_items],
        "item_official_words": [len(str(oi[k].get("ans", "")).split()) for k in common_items],
        "user_gemma_words": [len(str(gu[k].get("ans", "")).split()) for k in common_users],
        "user_official_words": [len(str(ou[k].get("ans", "")).split()) for k in common_users],
    }


# 3. Sidebar Navigation
st.sidebar.title("🧠 RecSys Studio")
st.sidebar.markdown("**Phase 2: Knowledge Augmentation**")
st.sidebar.markdown("*LLM Reasoning & MoE Adaptor*")
st.sidebar.markdown("---")

nav_choice = st.sidebar.radio(
    "Navigation Menu",
    [
        "📊 Benchmark & Leaderboard",
        "🔍 LLM Knowledge Inspector",
        "🎮 Live Recommendation Playground",
        "📈 Dataset & Knowledge Analytics",
        "📖 Academic & Methodology Guide"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Project:** Phase 2 KAR RecSys\n\n"
    "**Developer:** [![GitHub](https://img.shields.io/badge/GitHub-AmirGhz--2030-181717?style=flat-square&logo=github)](https://github.com/AmirGhz-2030)\n\n"
    "**Model:** Gemma 4 E2B\n\n"
    "**Dataset:** MovieLens 1M"
)

data = load_dataset_stats()
bench_df = load_benchmark_results()
ablation_df = load_ablation_results()
track_b_df, track_b_ab_df = load_track_b_results()
item_know, user_know = load_knowledge_data()

# ==========================================
# PAGE 1: BENCHMARK & LEADERBOARD
# ==========================================
if nav_choice == "📊 Benchmark & Leaderboard":
    st.title("🏆 Phase 2: Knowledge-Augmented Benchmark Leaderboard")
    st.markdown(
        "Dual-track empirical evaluation of **Local Gemma 4 E2B ($0 API cost)** + **Hybrid-Expert MoE Adaptors** on **MovieLens-1M**: "
        "**Track A** (`KAR-NCF`, per-user chronological split) and **Track B** (Official ACM RecSys '24 User-ID 90/10 cold-user protocol across 4 CTR backbones: `DeepFM`, `DCNv2`, `AutoInt`, `DIN`)."
    )

    if data:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Active Users", f"{data['n_users']:,}")
        col2.metric("Catalog Movies", f"{data['n_items']:,}")
        col3.metric("Total Ratings", f"{data['n_interactions']:,}")
        col4.metric("Matrix Sparsity", f"{data['sparsity_pct']:.2f}%")

    st.markdown("---")

    tab_b, tab_a = st.tabs([
        "🎯 Track B: Official KAR Protocol (4 Backbones, Cold-User)",
        "🧩 Track A: KAR-NCF (Chronological Split)"
    ])

    with tab_b:
        st.subheader("📋 Track B — Official KAR Protocol (User-ID 90/10, Laya ModernBERT-large 1024D)")
        st.caption(
            "Controlled comparison on 4,893 Train / 543 Val / 604 Unseen Cold-Start Test users (91,127 test samples, max_hist_len=10). "
            "Compares Base models, Official KAR (`gpt-3.5-turbo` Baseline, Standard HEA), and Local Gemma 4 E2B (Proposed, $0) across Standard HEA, Naive Residual HEA, and **GNResHEA (Proposed)**."
        )
        if track_b_df is not None:
            # Optional backbone filter so user can inspect all 4 backbones or focus on specific ones
            all_backbones = list(track_b_df["Backbone"].unique())
            selected_backbones = st.multiselect(
                "Filter CTR Backbones",
                options=all_backbones,
                default=all_backbones,
                key="track_b_backbone_filter",
            )
            filtered_b = track_b_df[track_b_df["Backbone"].isin(selected_backbones or all_backbones)].copy()

            # Build publication-grade formatted display dataframe (all 10 columns fit desktop viewport with zero clipping)
            disp_rows = []
            for _, r in filtered_b.iterrows():
                is_base = str(r["Knowledge_Source"]).startswith("None")
                adaptor_raw = str(r["Adaptor"])
                adaptor_txt = "—" if (adaptor_raw in ("", "None", "nan")) else adaptor_raw
                src_short = (
                    "None (Base)" if is_base else
                    "gpt-3.5-turbo (KAR)" if "GPT-3.5" in str(r["Knowledge_Source"]) else
                    "Gemma 4 E2B (Proposed)"
                )
                rel_gain_txt = "Baseline" if is_base else f"{float(r['Rel_AUC_Gain_Pct']):+.2f}%"
                t_txt = "—" if is_base else f"{float(r['Paired_t_vs_Base']):.2f}"
                p_txt = "—" if is_base else f"{float(r['Paired_p_vs_Base']):.2e}"
                lat_txt = (
                    f"{float(r['Lat_wo_apt_ms']):.2f} ms"
                    if is_base
                    else f"{float(r['Lat_w_apt_ms']):.2f} / {float(r['Lat_wo_apt_ms']):.2f} ms"
                )
                disp_rows.append({
                    "Backbone": str(r["Backbone"]),
                    "Knowledge Source": src_short,
                    "Adaptor": adaptor_txt,
                    "Val AUC": f"{float(r['Val_AUC']):.4f}",
                    "Test AUC": f"{float(r['Test_AUC']):.4f}",
                    "LogLoss": f"{float(r['Test_LogLoss']):.4f}",
                    "Rel. AUC %": rel_gain_txt,
                    "t-stat": t_txt,
                    "p-value": p_txt,
                    "Lat (w/ | w/o)": lat_txt,
                })
            disp_df = pd.DataFrame(disp_rows)

            def _style_track_b_row(row):
                if "GNResHEA (Proposed)" in str(row["Adaptor"]):
                    return ["background-color: #1b5e20; color: #ffffff; font-weight: 700;"] * len(row)
                if str(row["Knowledge Source"]).startswith("None"):
                    return ["background-color: rgba(148, 163, 184, 0.16); font-weight: 500;"] * len(row)
                return [""] * len(row)

            table_height = min(760, (len(disp_df) + 1) * 35 + 10)
            st.dataframe(
                disp_df.style.apply(_style_track_b_row, axis=1),
                width="stretch",
                hide_index=True,
                height=table_height,
                column_config={
                    "Backbone": st.column_config.TextColumn("Backbone", width=78),
                    "Knowledge Source": st.column_config.TextColumn("Knowledge Source", width=175),
                    "Adaptor": st.column_config.TextColumn("Adaptor", width=155),
                    "Val AUC": st.column_config.TextColumn("Val AUC", width=74),
                    "Test AUC": st.column_config.TextColumn("Test AUC ↑", width=82),
                    "LogLoss": st.column_config.TextColumn("LogLoss ↓", width=76),
                    "Rel. AUC %": st.column_config.TextColumn("Rel. AUC %", width=84),
                    "t-stat": st.column_config.TextColumn("t-stat", width=64),
                    "p-value": st.column_config.TextColumn("p-value", width=86),
                    "Lat (w/ | w/o)": st.column_config.TextColumn("Lat (w/ | w/o)", width=116),
                },
            )

            # Grouped bar chart comparing Base vs gpt-3.5-turbo Baseline vs Gemma StdHEA vs Gemma GNResHEA
            plot_df = filtered_b[
                filtered_b["Adaptor"].isin(["None", "Standard HEA (Paper)", "GNResHEA (Proposed)"])
            ].copy()

            def _short_method_label(row):
                if str(row["Knowledge_Source"]).startswith("None"):
                    return "Base"
                llm = "gpt-3.5-turbo" if "GPT-3.5" in str(row["Knowledge_Source"]) else "Gemma"
                ad = "GNResHEA" if "GNResHEA" in str(row["Adaptor"]) else "StdHEA"
                return f"{llm} + {ad}"

            plot_df["Method"] = plot_df.apply(_short_method_label, axis=1)
            method_order = ["Base", "gpt-3.5-turbo + StdHEA", "Gemma + StdHEA", "Gemma + GNResHEA"]
            method_colors = {
                "Base": "#64748b",
                "gpt-3.5-turbo + StdHEA": "#3b82f6",
                "Gemma + StdHEA": "#f59e0b",
                "Gemma + GNResHEA": "#16a34a",
            }

            c1, c2 = st.columns(2)
            with c1:
                fig_b1 = px.bar(
                    plot_df,
                    x="Backbone",
                    y="Test_AUC",
                    color="Method",
                    category_orders={"Method": method_order},
                    color_discrete_map=method_colors,
                    barmode="group",
                    text=plot_df["Test_AUC"].map(lambda v: f"{float(v):.4f}"),
                    title="Track B Test AUC Across CTR Backbones (Higher is Better)",
                )
                fig_b1.update_traces(textposition="outside", textfont_size=10)
                fig_b1.update_layout(
                    yaxis_title="Test AUC",
                    yaxis_range=[0.778, 0.7935],
                    height=430,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title=None),
                    margin=dict(t=95, b=40, l=45, r=15),
                )
                st.plotly_chart(fig_b1, width="stretch")
            with c2:
                fig_b2 = px.bar(
                    plot_df,
                    x="Backbone",
                    y="Test_LogLoss",
                    color="Method",
                    category_orders={"Method": method_order},
                    color_discrete_map=method_colors,
                    barmode="group",
                    text=plot_df["Test_LogLoss"].map(lambda v: f"{float(v):.4f}"),
                    title="Track B Test LogLoss Across CTR Backbones (Lower is Better)",
                )
                fig_b2.update_traces(textposition="outside", textfont_size=10)
                fig_b2.update_layout(
                    yaxis_title="Test LogLoss",
                    yaxis_range=[0.540, 0.5565],
                    height=430,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title=None),
                    margin=dict(t=95, b=40, l=45, r=15),
                )
                st.plotly_chart(fig_b2, width="stretch")

            if track_b_ab_df is not None:
                st.markdown("### 🧪 RQ5 Knowledge Synergy Ablation (Local Gemma 4 E2B + GNResHEA — Proposed)")
                ab_disp = track_b_ab_df[track_b_ab_df["Backbone"].isin(selected_backbones or all_backbones)].copy()
                ab_disp["Knowledge_Mode_Label"] = ab_disp["Knowledge_Mode"].replace({"None": "None (Base)"})
                ab_table = pd.DataFrame({
                    "Backbone": ab_disp["Backbone"],
                    "Knowledge Mode": ab_disp["Knowledge_Mode_Label"],
                    "Test AUC ↑": ab_disp["Test_AUC"].map(lambda v: f"{float(v):.4f}"),
                    "LogLoss ↓": ab_disp["Test_LogLoss"].map(lambda v: f"{float(v):.4f}"),
                    "Δ AUC vs None": ab_disp["Delta_AUC_vs_None"].map(lambda v: "Baseline" if float(v) == 0 else f"{float(v):+.4f}"),
                })

                def _style_rq5_row(row):
                    if "Both" in str(row["Knowledge Mode"]):
                        return ["background-color: #1b5e20; color: #ffffff; font-weight: 700;"] * len(row)
                    if "None" in str(row["Knowledge Mode"]):
                        return ["background-color: rgba(148, 163, 184, 0.16); font-weight: 500;"] * len(row)
                    return [""] * len(row)

                rq5_order = ["None (Base)", "Fact-Only (Item)", "Reas-Only (User)", "Both (Fact + Reas)"]
                rq5_colors = {
                    "None (Base)": "#64748b",
                    "Fact-Only (Item)": "#38bdf8",
                    "Reas-Only (User)": "#f59e0b",
                    "Both (Fact + Reas)": "#16a34a",
                }

                ca1, ca2 = st.columns([1.0, 1.1])
                with ca1:
                    st.dataframe(
                        ab_table.style.apply(_style_rq5_row, axis=1),
                        width="stretch",
                        hide_index=True,
                        height=min(620, (len(ab_table) + 1) * 35 + 10),
                    )
                with ca2:
                    fig_ab = px.bar(
                        ab_disp,
                        x="Backbone",
                        y="Test_AUC",
                        color="Knowledge_Mode_Label",
                        category_orders={"Knowledge_Mode_Label": rq5_order},
                        color_discrete_map=rq5_colors,
                        barmode="group",
                        text=ab_disp["Test_AUC"].map(lambda v: f"{float(v):.4f}"),
                        title="RQ5: Fact vs. Reas vs. Both (1+1 > 2 on 3/4 Backbones)",
                    )
                    fig_ab.update_traces(textposition="outside", textfont_size=10)
                    fig_ab.update_layout(
                        title_font_size=14,
                        yaxis_title="Test AUC",
                        yaxis_range=[0.779, 0.7935],
                        height=440,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title=None),
                        margin=dict(t=95, b=40, l=45, r=15),
                    )
                    st.plotly_chart(fig_ab, width="stretch")
        else:
            st.warning("Track B results not found. Run `python -m src.evaluation.kar_protocol_benchmark` first.")

        st.markdown("### 📑 Original KAR Paper Reference (Xi et al., ACM RecSys '24 — Table 1, MovieLens-1M)")
        paper_reference = pd.DataFrame([
            {"Backbone (Paper Table 1)": "DeepFM", "Base AUC / LL": "0.7824 / 0.5518", "+KAR AUC / LL": "0.7919 / 0.5432", "Relative Gain": "+1.22% AUC"},
            {"Backbone (Paper Table 1)": "DCNv2", "Base AUC / LL": "0.7830 / 0.5516", "+KAR AUC / LL": "0.7935 / 0.5410", "Relative Gain": "+1.34% AUC"},
            {"Backbone (Paper Table 1)": "AutoInt", "Base AUC / LL": "0.7821 / 0.5520", "+KAR AUC / LL": "0.7931 / 0.5430", "Relative Gain": "+1.40% AUC"},
            {"Backbone (Paper Table 1)": "DIN (Best Paper)", "Base AUC / LL": "0.7863 / 0.5486", "+KAR AUC / LL": "0.7961 / 0.5370", "Relative Gain": "+1.24% AUC"},
        ])
        st.dataframe(paper_reference, width="stretch", hide_index=True)
        st.caption(
            "Paper setup: knowledge generated by gpt-3.5-turbo "
            "([Official KAR Repo](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation)), "
            "encoded with ChatGLM-6B (4096D), trained on 5,436 users without a Validation carve."
        )
        with st.expander("📖 Metric & Reading Guide (How Table Numbers Are Computed)", expanded=False):
            st.markdown(
                "- **Relative AUC Gain (`Rel. AUC %`):** Percentage improvement relative to each backbone's own `None (Base)` row: "
                "`(AUC_new - AUC_base) / AUC_base × 100%` computed on **full-precision unrounded floats** "
                "(e.g., for DeepFM: rounded difference `0.7871 - 0.7814 = +0.0057`, divided by `0.7814` ≈ `+0.73%`, "
                "which rounds to **`+0.72%`** using exact unrounded floats; likewise DIN's two `0.7907` rows round to `+0.80%` and `+0.79%`).\n"
                "- **`t-stat` & `p-value`:** Two-sided paired *t*-test on per-sample BCE losses (`N = 91,127`) vs. that backbone's `Base` model (`p < 0.001` indicates >99.9% significance; `p = 0.889` on `DIN + Naive Residual` confirms no significant gain).\n"
                "- **Latencies (`w/` | `w/o`):** Mean batch-256 inference time running the live adaptor (`w/ apt`) vs. pre-stored 32D adapted vectors (`w/o apt`)."
            )

    with tab_a:
        st.subheader("📋 Track A Leaderboard (KAR-NCF, Per-User Chronological Split)")
        if bench_df is not None:
            ta_disp = pd.DataFrame({
                "Model": bench_df["Model"],
                "Test AUC ↑": bench_df["AUC"].map(lambda v: f"{float(v):.4f}"),
                "Test LogLoss ↓": bench_df["LogLoss"].map(lambda v: f"{float(v):.4f}"),
                "Improvement": bench_df["Improvement"],
            })

            def _style_track_a_row(row):
                if "KAR-NCF" in str(row["Model"]):
                    return ["background-color: #1b5e20; color: #ffffff; font-weight: 700;"] * len(row)
                return ["background-color: rgba(148, 163, 184, 0.16); font-weight: 500;"] * len(row)

            st.dataframe(
                ta_disp.style.apply(_style_track_a_row, axis=1),
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning("Benchmark results not found. Please run src/evaluation/benchmark.py")

        if bench_df is not None:
            ca_c1, ca_c2 = st.columns(2)
            with ca_c1:
                fig = px.bar(
                    bench_df,
                    x="Model",
                    y="AUC",
                    color="Model",
                    text=bench_df["AUC"].map(lambda v: f"{float(v):.4f}"),
                    title="Track A Test AUC Comparison (Higher is Better)",
                    color_discrete_sequence=["#64748b", "#16a34a"],
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(showlegend=False, yaxis_range=[0.79, 0.825], height=350, margin=dict(t=55, b=35))
                st.plotly_chart(fig, width="stretch")

            with ca_c2:
                fig2 = px.bar(
                    bench_df,
                    x="Model",
                    y="LogLoss",
                    color="Model",
                    text=bench_df["LogLoss"].map(lambda v: f"{float(v):.4f}"),
                    title="Track A Test LogLoss Comparison (Lower is Better)",
                    color_discrete_sequence=["#dc2626", "#2563eb"],
                )
                fig2.update_traces(textposition="outside")
                fig2.update_layout(showlegend=False, yaxis_range=[0.51, 0.55], height=350, margin=dict(t=55, b=35))
                st.plotly_chart(fig2, width="stretch")

        if ablation_df is not None:
            st.markdown("### 🧪 Adversarial Knowledge Ablations (Held-Out Test N=97,383)")
            ab_a_disp = pd.DataFrame({
                "Condition": ablation_df["Condition"],
                "Test AUC ↑": ablation_df["Test_AUC"].map(lambda v: f"{float(v):.4f}"),
                "Test LogLoss ↓": ablation_df["Test_LogLoss"].map(lambda v: f"{float(v):.4f}"),
                "Δ AUC vs Base": ablation_df["Delta_AUC_vs_Base"].map(
                    lambda v: "Baseline" if float(v) == 0 else f"{float(v):+.4f}"
                ),
            })

            def _style_ab_a_row(row):
                if "KAR-NCF" in str(row["Condition"]):
                    return ["background-color: #1b5e20; color: #ffffff; font-weight: 700;"] * len(row)
                if "Base NCF" in str(row["Condition"]):
                    return ["background-color: rgba(148, 163, 184, 0.16); font-weight: 500;"] * len(row)
                return [""] * len(row)

            st.dataframe(
                ab_a_disp.style.apply(_style_ab_a_row, axis=1),
                width="stretch",
                hide_index=True,
            )

# ==========================================
# PAGE 2: LLM KNOWLEDGE INSPECTOR
# ==========================================
elif nav_choice == "🔍 LLM Knowledge Inspector":
    st.title("🔍 LLM Knowledge & Reasoning Inspector")
    st.markdown(
        "Compare full anti-hallucination **Track B** knowledge (**3,706 films / 6,040 users**, Gemma 4 E2B vs. Official `gpt-3.5-turbo`) "
        "alongside the **Track A** prototype sample (100 films / 100 users)."
    )

    tb_klg = load_track_b_knowledge()
    tb_meta_pack = load_track_b_meta_and_test()
    has_track_b_klg = bool(tb_klg["gemma_item"] and tb_klg["gemma_user"])

    inspector_modes = [
        "🎯 Track B: Full Anti-Hallucination Knowledge (3,706 Films / 6,040 Users)",
        "🧩 Track A: Prototype Sample (100 Films / 100 Users)",
    ]
    inspector_mode = st.radio(
        "Knowledge Source",
        options=inspector_modes,
        index=0 if has_track_b_klg else 1,
        horizontal=True,
        key="inspector_mode_radio",
    )

    if inspector_mode.startswith("🎯 Track B"):
        if not has_track_b_klg or not data:
            st.warning(
                "Track B knowledge files (`data/kar_protocol/gemma_knowledge/{item,user}.klg`) were not found. "
                "Run `python -m src.knowledge.extract_full_ml1m_gemma` or switch to Track A above."
            )
        else:
            col1, col2 = st.columns(2)
            test_raw_uids = tb_meta_pack["test_raw_uids"] if tb_meta_pack else set()
            users_by_raw = data["users_df"].set_index("user_id")
            movies_by_raw = data["movies_df"].set_index("movie_id")

            with col1:
                st.subheader("👤 User Preference Reasoning (6,040 ML-1M Users)")
                cold_only = st.checkbox(
                    "Filter to 604 Cold-Start Test Users only",
                    value=False,
                    disabled=(len(test_raw_uids) == 0),
                    key="tb_inspector_cold_only",
                )
                all_raw_users = sorted(
                    [k for k in tb_klg["gemma_user"].keys() if str(k).isdigit()],
                    key=int,
                )
                user_options = [u for u in all_raw_users if (u in test_raw_uids)] if (cold_only and test_raw_uids) else all_raw_users

                if user_options:
                    selected_raw_uid = st.selectbox(
                        f"Select MovieLens User ID ({len(user_options):,} Profiles)",
                        options=user_options,
                        index=0,
                        format_func=lambda u: (
                            f"User #{u} — {'Cold-Start Test' if u in test_raw_uids else 'Train/Val'}"
                            if test_raw_uids
                            else f"User #{u}"
                        ),
                        key="tb_inspector_user_sel",
                    )
                    uid_int = int(selected_raw_uid)
                    split_badge = (
                        "🧊 Cold-Start Test (Unseen in Train)"
                        if selected_raw_uid in test_raw_uids
                        else ("🟢 Train/Val Split" if test_raw_uids else "MovieLens-1M")
                    )
                    if uid_int in users_by_raw.index:
                        u_meta = users_by_raw.loc[uid_int]
                        st.markdown(
                            f"**Split:** {split_badge} | **Gender:** `{u_meta['gender']}` | "
                            f"**Age:** `{u_meta['age']}` | **Occupation:** `{u_meta['occupation']}`"
                        )
                    else:
                        st.markdown(f"**Split:** {split_badge}")

                    g_u_entry = tb_klg["gemma_user"][selected_raw_uid]
                    g_u_prompt = str(g_u_entry.get("prompt", ""))
                    g_u_ans = str(g_u_entry.get("ans", ""))

                    with st.expander("📜 Leak-Free Prompt Context (Pre-begin_index History)", expanded=False):
                        st.markdown(g_u_prompt or "*Prompt text unavailable.*")

                    st.markdown(f"**🧠 Gemma 4 E2B (Proposed — Anti-Hallucination & Contrastive, $0 API) · `{len(g_u_ans.split())} words`:**")
                    st.info(g_u_ans)

                    o_u_entry = tb_klg["official_user"].get(selected_raw_uid)
                    if o_u_entry:
                        o_u_ans = str(o_u_entry.get("ans", ""))
                        with st.expander(f"🤖 Official KAR gpt-3.5-turbo Baseline (Paper Reference · {len(o_u_ans.split())} words)", expanded=True):
                            st.write(o_u_ans)
                else:
                    st.warning("No matching users found for the current filter.")

            with col2:
                st.subheader("🎬 Item Factual Knowledge (3,706 Catalog Films)")
                item_options = sorted(
                    [k for k in tb_klg["gemma_item"].keys() if str(k).isdigit()],
                    key=int,
                )
                if item_options:
                    def _fmt_item_option(raw_mid: str) -> str:
                        mid_i = int(raw_mid)
                        if mid_i in movies_by_raw.index:
                            return f"{movies_by_raw.loc[mid_i, 'title']} [Movie ID #{raw_mid}]"
                        return f"Movie ID #{raw_mid}"

                    selected_raw_mid = st.selectbox(
                        f"Select Catalog Film ({len(item_options):,} Rated Films)",
                        options=item_options,
                        index=0,
                        format_func=_fmt_item_option,
                        key="tb_inspector_item_sel",
                    )
                    mid_i = int(selected_raw_mid)
                    if mid_i in movies_by_raw.index:
                        m_row = movies_by_raw.loc[mid_i]
                        st.markdown(f"**Target Movie:** `{m_row['title']}`  \n**Genres:** `{m_row['genres']}`")
                    else:
                        st.markdown(f"**Target Movie ID:** `{selected_raw_mid}`")

                    g_i_ans = str(tb_klg["gemma_item"][selected_raw_mid].get("ans", ""))
                    st.markdown(f"**🧠 Gemma 4 E2B (Proposed — Genre-Grounded Anti-Hallucination) · `{len(g_i_ans.split())} words`:**")
                    st.success(g_i_ans)

                    o_i_entry = tb_klg["official_item"].get(selected_raw_mid)
                    if o_i_entry:
                        o_i_ans = str(o_i_entry.get("ans", ""))
                        with st.expander(f"🤖 Official KAR gpt-3.5-turbo Baseline (Paper Reference · {len(o_i_ans.split())} words)", expanded=True):
                            st.write(o_i_ans)
                else:
                    st.warning("No Track B item knowledge entries found.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("👤 User Preference Reasoning (Factorized)")
            if user_know and data:
                available_users = sorted(
                    [str(k) for k in user_know.keys() if str(k).isdigit()],
                    key=int
                )
                if available_users:
                    selected_uid = st.selectbox(
                        f"Select User Index ({len(available_users)} Gemma Profiles)",
                        options=available_users,
                        index=0
                    )

                    # Show strictly Train-only user history (exact 8 films used in LLM prompt context, Val/Test excluded)
                    prompt_train_df = data["prompt_train_df"]
                    user_history = prompt_train_df[
                        (prompt_train_df["user_idx"] == int(selected_uid)) & (prompt_train_df["label"] == 1)
                    ].tail(8)

                    st.markdown(
                        f"**Liked Movies for User #{selected_uid} "
                        f"(Train-Only Prompt Context — Val/Test Excluded, Last 8 Films):**"
                    )
                    hist_disp = user_history[["title", "genres", "rating"]].rename(
                        columns={"title": "Title", "genres": "Genres", "rating": "Rating"}
                    )
                    st.dataframe(
                        hist_disp,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Title": st.column_config.TextColumn("Title", width="medium"),
                            "Genres": st.column_config.TextColumn("Genres", width="medium"),
                            "Rating": st.column_config.NumberColumn("Rating", width=70, format="%d ★"),
                        },
                    )

                    st.markdown("**🧠 Gemma 4 E2B Synthesized Taste Profile:**")
                    st.info(user_know[selected_uid])
                else:
                    st.warning("No valid Gemma user reasoning entries found.")
            else:
                st.warning("No Gemma user reasoning data available.")

        with col2:
            st.subheader("🎬 Item Factual Knowledge")
            if item_know and data:
                movies_df = data["movies_df"]
                valid_movie_ids = set(movies_df["movie_idx"].astype(int).tolist())
                available_items = sorted(
                    [str(k) for k in item_know.keys() if str(k).isdigit() and int(k) in valid_movie_ids],
                    key=int
                )
                if available_items:
                    selected_mid = st.selectbox(
                        f"Select Movie Index ({len(available_items)} Catalog Films)",
                        options=available_items,
                        index=0
                    )

                    movie_row = movies_df[movies_df["movie_idx"] == int(selected_mid)].iloc[0]

                    st.markdown(f"**Target Movie:** `{movie_row['title']}`")
                    st.markdown(f"**Genres:** `{movie_row['genres']}`")

                    st.markdown("**🧠 Gemma 4 E2B Cinematic & Thematic Context:**")
                    st.success(item_know[selected_mid])
                else:
                    st.warning("No valid Gemma item knowledge entries found.")
            else:
                st.warning("No Gemma item knowledge data available.")

# ==========================================
# PAGE 3: LIVE RECOMMENDATION PLAYGROUND
# ==========================================
elif nav_choice == "🎮 Live Recommendation Playground":
    st.title("🎮 Live Recommendation Playground")
    st.markdown(
        "Test real-time CTR & Top-K predictions with **Track B (`DIN + Gemma 4 E2B + GNResHEA`, 1024D Cold-Start)** "
        "or **Track A (`KAR-NCF`, 384D Full-Catalog)**."
    )

    tb_meta_pack = load_track_b_meta_and_test()
    tb_u_mat, tb_i_mat, tb_emb_device = load_track_b_embeddings()
    has_track_b_playground = bool(tb_meta_pack is not None and tb_u_mat is not None and tb_i_mat is not None)

    playground_modes = [
        "🎯 Track B: DIN + Gemma 4 E2B + GNResHEA (1024D, 604 Cold-Start Test Users)",
        "🧩 Track A: KAR-NCF (384D, Full-Catalog Top-K)",
    ]
    playground_mode = st.radio(
        "Inference Architecture",
        options=playground_modes,
        index=0 if has_track_b_playground else 1,
        horizontal=True,
        key="playground_mode_radio",
    )

    def _time_forward(fn, dev: str, warmup: int = 3, runs: int = 20):
        for _ in range(warmup):
            _ = fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        ts = []
        out = None
        for _ in range(runs):
            t0 = time.perf_counter()
            out = fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return out, float(np.mean(ts))

    if playground_mode.startswith("🎯 Track B"):
        if not has_track_b_playground or not data:
            st.warning(
                "Track B tensors (`data/kar_protocol/proc_data/`) or 1024D embeddings "
                "(`data/kar_protocol/embeddings/gemma_{user,item}_mat.pt`) were not found. "
                "Switch to Track A above or run the Track B encoding pipeline first."
            )
        else:
            tb_meta = tb_meta_pack["meta"]
            summaries = tb_meta_pack["test_user_summaries"]
            default_u_idx = next(
                (idx for idx, s in enumerate(summaries) if s["n_samples"] >= 20 and s["n_pos"] > 0 and s["n_neg"] > 0),
                0,
            )
            tb_klg = load_track_b_knowledge()
            users_by_raw = data["users_df"].set_index("user_id")
            movies_by_raw = data["movies_df"].set_index("movie_id")

            col_inp, col_res = st.columns([1, 2])

            with col_inp:
                st.subheader("🎯 Cold-Start Test User Selection")
                selected_summary = st.selectbox(
                    f"Select Cold-Start Test User ({len(summaries)} Unseen Users)",
                    options=summaries,
                    index=default_u_idx,
                    format_func=lambda s: f"User #{s['raw_uid']} ({s['n_samples']} test items: {s['n_pos']} liked / {s['n_neg']} disliked)",
                    key="tb_playground_user_sel",
                )
                n_samples = selected_summary["n_samples"]
                if n_samples > 5:
                    top_n = st.slider(
                        "Show Top-N Scored Test Items",
                        min_value=5,
                        max_value=min(50, n_samples),
                        value=min(15, n_samples),
                        key="tb_top_n_slider",
                    )
                else:
                    top_n = n_samples

                raw_uid = selected_summary["raw_uid"]
                uid_int = int(raw_uid) if str(raw_uid).isdigit() else -1
                st.markdown(f"- **MovieLens User ID:** `#{raw_uid}`")
                if uid_int in users_by_raw.index:
                    u_meta = users_by_raw.loc[uid_int]
                    st.markdown(f"- **Gender:** `{u_meta['gender']}`")
                    st.markdown(f"- **Age Group:** `{u_meta['age']}`")
                    st.markdown(f"- **Occupation:** `{u_meta['occupation']}`")
                st.markdown("- **Split:** `Cold-Start Test (Unseen in Train)`")

                g_u_profile = tb_klg["gemma_user"].get(raw_uid, {}).get("ans", "")
                if g_u_profile:
                    with st.expander("🧠 Gemma 4 E2B Contrastive Profile (1024D Source)", expanded=False):
                        st.write(g_u_profile)

                st.markdown("---")
                st.markdown("### ⚡ Inference Serving")
                compute_backend = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
                st.info(
                    f"**Compute Backend:** `{compute_backend}`\n\n"
                    "**Knowledge Cache:** `Full 1024D Laya (3,706 films / 6,040 users, Anti-Hallucination Gemma 4 E2B)`\n\n"
                    "**Serving Modes:** `Live GNResHEA (w/ apt)` vs. `Pre-stored 32D (w/o apt)`"
                )

            with col_res:
                st.subheader(f"📊 Live CTR Scoring — Cold-Start User #{raw_uid} ({n_samples} Held-Out Test Items)")
                kar_model, base_model, dev, kar_loaded, base_loaded = load_trained_track_b_din(
                    tb_meta["num_items"],
                    tb_meta["num_attrs"],
                    tb_meta["num_ratings"],
                    tb_meta["max_hist_len"],
                    knowledge_dim=int(tb_u_mat.shape[1]),
                )
                if not kar_loaded:
                    st.warning(
                        "⚠️ Track B checkpoint `data/processed/best_kar_din_gnreshea.pt` was not found. "
                        "Run `python -m src.evaluation.export_track_b_demo` first to inspect trained weights."
                    )

                row_idx_t = torch.from_numpy(tb_meta_pack["test_uid_to_rows"][selected_summary["uid"]])
                tt = tb_meta_pack["test_tensors"]
                uid_t = tt["uid"][row_idx_t].to(dev)
                iid_t = tt["iid"][row_idx_t].to(dev)
                aid_t = tt["aid"][row_idx_t].to(dev)
                h_iid_t = tt["hist_iid_seq"][row_idx_t].to(dev)
                h_aid_t = tt["hist_aid_seq"][row_idx_t].to(dev)
                h_rate_t = tt["hist_rate_seq"][row_idx_t].to(dev)
                h_len_t = tt["hist_seq_len"][row_idx_t].to(dev)
                y_true = tt["label"][row_idx_t].numpy()

                u_k = tb_u_mat.to(dev)[uid_t]
                i_k = tb_i_mat.to(dev)[iid_t]

                with torch.no_grad():
                    logits_apt, t_w_apt_ms = _time_forward(
                        lambda: kar_model(iid_t, aid_t, h_iid_t, h_aid_t, h_rate_t, h_len_t, u_k, i_k),
                        dev,
                    )
                    pre_aug = kar_model.adaptor(u_k, i_k)
                    logits_no_apt, t_wo_apt_ms = _time_forward(
                        lambda: kar_model(iid_t, aid_t, h_iid_t, h_aid_t, h_rate_t, h_len_t, precomputed_aug=pre_aug),
                        dev,
                    )
                    kar_probs = torch.sigmoid(logits_apt).cpu().numpy()
                    max_diff = float((logits_apt - logits_no_apt).abs().max().item())
                    base_probs = (
                        torch.sigmoid(base_model(iid_t, aid_t, h_iid_t, h_aid_t, h_rate_t, h_len_t)).cpu().numpy()
                        if base_loaded
                        else None
                    )

                has_both = bool(y_true.min() < 0.5 and y_true.max() > 0.5)
                kar_auc = calculate_auc(y_true, kar_probs) if has_both else None
                kar_ll = calculate_logloss(y_true, kar_probs)
                base_auc = calculate_auc(y_true, base_probs) if (base_probs is not None and has_both) else None
                base_ll = calculate_logloss(y_true, base_probs) if base_probs is not None else None

                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                if kar_auc is not None:
                    auc_delta = f"{kar_auc - base_auc:+.4f} vs Base DIN" if base_auc is not None else None
                    col_m1.metric("User Test AUC (GNResHEA)", f"{kar_auc:.4f}", delta=auc_delta)
                else:
                    col_m1.metric("User Test AUC (GNResHEA)", "N/A (1 class)")
                ll_delta = f"{kar_ll - base_ll:+.4f} vs Base DIN" if base_ll is not None else None
                col_m2.metric("User LogLoss (GNResHEA)", f"{kar_ll:.4f}", delta=ll_delta, delta_color="inverse")
                col_m3.metric("Latency (w/ apt)", f"{t_w_apt_ms:.2f} ms")
                col_m4.metric("Latency (w/o apt 32D Cache)", f"{t_wo_apt_ms:.2f} ms")

                sort_order = np.argsort(kar_probs)[::-1][:top_n]
                iids_cpu = iid_t.cpu().numpy()
                id2item = tb_meta.get("id2item", {})
                table_rows = []
                for rank_i, pos in enumerate(sort_order, 1):
                    iid_val = int(iids_cpu[pos])
                    raw_mid = str(id2item.get(str(iid_val), ""))
                    mid_int = int(raw_mid) if raw_mid.isdigit() else -1
                    if mid_int in movies_by_raw.index:
                        m_info = movies_by_raw.loc[mid_int]
                        m_title, m_genres = m_info["title"], m_info["genres"]
                    else:
                        m_title, m_genres = f"Movie #{raw_mid or iid_val}", "—"

                    k_score = float(kar_probs[pos])
                    b_score_str = f"{float(base_probs[pos]):.4f}" if base_probs is not None else "—"
                    d_score_str = f"{k_score - float(base_probs[pos]):+.4f}" if base_probs is not None else "—"
                    lbl_str = "👍 Liked (4–5★)" if y_true[pos] >= 0.5 else "👎 Disliked (1–3★)"
                    table_rows.append({
                        "Rank": f"#{rank_i}",
                        "Movie Title": m_title,
                        "Genres": m_genres,
                        "GNResHEA Score": f"{k_score:.4f}",
                        "Base DIN Score": b_score_str,
                        "Δ Score": d_score_str,
                        "Actual Label": lbl_str,
                    })

                st.dataframe(
                    pd.DataFrame(table_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Rank": st.column_config.TextColumn("Rank", width=55),
                        "Movie Title": st.column_config.TextColumn("Movie Title", width="medium"),
                        "Genres": st.column_config.TextColumn("Genres", width="small"),
                        "GNResHEA Score": st.column_config.TextColumn("GNResHEA Score", width=110),
                        "Base DIN Score": st.column_config.TextColumn("Base DIN Score", width=105),
                        "Δ Score": st.column_config.TextColumn("Δ Score", width=80),
                        "Actual Label": st.column_config.TextColumn("Actual Label", width=125),
                    },
                )
                st.caption(
                    f"⚡ Live CTR scoring across all {n_samples} held-out interactions for Cold-Start User #{raw_uid} "
                    f"using full 1024D anti-hallucination Gemma 4 E2B cache | w/ apt vs. w/o apt parity: "
                    f"`max_abs_logit_diff = {max_diff:.2e}`."
                )
    elif data:
        col_inp, col_res = st.columns([1, 2])
        
        with col_inp:
            st.subheader("🎯 User Selection")
            user_idx = st.number_input("Enter User Index (0 - 6039)", min_value=0, max_value=data["n_users"]-1, value=0, step=1)
            top_k = st.slider("Number of Recommendations (Top-K)", min_value=5, max_value=20, value=10)
            
            # User metadata
            users_df = data["users_df"]
            user_meta = users_df[users_df["user_idx"] == user_idx].iloc[0]
            st.markdown(f"- **Gender:** `{user_meta['gender']}`")
            st.markdown(f"- **Age Group:** `{user_meta['age']}`")
            st.markdown(f"- **Occupation:** `{user_meta['occupation']}`")
            
            st.markdown("---")
            st.markdown("### ⚡ Inference Serving")
            compute_backend = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
            st.info(f"**Compute Backend:** `{compute_backend}`\n\n**Target Latency:** `< 25 ms` (Cached 384D Knowledge + Live MoE Adaptor)")

        with col_res:
            st.subheader(f"📊 Top-{top_k} Recommendations for User #{user_idx}")
            
            # Real-Time GPU Model Inference using best KAR-NCF Checkpoint
            model, device, ckpt_loaded = load_trained_kar_model(data["n_users"], data["n_items"])
            if not ckpt_loaded:
                st.warning(
                    "⚠️ Trained checkpoint `data/processed/best_kar_ncf.pt` was not found. "
                    "Predictions below use randomly initialized (untrained) weights — run "
                    "`python -m src.evaluation.benchmark` first to generate trained checkpoints."
                )
            u_emb_dict, i_emb_dict = load_knowledge_embeddings()
            movies_df = data["movies_df"]
            train_df = data["train_df"]
            test_df = data["test_df"]
            n_items = len(movies_df)

            # 1. Seen movies in training set (to mask already watched films)
            seen_m_indices = set(train_df[train_df["user_idx"] == user_idx]["movie_idx"])

            # 2. Prepare tensors & time live GPU catalog scoring (excluding one-time cached checkpoint load)
            if device == "cuda":
                torch.cuda.synchronize()
            t_start = time.perf_counter()

            all_item_indices = torch.arange(n_items, device=device)
            user_indices = torch.full((n_items,), user_idx, dtype=torch.long, device=device)

            # Knowledge vectors (cached in memory; fallback to zero vector if missing)
            u_vec = u_emb_dict.get(user_idx, np.zeros(384, dtype=np.float32))
            u_tensor = torch.tensor(np.tile(u_vec, (n_items, 1)), dtype=torch.float32, device=device)

            all_i_vecs = np.stack([i_emb_dict.get(m, np.zeros(384, dtype=np.float32)) for m in range(n_items)])
            i_tensor = torch.tensor(all_i_vecs, dtype=torch.float32, device=device)

            with torch.no_grad():
                preds = model(user_indices, all_item_indices, u_tensor, i_tensor).squeeze().cpu().numpy()

            # Mask out already seen training movies so we only recommend new movies
            masked_preds = preds.copy()
            for s_idx in seen_m_indices:
                masked_preds[s_idx] = -1e9

            if device == "cuda":
                torch.cuda.synchronize()
            inf_time_ms = (time.perf_counter() - t_start) * 1000.0

            # Extract Top-K items from new candidate movies (indexed safely by movie_idx)
            top_indices = np.argsort(masked_preds)[::-1][:top_k]
            movies_indexed = movies_df.set_index("movie_idx")
            top_recs = movies_indexed.loc[top_indices].reset_index()
            top_recs["Rank"] = [f"#{r}" for r in range(1, len(top_recs) + 1)]
            top_recs["Title"] = top_recs["title"]
            top_recs["Genres"] = top_recs["genres"]
            top_recs["Score"] = [f"{preds[idx]:.4f}" for idx in top_indices]
            top_recs["KAR Status"] = "🧠 Gemma + MoE 32D"

            # Check Ground Truth Hit (Positive items rated >= 4 in test set)
            user_test_pos = test_df[(test_df["user_idx"] == user_idx) & (test_df["label"] == 1)]
            user_test_all = test_df[test_df["user_idx"] == user_idx]

            if len(user_test_pos) > 0:
                target_row = user_test_pos.iloc[0]
                target_m_idx = target_row["movie_idx"]
                target_title = target_row["title"]
                target_genre = target_row["genres"]

                # Calculate real rank across all 3,883 movies
                real_rank = np.where(np.argsort(masked_preds)[::-1] == target_m_idx)[0][0] + 1

                if target_m_idx in top_indices:
                    hit_pos = list(top_indices).index(target_m_idx) + 1
                    st.success(f"🎯 **Ground Truth Hit in Top-{top_k}!** User actually watched and liked `{target_title}` (Rank #{hit_pos})")
                else:
                    st.info(f"🎯 **Ground Truth Test Target:** `{target_title}` *(Genre: {target_genre})* — Ranked at **#{real_rank}** out of {n_items:,} catalog movies.")
            elif len(user_test_all) > 0:
                st.warning(f"ℹ️ **No Positive Ground Truth Target:** User #{user_idx} has {len(user_test_all)} interactions in the test set, but all were rated $\\le 3$ stars (Negative/Neutral). Recommender benchmarks evaluate strictly against liked films (Rating $\\ge 4$).")
            else:
                st.info(f"ℹ️ User #{user_idx} has no interactions in the held-out test set.")

            st.dataframe(
                top_recs[["Rank", "Title", "Genres", "Score", "KAR Status"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank": st.column_config.TextColumn("Rank", width=55),
                    "Title": st.column_config.TextColumn("Title", width="medium"),
                    "Genres": st.column_config.TextColumn("Genres", width="small"),
                    "Score": st.column_config.TextColumn("Score", width=72),
                    "KAR Status": st.column_config.TextColumn("KAR Status", width=150),
                },
            )
            st.caption(f"⚡ Live GPU Inference across all {n_items:,} candidate movies (Train-seen items masked) completed in {inf_time_ms:.1f} ms.")

# ==========================================
# PAGE 4: DATASET & KNOWLEDGE ANALYTICS
# ==========================================
elif nav_choice == "📈 Dataset & Knowledge Analytics":
    st.title("📈 MovieLens-1M & Knowledge Representation Analytics")
    
    if data:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Rating Distribution (Binary Split)")
            train_df = data["train_df"]
            label_counts = train_df["label"].value_counts().reset_index()
            label_counts.columns = ["Label", "Count"]
            label_counts["Label"] = label_counts["Label"].map({1: "Positive (Rating 4-5)", 0: "Negative (Rating < 4)"})
            
            fig_pie = px.pie(label_counts, names="Label", values="Count", title="Train Set Interaction Labels", color_discrete_sequence=["#28A745", "#E63946"])
            st.plotly_chart(fig_pie, width="stretch")

        with col2:
            st.subheader("🎬 Top Popular Genres in MovieLens-1M")
            movies_df = data["movies_df"]
            all_genres = []
            for g in movies_df["genres"].dropna():
                all_genres.extend(g.split("|"))
            genre_df = pd.Series(all_genres).value_counts().head(10).reset_index()
            genre_df.columns = ["Genre", "Count"]
            
            fig_genre = px.bar(genre_df, x="Genre", y="Count", color="Count", title="Top 10 Genres", color_continuous_scale="Viridis")
            st.plotly_chart(fig_genre, width="stretch")

    st.markdown("---")
    st.subheader("🧠 Track B Full Anti-Hallucination Knowledge Coverage (Gemma 4 E2B vs. Official gpt-3.5-turbo)")
    kb_stats = compute_track_b_knowledge_stats()
    if kb_stats:
        g_i_mean = float(np.mean(kb_stats["item_gemma_words"]))
        o_i_mean = float(np.mean(kb_stats["item_official_words"]))
        g_u_mean = float(np.mean(kb_stats["user_gemma_words"]))
        o_u_mean = float(np.mean(kb_stats["user_official_words"]))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Item Knowledge (Anti-Hallucination)", f"{kb_stats['n_items']:,} / 3,706", delta="100% Rated Catalog")
        k2.metric("User Reasoning (Contrastive)", f"{kb_stats['n_users']:,} / 6,040", delta="95.9% Contrastive")
        k3.metric("Gemma Mean Length (Item / User)", f"{g_i_mean:.1f}w / {g_u_mean:.1f}w", delta=f"vs gpt-3.5-turbo {o_i_mean:.1f}w / {o_u_mean:.1f}w")
        k4.metric("Cold-Start Test Users", "604 Users", delta="91,127 Rows (Zero Leakage)")

        def _build_word_hist(gemma_words, official_words, title_txt):
            df_h = pd.DataFrame({
                "Words": gemma_words + official_words,
                "Source": ["Gemma 4 E2B (Proposed)"] * len(gemma_words) + ["Official gpt-3.5-turbo"] * len(official_words),
            })
            fig_h = px.histogram(
                df_h,
                x="Words",
                color="Source",
                barmode="overlay",
                opacity=0.65,
                nbins=40,
                color_discrete_map={"Gemma 4 E2B (Proposed)": "#16a34a", "Official gpt-3.5-turbo": "#3b82f6"},
                title=title_txt,
            )
            fig_h.update_layout(
                title_font_size=13.5,
                height=360,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, title=None),
            )
            return fig_h

        hk1, hk2 = st.columns(2)
        with hk1:
            st.plotly_chart(
                _build_word_hist(
                    kb_stats["item_gemma_words"],
                    kb_stats["item_official_words"],
                    f"Item Words ({kb_stats['n_items']:,}: Gemma 4 E2B vs gpt-3.5-turbo)",
                ),
                width="stretch",
            )
        with hk2:
            st.plotly_chart(
                _build_word_hist(
                    kb_stats["user_gemma_words"],
                    kb_stats["user_official_words"],
                    f"User Words ({kb_stats['n_users']:,}: Gemma 4 E2B vs gpt-3.5-turbo)",
                ),
                width="stretch",
            )

        st.caption(
            f"Gemma 4 E2B's compact anti-hallucination format ({g_i_mean:.1f}w items / {g_u_mean:.1f}w users) avoids boilerplate filler and "
            f"fits cleanly inside Laya's 1,024-token window without truncation, beating verbose `gpt-3.5-turbo` prose ({o_i_mean:.1f}w / {o_u_mean:.1f}w) across all 4 CTR backbones."
        )
    else:
        st.info("Track B `.klg` knowledge files (`data/kar_protocol/{gemma,official}_knowledge/`) not found; showing dataset analytics only.")

# ==========================================
# PAGE 5: ACADEMIC & METHODOLOGY GUIDE
# ==========================================
elif nav_choice == "📖 Academic & Methodology Guide":
    st.title("📖 Academic Reference & Methodology Guide")
    
    st.markdown(r"""
### 🏛️ Theoretical Foundation: The KAR Framework
**Reference Paper:** *Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models*  
**Authors:** Xi, Y., Liu, W., Lin, J., Cai, X., Hong, Z., Zhu, J., Chen, B., Tang, R., Zhang, W., & Yu, Y. (Huawei Noah's Ark Lab & Shanghai Jiao Tong University)  
**Venue:** 18th ACM Conference on Recommender Systems (**ACM RecSys '24**, Bari, Italy) — [ACM Digital Library](https://dl.acm.org/doi/abs/10.1145/3640457.3688104) | [arXiv:2306.10933](https://arxiv.org/abs/2306.10933)  
**Official KAR Repo & gpt-3.5-turbo Knowledge:** [GitHub — YunjiaXi/Open-World-Knowledge-Augmented-Recommendation](https://github.com/YunjiaXi/Open-World-Knowledge-Augmented-Recommendation) (official MovieLens-1M knowledge baseline) | [MindSpore Huawei Noah Mirror](https://github.com/mindspore-lab/models/tree/master/research/huawei-noah/KAR)

---

### 🧩 Core Architectural Innovations in the Proposed Dual-Track Setup

#### 1. Anti-Hallucination & Contrastive Local Knowledge Extraction (`Gemma 4 E2B`, `$0` API Cost)
- Extracts full MovieLens-1M knowledge (**3,706 items + 6,040 users**, 100% clean) using local `google/gemma-4-e2b` via LM Studio (`reasoning_effort="none"`, `temperature=0.1`).
- Anchors film factual descriptions to official catalog genres with strict anti-hallucination constraints, and instructs user prompts to explicitly contrast liked (4–5★) vs. disliked (1–3★) films (**95.9%** contrastive coverage).

#### 2. Long-Context Knowledge Encoding (`Laya / ModernBERT-large 1024D` & `all-MiniLM-L6-v2 384D`)
- Track A uses lightweight `all-MiniLM-L6-v2` ($d = 384$) for `KAR-NCF`.
- Track B uses `Laya` (`ModernBERT-large`, $d = 1024$, up to 1,024-token window) to encode complete user histories and contrastive LLM reasoning without truncation.

#### 3. Scale-Preserving Gated Bottleneck Residual HEA (`GNResHEA — Proposed`)
- Solves high-dimensional cold-user overfitting observed in unregularized linear residual shortcuts (`1024 → 32`):
""")
    st.latex(r"h_{\text{moe}} = \sum_{e=1}^{E} \alpha_e(x)\, f_e(x), \qquad \tilde{x} = \mathrm{LayerNorm}(x)")
    st.latex(r"h_{\text{res}} = W_{\text{up}}\!\Big(\mathrm{Dropout}\!\big(\mathrm{GELU}(W_{\text{down}}(\mathrm{Dropout}(\tilde{x})))\big)\Big)")
    st.latex(r"g = \sigma(W_g \tilde{x} + b_g) \odot s_{\text{res}}, \qquad \hat{r} = h_{\text{moe}} + g \odot h_{\text{res}}")
    st.markdown(r"""
- Conservatively initialized ($b_g = -2.0$, $s_{\text{res}} = 0.1$) so training begins smoothly near pure MoE and preserves backbone embedding norms.
- Outperforms official `Standard HEA` on **4/4 CTR backbones** (`DeepFM`, `DCNv2`, `AutoInt`, `DIN`) in both Test AUC and Test LogLoss, and beats `Naive Residual HEA` on **4/4 backbones in Test LogLoss and paired $t$-stat** (3/4 in Test AUC, curing Naive Residual's cold-user collapse on `DIN` from `0.7851 → 0.7907`; on `DCNv2`, Naive Residual reaches `0.7879` vs. `0.7873` AUC but with worse LogLoss `0.5480` vs. `0.5474` and lower $t = 9.84$ vs. `12.05`).

#### 4. Offline Knowledge Caching & Low-Latency Serving
- Track B (`KAR w/o apt`): pre-storing adapted 32D vectors eliminates adaptor runtime overhead (`1.22–2.19 ms` per 256-sample batch across all 4 CTR backbones, matching base model latency).
- Track A (`KAR-NCF`, live adaptor over cached 384D vectors): real-time full-catalog GPU scoring across all 3,883 movies runs in **`~4.00 ms` mean**.
""")

st.markdown("---")
st.caption("Phase 2 Knowledge-Augmented Recommender Studio | Developed by @AmirGhz-2030")
