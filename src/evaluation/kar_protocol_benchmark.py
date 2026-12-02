"""
Controlled Official-KAR-Protocol Benchmark Runner (MovieLens-1M, User-ID 90/10 Split).

Evaluates all 4 CTR backbones (DeepFM, DCNv2, AutoInt, DIN) on the exact official KAR protocol
(ACM RecSys '24, Table 1) with leak-free Validation-user checkpoint selection and single-pass untouched Test evaluation:
1. Base (No Knowledge) — verifies direct alignment with Table 1 baselines (DeepFM ~0.7814, DCNv2 ~0.7814, AutoInt ~0.7817, DIN ~0.7845)
2. + KAR (Official GPT-3.5, Standard HEA) — controlled reproduction of official KAR competitor baseline
3. + KAR (Local Gemma 4 E2B, Standard HEA) — isolates local Gemma 4 E2B vs paid GPT-3.5 under identical setup
4. + KAR (Local Gemma 4 E2B, Naive Residual HEA) — ablation illustrating unconstrained linear residual cold-user overfitting on 1024D vectors
5. + KAR (Local Gemma 4 E2B, GNResHEA — Proposed) — full modernized local KAR stack with scale-preserving gated bottleneck residual
6. RQ5 Knowledge Ablations (`None`, `Fact-only`, `Reas-only`, `Both`) on Local Gemma 4 E2B + GNResHEA
7. Two-sided paired t-test on per-sample BCE losses & RQ6 Latency (`Base`, `KAR w/ apt`, `KAR w/o apt`, batch=256).

Saves verifiable CSVs to:
- `data/processed/kar_protocol_benchmark.csv`
- `data/processed/kar_protocol_ablation.csv`
"""

import argparse
import copy
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.evaluation.ablation_and_stats import compute_paired_bce_ttest
from src.evaluation.benchmark import set_seed
from src.evaluation.metrics import calculate_auc, calculate_logloss
from src.models.kar_ctr_backbones import KARAutoInt, KARDCNv2, KARDeepFM, KARDIN


def _move_split(split_dict: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in split_dict.items()}


def _build_model(
    algo: str,
    meta: dict,
    knowledge_dim: int,
    use_residual: bool = False,
    knowledge_mode: str = "none",
    dropout: float = 0.0,
    adaptor_type: str = None,
) -> nn.Module:
    if adaptor_type is None:
        adaptor_type = "residual" if use_residual else "standard"
    kwargs = dict(
        item_num=int(meta["num_items"]),
        attr_num=int(meta["num_attrs"]),
        rating_num=int(meta["num_ratings"]),
        embed_dim=32,
        max_hist_len=int(meta["max_hist_len"]),
        knowledge_dim=knowledge_dim,
        adaptor_hidden_dim=128,
        adaptor_out_dim=32,
        num_shared_experts=2,
        num_specific_experts=5,
        dropout=dropout,
        convert_dropout=0.0,
        use_residual=(adaptor_type != "standard"),
        adaptor_type=adaptor_type,
        knowledge_mode=knowledge_mode,
        final_mlp_arch=[200, 80],
    )
    if algo == "DeepFM":
        return KARDeepFM(**kwargs)
    if algo == "DCNv2":
        return KARDCNv2(**kwargs)
    if algo == "AutoInt":
        return KARAutoInt(**kwargs)
    if algo == "DIN":
        return KARDIN(**kwargs)
    raise ValueError(f"Unsupported algo: {algo}")


def _forward_batch(
    model: nn.Module,
    split: dict[str, torch.Tensor],
    idx: torch.Tensor,
    u_mat: torch.Tensor = None,
    i_mat: torch.Tensor = None,
) -> torch.Tensor:
    u_know = u_mat[split["uid"][idx]] if (u_mat is not None and model.knowledge_mode in ("both", "reas")) else None
    i_know = i_mat[split["iid"][idx]] if (i_mat is not None and model.knowledge_mode in ("both", "fact")) else None
    return model(
        split["iid"][idx],
        split["aid"][idx],
        split["hist_iid_seq"][idx],
        split["hist_aid_seq"][idx],
        split["hist_rate_seq"][idx],
        split["hist_seq_len"][idx],
        u_know,
        i_know,
    )


def _predict_probs(
    model: nn.Module,
    split: dict[str, torch.Tensor],
    u_mat: torch.Tensor = None,
    i_mat: torch.Tensor = None,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    n = len(split["label"])
    out = []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = torch.arange(s, min(s + batch_size, n), device=split["label"].device)
            logits = _forward_batch(model, split, idx, u_mat, i_mat)
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def train_and_eval_one(
    algo: str,
    meta: dict,
    tr_split: dict[str, torch.Tensor],
    va_split: dict[str, torch.Tensor],
    te_split: dict[str, torch.Tensor],
    device: torch.device,
    u_mat: torch.Tensor = None,
    i_mat: torch.Tensor = None,
    use_residual: bool = False,
    adaptor_type: str = None,
    knowledge_mode: str = "none",
    epochs: int = 15,
    batch_size: int = 2048,
    lr: float = 5e-4,
    patience: int = 3,
    seed: int = 1234,
) -> dict:
    set_seed(seed)
    k_dim = int(u_mat.shape[1]) if u_mat is not None else 384
    model = _build_model(
        algo, meta, k_dim,
        use_residual=use_residual,
        knowledge_mode=knowledge_mode,
        adaptor_type=adaptor_type,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    n_train = len(tr_split["label"])
    steps_per_epoch = (n_train + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps_per_epoch * epochs, eta_min=1e-6
    )
    criterion = nn.BCEWithLogitsLoss()

    y_val = va_split["label"].cpu().numpy()
    y_test = te_split["label"].cpu().numpy()

    best_val_auc = 0.0
    best_epoch = 0
    best_state = None
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad()
            logits = _forward_batch(model, tr_split, idx, u_mat, i_mat)
            loss = criterion(logits, tr_split["label"][idx])
            loss.backward()
            optimizer.step()
            scheduler.step()

        va_preds = _predict_probs(model, va_split, u_mat, i_mat)
        va_auc = calculate_auc(y_val, va_preds)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    te_preds = _predict_probs(model, te_split, u_mat, i_mat)
    te_auc = calculate_auc(y_test, te_preds)
    te_ll = calculate_logloss(y_test, te_preds)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "val_auc": best_val_auc,
        "test_auc": te_auc,
        "test_logloss": te_ll,
        "test_preds": te_preds,
    }


def measure_batch_latency(
    model: nn.Module,
    te_split: dict[str, torch.Tensor],
    u_mat: torch.Tensor,
    i_mat: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
    warmup: int = 10,
    runs: int = 100,
) -> dict:
    """Measure RQ6 inference latency (batch=256) matching Table 4 of ACM RecSys '24."""
    model.eval()
    idx = torch.arange(batch_size, device=device)
    iid = te_split["iid"][idx]
    aid = te_split["aid"][idx]
    h_iid = te_split["hist_iid_seq"][idx]
    h_aid = te_split["hist_aid_seq"][idx]
    h_rate = te_split["hist_rate_seq"][idx]
    h_len = te_split["hist_seq_len"][idx]

    with torch.no_grad():
        if model.knowledge_mode == "none":
            for _ in range(warmup):
                _ = model(iid, aid, h_iid, h_aid, h_rate, h_len)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(iid, aid, h_iid, h_aid, h_rate, h_len)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            return {"w_apt_ms": float(np.mean(ts)), "wo_apt_ms": float(np.mean(ts))}

        u_k = u_mat[te_split["uid"][idx]]
        i_k = i_mat[te_split["iid"][idx]]
        # KAR w/ apt
        for _ in range(warmup):
            _ = model(iid, aid, h_iid, h_aid, h_rate, h_len, u_k, i_k)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts_apt = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(iid, aid, h_iid, h_aid, h_rate, h_len, u_k, i_k)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts_apt.append((time.perf_counter() - t0) * 1000.0)

        # KAR w/o apt (pre-stored 32D augmented vectors)
        pre_aug = model.adaptor(u_k, i_k)
        for _ in range(warmup):
            _ = model(iid, aid, h_iid, h_aid, h_rate, h_len, precomputed_aug=pre_aug)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts_no_apt = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(iid, aid, h_iid, h_aid, h_rate, h_len, precomputed_aug=pre_aug)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts_no_apt.append((time.perf_counter() - t0) * 1000.0)

        return {"w_apt_ms": float(np.mean(ts_apt)), "wo_apt_ms": float(np.mean(ts_no_apt))}


def run_suite(
    algos: list[str] = None,
    sources: list[str] = None,
    run_rq5: bool = True,
    epochs: int = 15,
    seed: int = 1234,
):
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proto_dir = os.path.join(base_dir, "data", "kar_protocol")
    proc_dir = os.path.join(proto_dir, "proc_data")
    emb_dir = os.path.join(proto_dir, "embeddings")
    out_dir = os.path.join(base_dir, "data", "processed")

    with open(os.path.join(proc_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Track B: Official KAR Protocol Benchmark (Device: {device}) ===", flush=True)
    print(
        f"Users: Train={meta['train_users']}, Val={meta['val_users']}, Test={meta['test_users']} | "
        f"Samples: Train={meta['train_samples']:,}, Val={meta['val_samples']:,}, Test={meta['test_samples']:,}",
        flush=True,
    )

    tr_split = _move_split(torch.load(os.path.join(proc_dir, "train_tensors.pt"), weights_only=True), device)
    va_split = _move_split(torch.load(os.path.join(proc_dir, "val_tensors.pt"), weights_only=True), device)
    te_split = _move_split(torch.load(os.path.join(proc_dir, "test_tensors.pt"), weights_only=True), device)
    y_test = te_split["label"].cpu().numpy().astype(np.float64)

    available_sources = {}
    for src in (sources or ["official", "gemma"]):
        u_p = os.path.join(emb_dir, f"{src}_user_mat.pt")
        i_p = os.path.join(emb_dir, f"{src}_item_mat.pt")
        if os.path.exists(u_p) and os.path.exists(i_p):
            available_sources[src] = (
                torch.load(u_p, weights_only=True).to(device),
                torch.load(i_p, weights_only=True).to(device),
            )
    print(f"Loaded knowledge sources: {list(available_sources.keys())}", flush=True)

    target_algos = algos or ["DeepFM", "DCNv2", "AutoInt", "DIN"]
    bench_rows = []
    ablation_rows = []

    for algo in target_algos:
        print(f"\n--- Backbone: {algo} ---", flush=True)
        base_res = train_and_eval_one(
            algo, meta, tr_split, va_split, te_split, device,
            adaptor_type="standard", knowledge_mode="none", epochs=epochs, seed=seed,
        )
        base_lat = measure_batch_latency(base_res["model"], te_split, None, None, device)
        print(
            f"[{algo} | Base] Ep={base_res['best_epoch']} Val={base_res['val_auc']:.4f} "
            f"Test AUC={base_res['test_auc']:.4f} LL={base_res['test_logloss']:.4f} "
            f"Lat={base_lat['wo_apt_ms']:.2f}ms",
            flush=True,
        )
        bench_rows.append({
            "Backbone": algo,
            "Knowledge_Source": "None (Base)",
            "Adaptor": "None",
            "Val_AUC": round(base_res["val_auc"], 4),
            "Test_AUC": round(base_res["test_auc"], 4),
            "Test_LogLoss": round(base_res["test_logloss"], 4),
            "Rel_AUC_Gain_Pct": 0.0,
            "Paired_t_vs_Base": 0.0,
            "Paired_p_vs_Base": 1.0,
            "Lat_w_apt_ms": round(base_lat["w_apt_ms"], 2),
            "Lat_wo_apt_ms": round(base_lat["wo_apt_ms"], 2),
        })

        for src_name, (u_mat, i_mat) in available_sources.items():
            if src_name == "official":
                src_label = "Official GPT-3.5 (KAR Baseline)"
                adaptor_plan = [("standard", "Standard HEA (Paper)")]
            else:
                src_label = "Local Gemma 4 E2B (Proposed)"
                adaptor_plan = [
                    ("standard", "Standard HEA (Paper)"),
                    ("residual", "Naive Residual HEA"),
                    ("gated_res", "GNResHEA (Proposed)"),
                ]

            std_preds = None
            gnres_row = None
            for ad_type, ad_label in adaptor_plan:
                res = train_and_eval_one(
                    algo, meta, tr_split, va_split, te_split, device,
                    u_mat=u_mat, i_mat=i_mat, adaptor_type=ad_type,
                    knowledge_mode="both", epochs=epochs, seed=seed,
                )
                tt = compute_paired_bce_ttest(y_test, base_res["test_preds"], res["test_preds"])
                lat = measure_batch_latency(res["model"], te_split, u_mat, i_mat, device)
                rel_gain = ((res["test_auc"] - base_res["test_auc"]) / base_res["test_auc"]) * 100.0
                extra_msg = ""
                if ad_type == "standard":
                    std_preds = res["test_preds"]
                elif std_preds is not None:
                    tt_cmp = compute_paired_bce_ttest(y_test, std_preds, res["test_preds"])
                    extra_msg = f" | vs StdHEA: t={tt_cmp['t_statistic']:.2f}, p={tt_cmp['p_value']:.2e}"

                print(
                    f"[{algo} | {src_label} | {ad_label}] Ep={res['best_epoch']} Val={res['val_auc']:.4f} "
                    f"Test AUC={res['test_auc']:.4f} ({rel_gain:+.2f}%) LL={res['test_logloss']:.4f} "
                    f"t={tt['t_statistic']:.2f} p={tt['p_value']:.2e} "
                    f"Lat(w/apt={lat['w_apt_ms']:.2f}ms, w/o={lat['wo_apt_ms']:.2f}ms){extra_msg}",
                    flush=True,
                )
                row_obj = {
                    "Backbone": algo,
                    "Knowledge_Source": src_label,
                    "Adaptor": ad_label,
                    "Val_AUC": round(res["val_auc"], 4),
                    "Test_AUC": round(res["test_auc"], 4),
                    "Test_LogLoss": round(res["test_logloss"], 4),
                    "Rel_AUC_Gain_Pct": round(rel_gain, 2),
                    "Paired_t_vs_Base": round(tt["t_statistic"], 2),
                    "Paired_p_vs_Base": float(f"{tt['p_value']:.2e}"),
                    "Lat_w_apt_ms": round(lat["w_apt_ms"], 2),
                    "Lat_wo_apt_ms": round(lat["wo_apt_ms"], 2),
                }
                bench_rows.append(row_obj)
                if ad_type == "gated_res":
                    gnres_row = row_obj

            if run_rq5 and src_name == "gemma" and gnres_row is not None:
                # RQ5 Knowledge Synergy Ablation on our Local Gemma 4 E2B + GNResHEA
                ablation_rows.append({
                    "Backbone": algo,
                    "Knowledge_Source": src_label,
                    "Knowledge_Mode": "None",
                    "Test_AUC": round(base_res["test_auc"], 4),
                    "Test_LogLoss": round(base_res["test_logloss"], 4),
                    "Delta_AUC_vs_None": 0.0,
                })
                for mode, mode_label in [("fact", "Fact-Only (Item)"), ("reas", "Reas-Only (User)")]:
                    ab = train_and_eval_one(
                        algo, meta, tr_split, va_split, te_split, device,
                        u_mat=u_mat, i_mat=i_mat, adaptor_type="gated_res",
                        knowledge_mode=mode, epochs=epochs, seed=seed,
                    )
                    print(
                        f"  [RQ5 {algo} | {src_label} | {mode_label}] "
                        f"Test AUC={ab['test_auc']:.4f} (d={ab['test_auc'] - base_res['test_auc']:+.4f}) "
                        f"LL={ab['test_logloss']:.4f}",
                        flush=True,
                    )
                    ablation_rows.append({
                        "Backbone": algo,
                        "Knowledge_Source": src_label,
                        "Knowledge_Mode": mode_label,
                        "Test_AUC": round(ab["test_auc"], 4),
                        "Test_LogLoss": round(ab["test_logloss"], 4),
                        "Delta_AUC_vs_None": round(ab["test_auc"] - base_res["test_auc"], 4),
                    })
                ablation_rows.append({
                    "Backbone": algo,
                    "Knowledge_Source": src_label,
                    "Knowledge_Mode": "Both (Fact + Reas)",
                    "Test_AUC": gnres_row["Test_AUC"],
                    "Test_LogLoss": gnres_row["Test_LogLoss"],
                    "Delta_AUC_vs_None": round(gnres_row["Test_AUC"] - base_res["test_auc"], 4),
                })

    bench_df = pd.DataFrame(bench_rows)
    bench_csv = os.path.join(out_dir, "kar_protocol_benchmark.csv")
    bench_df.to_csv(bench_csv, index=False)
    print("\n=== TRACK B BENCHMARK SUMMARY ===")
    print(bench_df.to_string(index=False))
    print(f"Saved: {bench_csv}")

    if ablation_rows:
        ab_df = pd.DataFrame(ablation_rows)
        ab_csv = os.path.join(out_dir, "kar_protocol_ablation.csv")
        ab_df.to_csv(ab_csv, index=False)
        print("\n=== TRACK B RQ5 ABLATION SUMMARY ===")
        print(ab_df.to_string(index=False))
        print(f"Saved: {ab_csv}")


def main():
    parser = argparse.ArgumentParser(description="Run Track B Official KAR Protocol Benchmark.")
    parser.add_argument("--algos", nargs="+", default=None, help="Backbones: DeepFM DCNv2 AutoInt DIN")
    parser.add_argument("--sources", nargs="+", default=None, help="Knowledge sources: official gemma")
    parser.add_argument("--no-rq5", action="store_true", help="Skip RQ5 Fact/Reas/Both ablations.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1234, help="Fixed random seed for deterministic reproduction.")
    args = parser.parse_args()
    run_suite(algos=args.algos, sources=args.sources, run_rq5=not args.no_rq5, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
