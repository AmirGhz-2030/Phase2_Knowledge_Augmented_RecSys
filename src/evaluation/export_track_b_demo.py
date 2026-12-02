"""
Export trained Track B DIN checkpoints (`Base DIN` and `DIN + Gemma 4 E2B + GNResHEA`)
for live Cold-Start Test inference in the Streamlit dashboard.

Uses the exact split tensors, hyper-parameters (`lr=5e-4`, `batch_size=2048`, `seed=1234`),
and `train_and_eval_one` loop from `src.evaluation.kar_protocol_benchmark` without
modifying any CSV files in `data/processed/`.
"""

import argparse
import json
import os
import torch

from src.evaluation.kar_protocol_benchmark import _move_split, train_and_eval_one


def export_track_b_din_checkpoints(
    epochs: int = 15,
    patience: int = 3,
    seed: int = 1234,
    out_dir: str = None,
) -> dict:
    """Train and save Base DIN and DIN + Gemma 4 E2B + GNResHEA state dicts."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proto_dir = os.path.join(base_dir, "data", "kar_protocol")
    proc_dir = os.path.join(proto_dir, "proc_data")
    emb_dir = os.path.join(proto_dir, "embeddings")
    target_dir = out_dir or os.path.join(base_dir, "data", "processed")
    os.makedirs(target_dir, exist_ok=True)

    with open(os.path.join(proc_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exporting Track B DIN Demo Checkpoints (Device: {device}) ===", flush=True)

    tr_split = _move_split(torch.load(os.path.join(proc_dir, "train_tensors.pt"), weights_only=True), device)
    va_split = _move_split(torch.load(os.path.join(proc_dir, "val_tensors.pt"), weights_only=True), device)
    te_split = _move_split(torch.load(os.path.join(proc_dir, "test_tensors.pt"), weights_only=True), device)

    u_mat = torch.load(os.path.join(emb_dir, "gemma_user_mat.pt"), weights_only=True).to(device)
    i_mat = torch.load(os.path.join(emb_dir, "gemma_item_mat.pt"), weights_only=True).to(device)

    base_res = train_and_eval_one(
        "DIN",
        meta,
        tr_split,
        va_split,
        te_split,
        device,
        adaptor_type="standard",
        knowledge_mode="none",
        epochs=epochs,
        batch_size=2048,
        lr=5e-4,
        patience=patience,
        seed=seed,
    )
    base_path = os.path.join(target_dir, "best_base_din.pt")
    torch.save({k: v.cpu() for k, v in base_res["model"].state_dict().items()}, base_path)
    print(
        f"[DIN | Base] Ep={base_res['best_epoch']} Val={base_res['val_auc']:.4f} "
        f"Test AUC={base_res['test_auc']:.4f} LL={base_res['test_logloss']:.4f} -> {base_path}",
        flush=True,
    )

    kar_res = train_and_eval_one(
        "DIN",
        meta,
        tr_split,
        va_split,
        te_split,
        device,
        u_mat=u_mat,
        i_mat=i_mat,
        adaptor_type="gated_res",
        knowledge_mode="both",
        epochs=epochs,
        batch_size=2048,
        lr=5e-4,
        patience=patience,
        seed=seed,
    )
    kar_path = os.path.join(target_dir, "best_kar_din_gnreshea.pt")
    torch.save({k: v.cpu() for k, v in kar_res["model"].state_dict().items()}, kar_path)
    print(
        f"[DIN | Gemma 4 E2B | GNResHEA] Ep={kar_res['best_epoch']} Val={kar_res['val_auc']:.4f} "
        f"Test AUC={kar_res['test_auc']:.4f} LL={kar_res['test_logloss']:.4f} -> {kar_path}",
        flush=True,
    )

    if kar_res["test_auc"] <= base_res["test_auc"] or kar_res["test_logloss"] >= base_res["test_logloss"]:
        raise RuntimeError(
            "Reproduced GNResHEA did not outperform Base DIN on both Test AUC and Test LogLoss."
        )

    return {"base": base_res, "gnreshea": kar_res, "base_path": base_path, "kar_path": kar_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Track B DIN checkpoints for Streamlit demo.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()
    export_track_b_din_checkpoints(
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        out_dir=args.out_dir,
    )
