"""
Encode KAR-Protocol Knowledge Files (`user.klg`, `item.klg`) into Dense Lookup Matrices.

Supports encoding any knowledge source (`official` GPT-3.5 or `gemma` local Gemma 4 E2B)
with a shared text encoder so LLM-vs-LLM and adaptor comparisons remain strictly controlled.

Default encoder (`--encoder laya`): local `Laya` (`ModernBERT-large`, 1024D, L2-normalized,
1,024-token context window loaded from `models/laya/`). Also supports `--encoder minilm`
(`sentence-transformers/all-MiniLM-L6-v2`, 384D, 256 tokens, auto-downloaded on first run).

Matches the exact official KAR `lm_encoding.py` input format: user entries combine
`pure_hist + ". " + ans` and item entries encode `ans`, saving dense lookup matrices
`(num_entities + 1, emb_dim)` to `data/kar_protocol/embeddings/`.
"""

import argparse
import json
import os
import numpy as np
import torch

from src.knowledge.text_encoder import TextEncoder


def _encode_laya_avg(
    texts: list[str],
    laya_dir: str,
    batch_size: int = 16,
    max_length: int = 1024,
    normalize: bool = True,
) -> np.ndarray:
    """Encode texts using local Laya ModernBERT-large backbone (1024D, up to 8192 tokens)."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(os.path.join(laya_dir, "encoder"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(laya_dir, "tokenizer"), local_files_only=True)
    model = AutoModel.from_config(config)

    raw_sd = load_file(os.path.join(laya_dir, "model.safetensors"))
    enc_sd = {k[len("encoder."):]: v for k, v in raw_sd.items() if k.startswith("encoder.")}
    missing, unexpected = model.load_state_dict(enc_sd, strict=False)
    print(f"[laya] Loaded ModernBERT-large encoder from {laya_dir} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    model = model.to(device)
    if device.type == "cuda":
        model = model.to(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model.eval()

    out_chunks = []
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            outputs = model(**enc)
            last_hidden = outputs.last_hidden_state.float()
            pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            if normalize:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            out_chunks.append(pooled.cpu().numpy())
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


def encode_source(
    source_name: str,
    encoder_type: str = "laya",
    batch_size: int = 64,
) -> tuple[str, str]:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proto_dir = os.path.join(base_dir, "data", "kar_protocol")
    proc_dir = os.path.join(proto_dir, "proc_data")
    meta_path = os.path.join(proc_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError("Run `python -m src.data.kar_protocol_preprocessor` first.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if source_name == "official":
        klg_dir = os.path.join(proto_dir, "official_knowledge")
    elif source_name == "gemma":
        klg_dir = os.path.join(proto_dir, "gemma_knowledge")
    else:
        raise ValueError(f"Unknown source_name: {source_name!r} (expected 'official' or 'gemma')")

    user_klg_path = os.path.join(klg_dir, "user.klg")
    item_klg_path = os.path.join(klg_dir, "item.klg")
    if not (os.path.exists(user_klg_path) and os.path.exists(item_klg_path)):
        raise FileNotFoundError(f"Missing user.klg or item.klg in {klg_dir}")

    with open(user_klg_path, "r", encoding="utf-8") as f:
        user_klg = json.load(f)
    with open(item_klg_path, "r", encoding="utf-8") as f:
        item_klg = json.load(f)

    user2id: dict[str, int] = meta["user2id"]
    item2id: dict[str, int] = meta["item2id"]
    num_users = int(meta["num_users"])
    num_items = int(meta["num_items"])

    # Match exact official KAR lm_encoding.py format: pure_hist + '. ' + ans (user), ans (item)
    u_ids, u_texts_list = [], []
    for raw_u, uid in user2id.items():
        entry = user_klg.get(str(raw_u))
        if isinstance(entry, dict):
            prompt = (entry.get("prompt") or "").strip()
            ans = (entry.get("ans") or "").strip()
            pure_hist = prompt[::-1].split(";", 1)[-1][::-1] if ";" in prompt else ""
            combined = f"{pure_hist}. {ans}".strip(". ") if pure_hist else ans
        else:
            combined = str(entry or "").strip()
        if combined:
            u_ids.append(int(uid))
            u_texts_list.append(combined)

    i_ids, i_texts_list = [], []
    for raw_i, iid in item2id.items():
        entry = item_klg.get(str(raw_i))
        ans = (entry.get("ans") or "").strip() if isinstance(entry, dict) else str(entry or "").strip()
        if ans:
            i_ids.append(int(iid))
            i_texts_list.append(ans)

    print(
        f"[{source_name} | {encoder_type}] Matched {len(u_ids)}/{num_users} users "
        f"and {len(i_ids)}/{num_items} items.",
        flush=True,
    )

    if encoder_type == "laya":
        laya_dir = os.path.join(base_dir, "models", "laya")
        u_arr = _encode_laya_avg(u_texts_list, laya_dir, batch_size=min(batch_size, 16), max_length=1024, normalize=True)
        i_arr = _encode_laya_avg(i_texts_list, laya_dir, batch_size=min(batch_size, 16), max_length=1024, normalize=True)
    elif encoder_type == "minilm":
        encoder = TextEncoder(model_name="sentence-transformers/all-MiniLM-L6-v2")
        u_d = encoder.encode_dict({str(k): v for k, v in zip(u_ids, u_texts_list)}, batch_size=128)
        i_d = encoder.encode_dict({str(k): v for k, v in zip(i_ids, i_texts_list)}, batch_size=128)
        u_arr = np.stack([u_d[k] for k in u_ids]).astype(np.float32)
        i_arr = np.stack([i_d[k] for k in i_ids]).astype(np.float32)
    else:
        raise ValueError(f"Unsupported encoder_type: {encoder_type}")

    emb_dim = int(u_arr.shape[1])
    u_mat = torch.zeros((num_users + 1, emb_dim), dtype=torch.float32)
    for idx, uid in enumerate(u_ids):
        u_mat[uid] = torch.from_numpy(u_arr[idx])

    i_mat = torch.zeros((num_items + 1, emb_dim), dtype=torch.float32)
    for idx, iid in enumerate(i_ids):
        i_mat[iid] = torch.from_numpy(i_arr[idx])

    out_dir = os.path.join(proto_dir, "embeddings")
    os.makedirs(out_dir, exist_ok=True)
    u_out = os.path.join(out_dir, f"{source_name}_user_mat.pt")
    i_out = os.path.join(out_dir, f"{source_name}_item_mat.pt")
    torch.save(u_mat, u_out)
    torch.save(i_mat, i_out)
    print(f"[{source_name}] Saved matrices: {u_out} {tuple(u_mat.shape)}, {i_out} {tuple(i_mat.shape)}", flush=True)
    return u_out, i_out


def main():
    parser = argparse.ArgumentParser(description="Encode KAR-protocol user.klg & item.klg.")
    parser.add_argument("--source", choices=["official", "gemma", "all"], default="official")
    parser.add_argument("--encoder", choices=["laya", "minilm"], default="laya")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    sources = ["official", "gemma"] if args.source == "all" else [args.source]
    for src in sources:
        encode_source(src, encoder_type=args.encoder, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
