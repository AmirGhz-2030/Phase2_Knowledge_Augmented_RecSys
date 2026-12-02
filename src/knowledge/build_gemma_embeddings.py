"""
Build Embeddings directly from Gemma 4 E2B generated texts and fallback profiles.
"""

import os
import json
import yaml
import pandas as pd
from src.knowledge.text_encoder import TextEncoder
from src.knowledge.build_embeddings import build_item_knowledge_texts, build_user_reasoning_texts
from src.evaluation.benchmark import split_train_val_chronological


def is_clean_gemma_text(text: str) -> bool:
    """Reject empty strings or malformed CoT bullet fragments so only polished profiles are used."""
    if not text or len(text.strip()) <= 20:
        return False
    stripped = text.strip()
    lower = stripped.lower()
    if " * " in stripped or "need context" in lower or "needs context" in lower:
        return False
    if lower.startswith("thinking process") or "<think>" in lower:
        return False
    return stripped.endswith((".", "!", "?"))


def build_hybrid_gemma_embeddings(val_ratio: float = None):
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    processed_dir = os.path.join(base_dir, "data", "processed")
    knowledge_dir = os.path.join(base_dir, "data", "knowledge")
    cfg_file = os.path.join(base_dir, "configs", "kar_ml1m_config.yaml")
    os.makedirs(knowledge_dir, exist_ok=True)

    if val_ratio is None:
        val_ratio = 0.1
        if os.path.exists(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            val_ratio = float(cfg.get("dataset", {}).get("val_ratio", 0.1))

    movies_df = pd.read_csv(os.path.join(processed_dir, "movies_clean.csv"))
    full_train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    train_df, _ = split_train_val_chronological(full_train_df, val_ratio=val_ratio)

    # Load Gemma generated files
    gemma_items_path = os.path.join(knowledge_dir, "gemma_item_knowledge.json")
    gemma_users_path = os.path.join(knowledge_dir, "gemma_user_reasoning.json")

    gemma_items = {}
    if os.path.exists(gemma_items_path):
        with open(gemma_items_path, "r", encoding="utf-8") as f:
            raw_items = json.load(f)
        gemma_items = {k: v for k, v in raw_items.items() if is_clean_gemma_text(v)}

    gemma_users = {}
    if os.path.exists(gemma_users_path):
        with open(gemma_users_path, "r", encoding="utf-8") as f:
            raw_users = json.load(f)
        gemma_users = {k: v for k, v in raw_users.items() if is_clean_gemma_text(v)}

    print(
        f"Loaded {len(gemma_items)} clean Gemma film knowledge entries and "
        f"{len(gemma_users)} clean Gemma user reasoning entries "
        f"(Train-only base split: {len(train_df):,} rows, val_ratio={val_ratio})."
    )

    # Build base texts strictly from train_df (excluding Val and Test)
    base_item_texts = build_item_knowledge_texts(movies_df)
    base_user_texts = build_user_reasoning_texts(train_df)

    # Blend: Prioritize clean Gemma 4 E2B texts where available
    final_item_texts = {}
    for m_idx, text in base_item_texts.items():
        if m_idx in gemma_items:
            final_item_texts[m_idx] = f"Gemma Analysis: {gemma_items[m_idx]} | Context: {text}"
        else:
            final_item_texts[m_idx] = text

    final_user_texts = {}
    for u_idx, text in base_user_texts.items():
        if u_idx in gemma_users:
            final_user_texts[u_idx] = f"Gemma Taste Reasoning: {gemma_users[u_idx]} | Profile: {text}"
        else:
            final_user_texts[u_idx] = text

    # Encode with Sentence-Transformers on GPU
    encoder = TextEncoder(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("\nEncoding Final Blended Item Embeddings...")
    item_embs = encoder.encode_dict(final_item_texts, batch_size=128)
    encoder.save_embeddings(item_embs, os.path.join(knowledge_dir, "item_factual_embeddings.pt"))

    print("\nEncoding Final Blended User Reasoning Embeddings...")
    user_embs = encoder.encode_dict(final_user_texts, batch_size=128)
    encoder.save_embeddings(user_embs, os.path.join(knowledge_dir, "user_reasoning_embeddings.pt"))

    print("\n✅ Knowledge Embeddings successfully updated with real Gemma 4 E2B reasoning!")


if __name__ == "__main__":
    build_hybrid_gemma_embeddings()
