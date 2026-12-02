"""
Official KAR Protocol Preprocessor for MovieLens-1M (ACM RecSys '24, Sec. 5.1.1).

Faithfully reproduces the official KAR MovieLens-1M evaluation protocol:
- Ratings >= 4 -> label 1 (positive), ratings < 4 -> label 0 (negative)
- Interactions per user sorted chronologically by date (matching preprocess_ml-1m.py)
- First `begin_index[raw_uid]` interactions (30 if the user has >30 ratings else 10 — exact official KAR rule;
  `begin_index.json` used when present) are reserved strictly for LLM user-preference prompting
  and NEVER appear as CTR prediction targets (zero leakage)
- 90/10 User-ID split (5,436 train users / 604 unseen cold-start test users) with seed=1234
- Further carves 10% of train users as leak-free Validation users (4,893 train / 543 val / 604 test)
- Extracts fixed-window recent history (`max_hist_len=10` default) of
  item ID, primary genre (attribute ID), and rating for DeepFM, DCNv2, AutoInt & DIN backbones.
"""

import json
import os
import random
from datetime import date

import numpy as np
import torch


def official_kar_begin_index(n_ratings: int) -> int:
    """Return the official KAR MovieLens-1M prompt cutoff (matches begin_index.json across all 6,040 users)."""
    return 30 if n_ratings > 30 else min(10, n_ratings)


def set_seed(seed: int = 1234):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def correct_title(title: str) -> str:
    try:
        pure_title, year_part = title.strip().split("(")
    except ValueError:
        return title.strip()
    parts = pure_title.strip().split(",")
    last_word = parts[-1].strip().lower()
    if last_word in ("the", "a"):
        rest = ",".join(parts[:-1])
        return parts[-1].strip() + " " + rest + " (" + year_part
    return title.strip()


class KARProtocolPreprocessor:
    def __init__(
        self,
        raw_dir: str = None,
        protocol_dir: str = None,
        max_hist_len: int = 10,
        seed: int = 1234,
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.raw_dir = raw_dir or os.path.join(base_dir, "data", "raw", "ml-1m")
        self.protocol_dir = protocol_dir or os.path.join(base_dir, "data", "kar_protocol")
        self.official_klg_dir = os.path.join(self.protocol_dir, "official_knowledge")
        self.proc_dir = os.path.join(self.protocol_dir, "proc_data")
        self.max_hist_len = max_hist_len
        self.seed = seed
        os.makedirs(self.proc_dir, exist_ok=True)

    def _load_ratings(self) -> dict[str, list[list[int]]]:
        user_seq: dict[str, list[tuple[str, date, int]]] = {}
        with open(os.path.join(self.raw_dir, "ratings.dat"), "r", encoding="latin-1") as f:
            for line in f:
                uid, iid, rating, ts = line.strip().split("::")
                dt = date.fromtimestamp(float(ts))
                user_seq.setdefault(uid, []).append((iid, dt, int(rating)))
        out = {}
        for uid, items in user_seq.items():
            items.sort(key=lambda x: x[1])
            out[uid] = [[it[0], it[2]] for it in items]
        return out

    def _load_movies(self) -> dict[str, dict]:
        movies = {}
        with open(os.path.join(self.raw_dir, "movies.dat"), "r", encoding="latin-1") as f:
            for line in f:
                iid, title, genres = line.strip().split("::")
                cate_list = [g.split(" ")[-1] for g in genres.strip().split("|")]
                movies[iid] = {
                    "category": cate_list[0],
                    "title": correct_title(title),
                }
        return movies

    def _build_split_tensors(
        self,
        uid_list: list[int],
        seq_data: dict[int, tuple[list[int], list[int]]],
        lm_hist_idx: dict[int, int],
        item2attr: dict[int, int],
    ) -> dict[str, torch.Tensor]:
        n_samples = sum(
            max(0, len(seq_data[uid][0]) - lm_hist_idx[uid]) for uid in uid_list
        )
        L = self.max_hist_len

        uids = np.zeros(n_samples, dtype=np.int64)
        iids = np.zeros(n_samples, dtype=np.int64)
        aids = np.zeros(n_samples, dtype=np.int64)
        hist_iids = np.zeros((n_samples, L), dtype=np.int64)
        hist_aids = np.zeros((n_samples, L), dtype=np.int64)
        hist_rates = np.zeros((n_samples, L), dtype=np.int64)
        hist_lens = np.zeros(n_samples, dtype=np.int64)
        labels = np.zeros(n_samples, dtype=np.float32)

        pos = 0
        for uid in uid_list:
            start_idx = lm_hist_idx[uid]
            item_seq, rating_seq = seq_data[uid]
            seq_len = len(item_seq)
            for idx in range(start_idx, seq_len):
                target_iid = item_seq[idx]
                h_start = max(0, idx - L)
                h_items = item_seq[h_start:idx]
                h_rates = rating_seq[h_start:idx]
                h_len = len(h_items)

                uids[pos] = uid
                iids[pos] = target_iid
                aids[pos] = item2attr[target_iid]
                hist_iids[pos, :h_len] = h_items
                hist_aids[pos, :h_len] = [item2attr[x] for x in h_items]
                hist_rates[pos, :h_len] = h_rates
                hist_lens[pos] = h_len
                labels[pos] = 1.0 if rating_seq[idx] >= 4 else 0.0
                pos += 1

        return {
            "uid": torch.from_numpy(uids),
            "iid": torch.from_numpy(iids),
            "aid": torch.from_numpy(aids),
            "hist_iid_seq": torch.from_numpy(hist_iids),
            "hist_aid_seq": torch.from_numpy(hist_aids),
            "hist_rate_seq": torch.from_numpy(hist_rates),
            "hist_seq_len": torch.from_numpy(hist_lens),
            "label": torch.from_numpy(labels),
        }

    def process(self, train_ratio: float = 0.9, val_user_ratio: float = 0.1) -> dict:
        set_seed(self.seed)
        user_items_raw = self._load_ratings()
        movies_raw = self._load_movies()

        # Load official begin_index.json if present to guarantee zero leakage vs official prompts
        begin_idx_path = os.path.join(self.official_klg_dir, "begin_index.json")
        official_begin_idx = {}
        if os.path.exists(begin_idx_path):
            with open(begin_idx_path, "r", encoding="utf-8") as f:
                official_begin_idx = json.load(f)

        # Match official KAR id_map ordering (seed=1234)
        raw_user_list = list(user_items_raw.keys())
        random.shuffle(raw_user_list)

        user2id: dict[str, int] = {}
        id2user: dict[int, str] = {}
        item2id: dict[str, int] = {}
        id2item: dict[int, str] = {}

        seq_data: dict[int, tuple[list[int], list[int]]] = {}
        lm_hist_idx: dict[int, int] = {}
        u_counter = 1
        i_counter = 1

        for raw_u in raw_user_list:
            user2id[raw_u] = u_counter
            id2user[u_counter] = raw_u
            uid = u_counter
            u_counter += 1

            iids, ratings = [], []
            for raw_i, rating in user_items_raw[raw_u]:
                if raw_i not in movies_raw:
                    continue
                if raw_i not in item2id:
                    item2id[raw_i] = i_counter
                    id2item[i_counter] = raw_i
                    i_counter += 1
                iids.append(item2id[raw_i])
                ratings.append(rating)

            seq_data[uid] = (iids, ratings)
            if raw_u in official_begin_idx:
                lm_hist_idx[uid] = int(official_begin_idx[raw_u])
            else:
                lm_hist_idx[uid] = official_kar_begin_index(len(iids))

        # Map primary genre attribute IDs (1-indexed; 0 reserved for padding)
        attr2id: dict[str, int] = {}
        item2attr: dict[int, int] = {}
        attr_counter = 1
        for raw_i, iid in item2id.items():
            cate = movies_raw[raw_i]["category"]
            if cate not in attr2id:
                attr2id[cate] = attr_counter
                attr_counter += 1
            item2attr[iid] = attr2id[cate]

        # Official User-ID 90/10 split (seed=1234, exact shuffle order)
        user_ids = list(seq_data.keys())
        random.shuffle(user_ids)
        n_train_total = int(len(user_ids) * train_ratio)
        train_all_users = user_ids[:n_train_total]
        test_users = user_ids[n_train_total:]

        # Carve leak-free Validation users from train_all_users
        n_val_users = int(len(train_all_users) * val_user_ratio) if val_user_ratio > 0 else 0
        if n_val_users > 0:
            train_sub_users = train_all_users[:-n_val_users]
            val_users = train_all_users[-n_val_users:]
        else:
            train_sub_users = train_all_users
            val_users = []

        train_tensors = self._build_split_tensors(train_sub_users, seq_data, lm_hist_idx, item2attr)
        val_tensors = self._build_split_tensors(val_users, seq_data, lm_hist_idx, item2attr)
        test_tensors = self._build_split_tensors(test_users, seq_data, lm_hist_idx, item2attr)

        meta = {
            "num_users": len(user2id),
            "num_items": len(item2id),
            "num_attrs": len(attr2id),
            "num_ratings": 5,
            "max_hist_len": self.max_hist_len,
            "seed": self.seed,
            "train_users": len(train_sub_users),
            "val_users": len(val_users),
            "test_users": len(test_users),
            "train_samples": int(len(train_tensors["label"])),
            "val_samples": int(len(val_tensors["label"])),
            "test_samples": int(len(test_tensors["label"])),
            "pos_ratio_train": float(train_tensors["label"].mean().item()),
            "pos_ratio_val": float(val_tensors["label"].mean().item()) if len(val_tensors["label"]) else 0.0,
            "pos_ratio_test": float(test_tensors["label"].mean().item()),
            "id2user": {str(k): v for k, v in id2user.items()},
            "id2item": {str(k): v for k, v in id2item.items()},
            "user2id": user2id,
            "item2id": item2id,
            "used_official_begin_index": bool(official_begin_idx),
        }

        torch.save(train_tensors, os.path.join(self.proc_dir, "train_tensors.pt"))
        torch.save(val_tensors, os.path.join(self.proc_dir, "val_tensors.pt"))
        torch.save(test_tensors, os.path.join(self.proc_dir, "test_tensors.pt"))
        with open(os.path.join(self.proc_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return meta


if __name__ == "__main__":
    pre = KARProtocolPreprocessor()
    meta = pre.process()
    print("Official KAR Protocol Preprocessing Complete!")
    for k in [
        "num_users", "num_items", "num_attrs", "max_hist_len",
        "train_users", "val_users", "test_users",
        "train_samples", "val_samples", "test_samples",
        "pos_ratio_train", "pos_ratio_val", "pos_ratio_test",
        "used_official_begin_index",
    ]:
        print(f"  {k}: {meta[k]}")
