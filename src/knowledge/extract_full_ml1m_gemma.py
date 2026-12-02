"""
Resumable Full MovieLens-1M Knowledge Extractor using Local Gemma 4 E2B (LM Studio).

Uses the exact factorization prompts from the official KAR MovieLens-1M dataset
(`data/kar_protocol/official_knowledge/{item.klg, user.klg}`) when present, or
automatically synthesizes identical leak-free factorization prompts directly from
raw MovieLens-1M (`data/raw/ml-1m/{movies.dat, users.dat, ratings.dat}`) for 100%
standalone reproducibility, enhanced with small-LLM anti-hallucination & contrastive
grounding optimizations:
1. Item Factual Prompt (`ITEM_SYSTEM_PROMPT`):
   - Anchors Gemma 4 E2B to ground-truth catalog genres from `movies.dat` (public metadata, zero leakage).
   - Enforces a strict anti-hallucination rule (never guess uncertain director/cast names) and bans
     repetitive boilerplate clichés.
2. User Preference Prompt (`USER_SYSTEM_PROMPT`):
   - Instructs Gemma 4 E2B to explicitly contrast high-rated films (4-5 stars) against low-rated
     films (1-3 stars) from the user's pre-`begin_index` viewing history, maximizing CTR signal.
3. Quality & Speed Engineering (LM Studio Server):
   - Tested with `google/gemma-4-e2b` (`gemma-4-E2B-it-Q8_0.gguf`, 100% GPU offload, context >= 4096,
     concurrent predictions >= 8 to match `--workers 8`).
   - `reasoning_effort="none"` + `temperature=0.1` + `max_tokens=180` -> clean single-paragraph prose.
   - Automatic post-cleaning (strips markdown asterisks/whitespace) and completeness validation.
   - Atomic JSON checkpointing every 100 entries (100% resumable).
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import requests

from src.data.kar_protocol_preprocessor import official_kar_begin_index


ML1M_AGE_MAP = {
    "1": "under 18",
    "18": "18-24",
    "25": "25-34",
    "35": "35-44",
    "45": "45-49",
    "50": "50-55",
    "56": "56+",
}

ML1M_OCCUPATION_MAP = {
    "0": "in an unknown occupation",
    "1": "an academic/educator",
    "2": "an artist",
    "3": "a clerical/admin worker",
    "4": "a college/grad student",
    "5": "in customer service",
    "6": "a doctor/health care worker",
    "7": "an executive/managerial",
    "8": "a farmer",
    "9": "a homemaker",
    "10": "a K-12 student",
    "11": "a lawyer",
    "12": "a programmer",
    "13": "retired",
    "14": "in sales/marketing",
    "15": "a scientist",
    "16": "self-employed",
    "17": "a technician/engineer",
    "18": "a tradesman/craftsman",
    "19": "unemployed",
    "20": "a writer",
}


ITEM_SYSTEM_PROMPT = (
    "You are a precise film encyclopedia for a movie recommendation system. "
    "Write a single concise, information-dense paragraph (3-4 sentences, 80-120 words) "
    "with no bullet points, headings, or markdown asterisks. "
    "Ground your description strictly in the given movie title, release year, and official genres. "
    "Cover the core premise/themes, tone/mood, audience appeal, and era/style. "
    "CRITICAL: Only name a director, actor, or award if you are 100% certain it is factually correct; "
    "if unsure, omit names rather than guessing. "
    "Never use generic filler clichés like 'not a major critical darling' or 'solid production quality'."
)

USER_SYSTEM_PROMPT = (
    "You are an expert user preference analyst for a movie recommendation system. "
    "Write a single concise, information-dense paragraph (3-4 sentences, 90-130 words) "
    "with no bullet points, headings, or markdown asterisks. "
    "Infer the user's implicit taste from their demographics and rated movie history across genres, "
    "eras, themes, pacing, and emotional tone. "
    "CRITICAL: Explicitly contrast what the user strongly likes (4-5 star ratings) against what they "
    "rate lower or dislike (1-3 star ratings), citing only movie titles present in their history. "
    "Never invent titles not in the history and avoid vague filler."
)


def _atomic_save_json(data: dict, path: str):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_path, path)


def _load_movie_genres(raw_dir: str) -> dict[str, str]:
    genres_map = {}
    movies_dat = os.path.join(raw_dir, "movies.dat")
    if os.path.exists(movies_dat):
        with open(movies_dat, "r", encoding="latin-1") as f:
            for line in f:
                parts = line.strip().split("::")
                if len(parts) >= 3:
                    genres_map[parts[0]] = parts[2].replace("|", ", ")
    return genres_map


def build_standalone_item_prompts(raw_dir: str) -> dict[str, dict]:
    """Synthesize KAR item factorization prompts directly from raw MovieLens-1M movies.dat."""
    movies_dat = os.path.join(raw_dir, "movies.dat")
    if not os.path.exists(movies_dat):
        raise FileNotFoundError(
            f"Neither official_knowledge/item.klg nor raw movies.dat found at {movies_dat}."
        )
    prompts = {}
    with open(movies_dat, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 3:
                mid, title = parts[0], parts[1].strip()
                prompts[mid] = {
                    "prompt": (
                        f"Introduce movie {title} and describe its attributes "
                        "(including but not limited to genre, director/actors, country, "
                        "character, plot/theme, mood/tone, critical acclaim/award, "
                        "production quality, and soundtrack)."
                    )
                }
    return prompts


def build_standalone_user_prompts(
    raw_dir: str,
    begin_index_path: str = None,
) -> dict[str, dict]:
    """
    Synthesize leak-free KAR user factorization prompts directly from raw MovieLens-1M
    (`users.dat`, `movies.dat`, `ratings.dat`) using `begin_index.json` when present or
    the identical `official_kar_begin_index(len(items))` cutoff (30 if >30 ratings else 10).
    """
    movies_dat = os.path.join(raw_dir, "movies.dat")
    users_dat = os.path.join(raw_dir, "users.dat")
    ratings_dat = os.path.join(raw_dir, "ratings.dat")
    for p in (movies_dat, users_dat, ratings_dat):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Neither official_knowledge/user.klg nor raw MovieLens-1M file found at {p}."
            )

    titles = {}
    with open(movies_dat, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 2:
                titles[parts[0]] = parts[1].strip()

    user_meta = {}
    with open(users_dat, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 4:
                uid, gender, age, occ = parts[0], parts[1], parts[2], parts[3]
                user_meta[uid] = (
                    "female" if gender == "F" else "male",
                    ML1M_AGE_MAP.get(age, age),
                    ML1M_OCCUPATION_MAP.get(occ, "in an unknown occupation"),
                )

    official_begin_idx = {}
    if begin_index_path and os.path.exists(begin_index_path):
        with open(begin_index_path, "r", encoding="utf-8") as f:
            official_begin_idx = json.load(f)

    user_seq: dict[str, list[tuple[str, date, int]]] = {}
    with open(ratings_dat, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 4:
                uid, iid, rating, ts = parts[0], parts[1], int(parts[2]), float(parts[3])
                if iid in titles:
                    user_seq.setdefault(uid, []).append((iid, date.fromtimestamp(ts), rating))

    prompts = {}
    for uid, items in user_seq.items():
        items.sort(key=lambda x: x[1])
        cutoff = (
            int(official_begin_idx[uid])
            if uid in official_begin_idx
            else official_kar_begin_index(len(items))
        )
        hist_entries = [
            f"{titles[iid]}, {rating} stars" for iid, _, rating in items[:cutoff]
        ]
        gender_str, age_str, occ_phrase = user_meta.get(
            uid, ("male", "25-34", "in an unknown occupation")
        )
        history_str = "; ".join(hist_entries)
        prompts[uid] = {
            "prompt": (
                f"Given a {gender_str} user who is aged {age_str} and {occ_phrase}, "
                f"this user's movie viewing history over time is listed below. "
                f"{history_str}; Analyze user's preferences on movies "
                "(consider factors like genre, director/actors, time period/country, "
                "character, plot/theme, mood/tone, critical acclaim/award, production "
                "quality, and soundtrack). Provide clear explanations based on relevant "
                "details from the user's movie viewing history and other pertinent factors."
            )
        }
    return prompts


def _clean_response(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("**", "").replace("*", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned[-1] not in ".!?\"')":
        m = re.match(r"^(.*[.!?])[^.!?]*$", cleaned)
        if m and len(m.group(1)) >= 80:
            cleaned = m.group(1).strip()
    return cleaned


def query_gemma_direct(
    user_prompt: str,
    system_prompt: str,
    api_base: str = "http://localhost:1234/v1",
    model_name: str = "google/gemma-4-e2b",
    max_tokens: int = 180,
    retries: int = 2,
) -> str:
    url = f"{api_base.rstrip('/')}/chat/completions"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=90)
            if resp.status_code == 200:
                msg = resp.json()["choices"][0]["message"]
                cleaned = _clean_response(msg.get("content") or "")
                if len(cleaned) >= 60 and cleaned[-1] in ".!?\"')":
                    return cleaned
        except Exception:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return ""


def extract_collection(
    src_path: str,
    dst_path: str,
    label: str,
    system_prompt: str,
    allowed_keys: set[str] = None,
    genres_map: dict[str, str] = None,
    prompt_records: dict[str, dict] = None,
    api_base: str = "http://localhost:1234/v1",
    model_name: str = "google/gemma-4-e2b",
    workers: int = 8,
    max_tokens: int = 180,
    save_every: int = 100,
    limit: int = None,
):
    if prompt_records is not None:
        official_data = prompt_records
    elif src_path and os.path.exists(src_path):
        with open(src_path, "r", encoding="utf-8") as f:
            official_data = json.load(f)
    else:
        raise FileNotFoundError(
            f"Prompt source file not found: {src_path}. Provide raw MovieLens-1M files or official_knowledge/*.klg."
        )

    existing = {}
    if os.path.exists(dst_path):
        with open(dst_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    keys = [k for k in official_data.keys() if (allowed_keys is None or k in allowed_keys)]
    if limit is not None:
        keys = keys[:limit]

    todo = []
    for k in keys:
        cur = existing.get(k, {}).get("ans", "")
        if len(cur) < 60 or cur[-1] not in ".!?\"')":
            raw_prompt = official_data[k]["prompt"]
            if genres_map is not None and k in genres_map:
                enriched_prompt = f"{raw_prompt}\nOfficial MovieLens Genres: {genres_map[k]}."
            else:
                enriched_prompt = raw_prompt
            todo.append((k, raw_prompt, enriched_prompt))

    total = len(keys)
    done_init = total - len(todo)
    print(f"[{label}] Total={total}, already_done={done_init}, remaining={len(todo)}, workers={workers}", flush=True)
    if not todo:
        return existing

    t0 = time.time()
    completed_now = 0
    failed_now = 0

    def _work(item):
        k, raw_prompt, enriched_prompt = item
        ans = query_gemma_direct(
            enriched_prompt,
            system_prompt=system_prompt,
            api_base=api_base,
            model_name=model_name,
            max_tokens=max_tokens,
        )
        return k, raw_prompt, ans

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_work, item) for item in todo]
        for fut in as_completed(futures):
            k, raw_prompt, ans = fut.result()
            completed_now += 1
            if ans:
                existing[k] = {"prompt": raw_prompt, "ans": ans}
            else:
                failed_now += 1

            if completed_now % save_every == 0 or completed_now == len(todo):
                _atomic_save_json(existing, dst_path)
                elapsed = time.time() - t0
                rate = completed_now / max(elapsed, 1e-6)
                rem_min = (len(todo) - completed_now) / max(rate, 1e-6) / 60.0
                print(
                    f"[{label}] {done_init + completed_now}/{total} "
                    f"({100.0 * (done_init + completed_now) / total:.1f}%) | "
                    f"{rate:.2f} it/s | failed={failed_now} | ETA={rem_min:.1f} min",
                    flush=True,
                )

    return existing


def main():
    parser = argparse.ArgumentParser(description="Extract full ML-1M KAR knowledge with local Gemma 4 E2B.")
    parser.add_argument("--part", choices=["items", "users", "all"], default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--api-base", type=str, default="http://localhost:1234/v1")
    parser.add_argument("--model", type=str, default="google/gemma-4-e2b")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing.")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, "data", "raw", "ml-1m")
    proto_dir = os.path.join(base_dir, "data", "kar_protocol")
    off_dir = os.path.join(proto_dir, "official_knowledge")
    gem_dir = os.path.join(proto_dir, "gemma_knowledge")
    meta_path = os.path.join(proto_dir, "proc_data", "meta.json")
    os.makedirs(gem_dir, exist_ok=True)

    allowed_items = None
    allowed_users = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        allowed_items = set(str(k) for k in meta["item2id"].keys())
        allowed_users = set(str(k) for k in meta["user2id"].keys())

    genres_map = _load_movie_genres(raw_dir)
    begin_index_path = os.path.join(off_dir, "begin_index.json")

    if args.part in ("items", "all"):
        off_item_path = os.path.join(off_dir, "item.klg")
        item_prompts = None
        if not os.path.exists(off_item_path):
            print("[Gemma-Items] official_knowledge/item.klg not found -> synthesizing standalone prompts from data/raw/ml-1m/movies.dat", flush=True)
            item_prompts = build_standalone_item_prompts(raw_dir)
        extract_collection(
            off_item_path,
            os.path.join(gem_dir, "item.klg"),
            label="Gemma-Items",
            system_prompt=ITEM_SYSTEM_PROMPT,
            allowed_keys=allowed_items,
            genres_map=genres_map,
            prompt_records=item_prompts,
            api_base=args.api_base,
            model_name=args.model,
            workers=args.workers,
            max_tokens=args.max_tokens,
            limit=args.limit,
        )
    if args.part in ("users", "all"):
        off_user_path = os.path.join(off_dir, "user.klg")
        user_prompts = None
        if not os.path.exists(off_user_path):
            print("[Gemma-Users] official_knowledge/user.klg not found -> synthesizing standalone leak-free prompts from data/raw/ml-1m/", flush=True)
            user_prompts = build_standalone_user_prompts(raw_dir, begin_index_path=begin_index_path)
        extract_collection(
            off_user_path,
            os.path.join(gem_dir, "user.klg"),
            label="Gemma-Users",
            system_prompt=USER_SYSTEM_PROMPT,
            allowed_keys=allowed_users,
            genres_map=None,
            prompt_records=user_prompts,
            api_base=args.api_base,
            model_name=args.model,
            workers=args.workers,
            max_tokens=args.max_tokens,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
