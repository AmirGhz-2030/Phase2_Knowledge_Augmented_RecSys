"""
Integration and unit tests for KAR Adaptor, Base/KAR Models, Dataset, and Evaluation Metrics.
"""

import numpy as np
import pandas as pd
import torch
from src.models.adaptor import HybridExpertAdaptor
from src.models.kar_ncf import KARNCF
from src.models.kar_ctr_backbones import FlexibleHEA, KARAutoInt, KARDCNv2, KARDeepFM, KARDIN
from src.data.dataset import KARDataset
from src.evaluation.metrics import (
    calculate_auc,
    calculate_logloss,
    calculate_hr_at_k,
    calculate_ndcg_at_k,
    calculate_mrr_at_k
)
from unittest.mock import patch, MagicMock
from src.knowledge.text_encoder import TextEncoder
from src.knowledge.production_gemma_pipeline import query_gemma_clean
from src.knowledge.build_gemma_embeddings import is_clean_gemma_text
from src.data.kar_protocol_preprocessor import official_kar_begin_index
from src.knowledge.extract_full_ml1m_gemma import (
    _clean_response,
    build_standalone_item_prompts,
    build_standalone_user_prompts,
)
from src.evaluation.benchmark import split_train_val_chronological, build_knowledge_matrix
from src.evaluation.ablation_and_stats import (
    compute_paired_bce_ttest,
    shuffle_knowledge_dict,
    make_matched_noise_embeddings,
)


def test_hybrid_expert_adaptor():
    batch_size = 8
    input_dim = 384
    output_dim = 32

    adaptor = HybridExpertAdaptor(
        input_dim=input_dim,
        output_dim=output_dim,
        num_shared_experts=3,
        num_dedicated_experts=3
    )

    dummy_user_know = torch.randn(batch_size, input_dim)
    dummy_item_know = torch.randn(batch_size, input_dim)

    aug_u = adaptor.forward_user(dummy_user_know)
    aug_i = adaptor.forward_item(dummy_item_know)

    assert aug_u.shape == (batch_size, output_dim), f"Expected {(batch_size, output_dim)}, got {aug_u.shape}"
    assert aug_i.shape == (batch_size, output_dim), f"Expected {(batch_size, output_dim)}, got {aug_i.shape}"


def test_kar_ncf_forward():
    batch_size = 16
    num_users = 100
    num_items = 200
    knowledge_dim = 384

    model = KARNCF(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=32,
        knowledge_dim=knowledge_dim,
        adaptor_out_dim=32,
        use_knowledge=True
    )

    user_ids = torch.randint(0, num_users, (batch_size,))
    item_ids = torch.randint(0, num_items, (batch_size,))
    user_know = torch.randn(batch_size, knowledge_dim)
    item_know = torch.randn(batch_size, knowledge_dim)

    output = model(user_ids, item_ids, user_know, item_know)

    assert output.shape == (batch_size,), f"Expected {(batch_size,)}, got {output.shape}"
    assert torch.all((output >= 0.0) & (output <= 1.0)), "Probabilities must be in [0, 1]"


def test_base_ncf_forward():
    batch_size = 16
    num_users = 100
    num_items = 200

    model = KARNCF(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=32,
        use_knowledge=False
    )

    user_ids = torch.randint(0, num_users, (batch_size,))
    item_ids = torch.randint(0, num_items, (batch_size,))

    output = model(user_ids, item_ids)

    assert output.shape == (batch_size,), f"Expected {(batch_size,)}, got {output.shape}"
    assert torch.all((output >= 0.0) & (output <= 1.0)), "Probabilities must be in [0, 1]"


def test_kar_dataset_and_fallback():
    df = pd.DataFrame({
        "user_idx": [0, 1, 2],
        "movie_idx": [10, 20, 30],
        "label": [1.0, 0.0, 1.0]
    })
    user_dict = {0: np.ones(384, dtype=np.float32)}
    item_dict = {10: np.full(384, 0.5, dtype=np.float32)}

    ds = KARDataset(df, user_knowledge_dict=user_dict, item_knowledge_dict=item_dict, knowledge_dim=384)
    assert len(ds) == 3

    # Sample with known vectors
    u0, i0, uk0, ik0, l0 = ds[0]
    assert u0.item() == 0
    assert i0.item() == 10
    assert torch.all(uk0 == 1.0)
    assert torch.all(ik0 == 0.5)
    assert l0.item() == 1.0

    # Sample with missing vectors (fallback to zero vector)
    u1, i1, uk1, ik1, l1 = ds[1]
    assert u1.item() == 1
    assert i1.item() == 20
    assert torch.all(uk1 == 0.0)
    assert torch.all(ik1 == 0.0)
    assert l1.item() == 0.0


def test_evaluation_metrics():
    y_true = np.array([1, 0, 1, 1, 0])
    y_pred = np.array([0.9, 0.1, 0.85, 0.75, 0.2])

    auc = calculate_auc(y_true, y_pred)
    logloss = calculate_logloss(y_true, y_pred)

    assert 0.5 <= auc <= 1.0, f"AUC out of expected range: {auc}"
    assert logloss >= 0.0, f"LogLoss must be non-negative: {logloss}"

    # Ranking metrics
    ranked = [101, 102, 103, 104, 105]
    assert calculate_hr_at_k(ranked, 101, k=5) == 1.0
    assert calculate_hr_at_k(ranked, 103, k=2) == 0.0
    assert calculate_hr_at_k(ranked, 999, k=5) == 0.0

    # NDCG@K
    assert calculate_ndcg_at_k(ranked, 101, k=5) == 1.0
    assert calculate_ndcg_at_k(ranked, 999, k=5) == 0.0

    # MRR@K
    assert calculate_mrr_at_k(ranked, 102, k=5) == 0.5
    assert calculate_mrr_at_k(ranked, 999, k=5) == 0.0


def test_text_encoder_load_embeddings():
    empty_dict = TextEncoder.load_embeddings("non_existent_file.pt")
    assert empty_dict == {}


def test_query_gemma_clean_null_and_fallback_handling():
    # Case 1: content is null, reasoning_content provides fallback answer
    mock_resp_fallback = MagicMock()
    mock_resp_fallback.status_code = 200
    mock_resp_fallback.json.return_value = {
        "choices": [{
            "message": {
                "content": None,
                "reasoning_content": "Step 1 analysis.\n\nA tense sci-fi thriller exploring identity and fate."
            }
        }]
    }
    with patch("src.knowledge.production_gemma_pipeline.requests.post", return_value=mock_resp_fallback):
        assert query_gemma_clean("test prompt") == "A tense sci-fi thriller exploring identity and fate."

    # Case 2: both content and reasoning_content are null (must not raise AttributeError)
    mock_resp_empty = MagicMock()
    mock_resp_empty.status_code = 200
    mock_resp_empty.json.return_value = {
        "choices": [{"message": {"content": None, "reasoning_content": None}}]
    }
    with patch("src.knowledge.production_gemma_pipeline.requests.post", return_value=mock_resp_empty):
        assert query_gemma_clean("test prompt") == ""

    # Case 3: normal clean content
    mock_resp_ok = MagicMock()
    mock_resp_ok.status_code = 200
    mock_resp_ok.json.return_value = {
        "choices": [{"message": {"content": "A classic drama exploring resilience and friendship."}}]
    }
    with patch("src.knowledge.production_gemma_pipeline.requests.post", return_value=mock_resp_ok):
        assert query_gemma_clean("test prompt") == "A classic drama exploring resilience and friendship."


def test_split_train_val_chronological_no_leakage():
    df = pd.DataFrame({
        "user_idx": [0, 0, 0, 0, 0, 1, 1, 2],
        "movie_idx": [10, 11, 12, 13, 14, 20, 21, 30],
        "timestamp": [500, 100, 300, 200, 400, 10, 20, 99],
        "label": [1, 0, 1, 1, 0, 1, 0, 1],
    })
    tr, va = split_train_val_chronological(df, val_ratio=0.2)
    # User 0 has 5 rows -> ceil(5*0.8)=4 train, 1 val (timestamp 500)
    assert len(tr[tr["user_idx"] == 0]) == 4
    assert len(va[va["user_idx"] == 0]) == 1
    assert tr[tr["user_idx"] == 0]["timestamp"].max() < va[va["user_idx"] == 0]["timestamp"].min()
    # User 2 has 1 row -> stays in train
    assert len(tr[tr["user_idx"] == 2]) == 1
    assert len(va[va["user_idx"] == 2]) == 0
    # val_ratio=0 returns full train and empty val
    tr0, va0 = split_train_val_chronological(df, val_ratio=0.0)
    assert len(tr0) == len(df) and len(va0) == 0


def test_ablation_and_paired_ttest_helpers():
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.float64)
    base_preds = np.array([0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4], dtype=np.float64)
    kar_preds = np.array([0.9, 0.1, 0.85, 0.15, 0.9, 0.1, 0.88, 0.12], dtype=np.float64)
    stats_out = compute_paired_bce_ttest(y_true, base_preds, kar_preds)
    assert stats_out["n_samples"] == 8
    assert stats_out["mean_bce_reduction"] > 0
    assert stats_out["t_statistic"] > 0
    assert stats_out["p_value"] < 0.01

    d = {i: np.full(16, float(i), dtype=np.float32) for i in range(10)}
    shuf1 = shuffle_knowledge_dict(d, seed=42)
    shuf2 = shuffle_knowledge_dict(d, seed=42)
    assert set(shuf1.keys()) == set(d.keys())
    for k in d:
        assert np.allclose(shuf1[k], shuf2[k])
    assert any(not np.allclose(shuf1[k], d[k]) for k in d)

    noise = make_matched_noise_embeddings(d, knowledge_dim=16, seed=42)
    assert set(noise.keys()) == set(d.keys())
    assert noise[0].shape == (16,)

    mat = build_knowledge_matrix(d, num_entities=12, knowledge_dim=16, device=torch.device("cpu"))
    assert mat.shape == (12, 16)
    assert torch.all(mat[11] == 0.0)


def test_is_clean_gemma_text():
    assert is_clean_gemma_text("This user enjoys classic sci-fi and character-driven drama.")
    assert not is_clean_gemma_text("")
    assert not is_clean_gemma_text("Short text.")
    assert not is_clean_gemma_text("Movie A (1995) * Movie B (1996) * Movie C (1997).")
    assert not is_clean_gemma_text("Some title (1998) - Need context to determine genre.")
    assert not is_clean_gemma_text("Thinking Process: Step 1 analyze the user history.")
    assert not is_clean_gemma_text("A truncated sentence without closing punctuation")


def test_flexible_hea_variants_and_modes():
    B, D_in, D_out = 6, 1024, 32
    u = torch.randn(B, D_in)
    i = torch.randn(B, D_in)

    for ad_type in ("standard", "residual", "gated_res"):
        hea_both = FlexibleHEA(input_dim=D_in, output_dim=D_out, adaptor_type=ad_type, knowledge_mode="both")
        hea_both.init_gated_residual()
        out_both = hea_both(u, i)
        assert out_both.shape == (B, D_out * 2)
        assert torch.isfinite(out_both).all()

        hea_fact = FlexibleHEA(input_dim=D_in, output_dim=D_out, adaptor_type=ad_type, knowledge_mode="fact")
        assert hea_fact(item_vec=i).shape == (B, D_out)

        hea_reas = FlexibleHEA(input_dim=D_in, output_dim=D_out, adaptor_type=ad_type, knowledge_mode="reas")
        assert hea_reas(user_vec=u).shape == (B, D_out)


def test_kar_protocol_ctr_backbones_and_prestored():
    B, L, D_k = 8, 10, 128
    iid = torch.randint(1, 50, (B,))
    aid = torch.randint(1, 10, (B,))
    h_iid = torch.randint(0, 50, (B, L))
    h_aid = torch.randint(0, 10, (B, L))
    h_rate = torch.randint(0, 6, (B, L))
    h_len = torch.randint(1, L + 1, (B,))
    u_k = torch.randn(B, D_k)
    i_k = torch.randn(B, D_k)

    for cls in (KARDeepFM, KARDCNv2, KARAutoInt, KARDIN):
        # Base (no knowledge)
        m_base = cls(item_num=50, attr_num=10, max_hist_len=L, knowledge_mode="none")
        logits_base = m_base(iid, aid, h_iid, h_aid, h_rate, h_len)
        assert logits_base.shape == (B,) and torch.isfinite(logits_base).all()

        # GNResHEA (both) + pre-stored equivalence (w/ apt vs w/o apt)
        m_kar = cls(
            item_num=50, attr_num=10, max_hist_len=L,
            knowledge_dim=D_k, adaptor_type="gated_res", knowledge_mode="both"
        )
        m_kar.eval()
        with torch.no_grad():
            logits_apt = m_kar(iid, aid, h_iid, h_aid, h_rate, h_len, u_k, i_k)
            pre_aug = m_kar.adaptor(u_k, i_k)
            logits_no_apt = m_kar(iid, aid, h_iid, h_aid, h_rate, h_len, precomputed_aug=pre_aug)
        assert logits_apt.shape == (B,)
        assert torch.allclose(logits_apt, logits_no_apt, atol=1e-5)


def test_extract_clean_response():
    import os
    import tempfile

    raw = "**Toy Story** (1995) is a *landmark* animated comedy.   It explores friendship and change."
    assert _clean_response(raw) == "Toy Story (1995) is a landmark animated comedy. It explores friendship and change."
    truncated = (
        "This user strongly favors classic thrillers and character dramas from the 1990s with intricate plots. "
        "However, they give lower scores to slapstick comedies and"
    )
    assert _clean_response(truncated).endswith("intricate plots.")

    assert (
        official_kar_begin_index(31) == 30
        and official_kar_begin_index(30) == 10
        and official_kar_begin_index(25) == 10
    )

    # Verify standalone ML-1M prompt synthesis works without official_knowledge/*.klg (zero leakage)
    with tempfile.TemporaryDirectory() as tmpdir:
        synth_movies = [
            (1, "Toy Story (1995)", "Animation|Children's|Comedy", 5),
            (2, "Heat (1995)", "Action|Crime|Thriller", 4),
            (3, "Jumanji (1995)", "Adventure|Children's", 2),
            (4, "GoldenEye (1995)", "Action|Adventure|Thriller", 3),
            (5, "Sense and Sensibility (1995)", "Drama|Romance", 5),
            (6, "Four Rooms (1995)", "Thriller", 1),
            (7, "Ace Ventura (1994)", "Comedy", 2),
            (8, "Money Train (1995)", "Action", 3),
            (9, "Get Shorty (1995)", "Action|Comedy|Drama", 4),
            (10, "Copycat (1995)", "Crime|Drama|Thriller", 5),
            (11, "Assassins (1995)", "Thriller", 2),
            (12, "Casablanca (1942)", "Drama|Romance|War", 5),
        ]
        with open(os.path.join(tmpdir, "movies.dat"), "w", encoding="latin-1") as f:
            for mid, title, genres, _ in synth_movies:
                f.write(f"{mid}::{title}::{genres}\n")
        with open(os.path.join(tmpdir, "users.dat"), "w", encoding="latin-1") as f:
            f.write("10::F::25::12::10001\n")
        # Write 12 ratings across distinct days in shuffled chronological order;
        # official_kar_begin_index(12) == 10 -> strictly days 1..10 included, days 11..12 excluded.
        shuffled_order = [6, 0, 10, 3, 11, 1, 8, 4, 9, 2, 7, 5]
        with open(os.path.join(tmpdir, "ratings.dat"), "w", encoding="latin-1") as f:
            for k in shuffled_order:
                mid, _, _, rating = synth_movies[k]
                ts = 978300000 + k * 100000
                f.write(f"10::{mid}::{rating}::{ts}\n")

        item_prompts = build_standalone_item_prompts(tmpdir)
        assert "1" in item_prompts and "Toy Story (1995)" in item_prompts["1"]["prompt"]

        user_prompts = build_standalone_user_prompts(tmpdir)
        u_prompt = user_prompts["10"]["prompt"]
        assert "female user who is aged 25-34 and a programmer" in u_prompt
        for mid, title, _, rating in synth_movies[:10]:
            assert f"{title}, {rating} stars" in u_prompt
        # Post-cutoff ratings (movies 11 & 12) must NEVER leak into user prompt
        assert "Assassins (1995)" not in u_prompt
        assert "Casablanca (1942)" not in u_prompt
        # Compatible with encode_kar_protocol.py pure_hist extraction
        pure_hist = u_prompt[::-1].split(";", 1)[-1][::-1]
        assert "Toy Story (1995), 5 stars" in pure_hist and "Analyze user's preferences" not in pure_hist


if __name__ == "__main__":
    test_hybrid_expert_adaptor()
    test_kar_ncf_forward()
    test_base_ncf_forward()
    test_kar_dataset_and_fallback()
    test_evaluation_metrics()
    test_text_encoder_load_embeddings()
    test_query_gemma_clean_null_and_fallback_handling()
    test_split_train_val_chronological_no_leakage()
    test_ablation_and_paired_ttest_helpers()
    test_is_clean_gemma_text()
    test_flexible_hea_variants_and_modes()
    test_kar_protocol_ctr_backbones_and_prestored()
    test_extract_clean_response()
    print("All enhanced KAR unit and integration tests passed successfully!")
