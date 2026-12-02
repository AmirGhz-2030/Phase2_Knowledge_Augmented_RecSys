"""
CTR Backbone Models & Hybrid-Expert Adaptors for Official KAR Protocol (ACM RecSys '24).

Implements 4 representative CTR backbones from Table 1 of Xi et al. (ACM RecSys '24):
1. KARDeepFM  (Feature-Interaction: FM + DNN; paper ref: 0.7824 -> 0.7919)
2. KARDCNv2   (Feature-Interaction: CrossNet-v2 + Deep; paper ref: 0.7830 -> 0.7935)
3. KARAutoInt (Feature-Interaction: Multi-Head Self-Attention; paper ref: 0.7821 -> 0.7931)
4. KARDIN     (User-Behavior/Sequential: Local Attention; paper best: 0.7863 -> 0.7961)

Supports controlled adaptor comparison:
- `adaptor_type="standard"`:  Exact official KAR Hybrid-Expert Adaptor (HEA, Eq. 2)
- `adaptor_type="residual"`:  Unconstrained linear residual skip (`out = h_moe + W_res x`)
- `adaptor_type="gated_res"`: Our Gated Normalized Bottleneck Residual HEA (GNResHEA) —
                              prevents high-dimensional cold-user overfitting via LayerNorm,
                              bottleneck projection with dropout, and conservative residual gating.
- `knowledge_mode`:           "none" | "fact" | "reas" | "both" (RQ5 knowledge synergy ablation)
- `precomputed_aug`:          Pre-stored 32D augmented vectors for RQ6 latency (`w/ apt` vs `w/o apt`).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Dice(nn.Module):
    """Data Adaptive Activation Function (DICE) used in DIN."""

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros((1,)))
        self.epsilon = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=0)
        var = x.var(dim=0, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.epsilon)
        p = torch.sigmoid(norm_x)
        return self.alpha * x * (1.0 - p) + x * p


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.0):
        super().__init__()
        layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            layers.append(nn.Linear(in_d, h_d))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = h_d
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlexibleHEA(nn.Module):
    """
    Hybrid-Expert Adaptor supporting:
    - `adaptor_type="standard"`:  Official KAR HEA (shared + tower-specific MLP experts + Softmax gate)
    - `adaptor_type="residual"`:  Unregularized linear residual skip (`h_moe + W_res x`)
    - `adaptor_type="gated_res"`: Scale-Preserving Gated Bottleneck Residual HEA (GNResHEA):
          h_moe = sum_e alpha_e * e(x)
          h_res = W_up(Dropout(GELU(W_down(Dropout(LayerNorm(x))))))
          g     = sigmoid(W_g(LayerNorm(x)) + b_g) * s_res   (b_g = -2.0, s_res init = 0.1)
          out   = h_moe + g * h_res
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 128,
        output_dim: int = 32,
        num_shared_experts: int = 2,
        num_specific_experts: int = 5,
        dropout: float = 0.0,
        use_residual: bool = False,
        adaptor_type: str = None,
        knowledge_mode: str = "both",
        res_bottleneck_dim: int = 32,
        res_dropout: float = 0.2,
    ):
        super().__init__()
        assert knowledge_mode in ("both", "reas", "fact")
        if adaptor_type is None:
            adaptor_type = "residual" if use_residual else "standard"
        assert adaptor_type in ("standard", "residual", "gated_res")

        self.knowledge_mode = knowledge_mode
        self.adaptor_type = adaptor_type
        self.use_residual = adaptor_type != "standard"
        self.output_dim = output_dim
        self.num_towers = 2 if knowledge_mode == "both" else 1
        total_experts = num_shared_experts + num_specific_experts

        self.shared_experts = nn.ModuleList([
            SimpleMLP(input_dim, [hidden_dim, output_dim], dropout)
            for _ in range(num_shared_experts)
        ])
        self.specific_experts = nn.ModuleList([
            nn.ModuleList([
                SimpleMLP(input_dim, [hidden_dim, output_dim], dropout)
                for _ in range(num_specific_experts)
            ])
            for _ in range(self.num_towers)
        ])
        self.gates = nn.ModuleList([
            nn.Linear(input_dim, total_experts)
            for _ in range(self.num_towers)
        ])

        self.residual_projs = None
        self.in_norms = None
        self.res_branches = None
        self.res_gates = None

        if adaptor_type == "residual":
            self.residual_projs = nn.ModuleList([
                nn.Linear(input_dim, output_dim)
                for _ in range(self.num_towers)
            ])
        elif adaptor_type == "gated_res":
            self.in_norms = nn.ModuleList([
                nn.LayerNorm(input_dim) for _ in range(self.num_towers)
            ])
            self.res_branches = nn.ModuleList([
                nn.Sequential(
                    nn.Dropout(res_dropout),
                    nn.Linear(input_dim, res_bottleneck_dim),
                    nn.GELU(),
                    nn.Dropout(res_dropout),
                    nn.Linear(res_bottleneck_dim, output_dim),
                )
                for _ in range(self.num_towers)
            ])
            self.res_gates = nn.ModuleList([
                nn.Linear(input_dim, output_dim)
                for _ in range(self.num_towers)
            ])
            # Learnable per-tower scale initialized conservatively (ReZero / LayerScale style)
            # so output preserves exact embedding scale without LayerNorm blowup.
            self.res_scales = nn.ParameterList([
                nn.Parameter(torch.full((output_dim,), 0.1))
                for _ in range(self.num_towers)
            ])
            self.init_gated_residual()

    def init_gated_residual(self):
        """Conservatively initialize residual gate so training begins near pure MoE."""
        if self.res_gates is not None:
            for g in self.res_gates:
                nn.init.zeros_(g.weight)
                nn.init.constant_(g.bias, -2.0)

    def _run_tower(self, x: torch.Tensor, tower_idx: int) -> torch.Tensor:
        ex_outs = [e(x) for e in self.shared_experts] + [
            e(x) for e in self.specific_experts[tower_idx]
        ]
        ex_stack = torch.stack(ex_outs, dim=1)  # (B, E, out_dim)
        gate_w = F.softmax(self.gates[tower_idx](x), dim=-1).unsqueeze(-1)
        out = torch.sum(gate_w * ex_stack, dim=1)

        if self.adaptor_type == "residual":
            out = out + self.residual_projs[tower_idx](x)
        elif self.adaptor_type == "gated_res":
            x_norm = self.in_norms[tower_idx](x)
            h_res = self.res_branches[tower_idx](x_norm)
            g = torch.sigmoid(self.res_gates[tower_idx](x_norm)) * self.res_scales[tower_idx]
            out = out + g * h_res
        return out

    def forward(
        self,
        user_vec: torch.Tensor = None,
        item_vec: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.knowledge_mode == "both":
            u_out = self._run_tower(user_vec, 0)
            i_out = self._run_tower(item_vec, 1)
            return torch.cat([u_out, i_out], dim=-1)
        if self.knowledge_mode == "reas":
            return self._run_tower(user_vec, 0)
        return self._run_tower(item_vec, 0)


class AttentionPoolingLayer(nn.Module):
    """DIN local activation unit over historical behaviors."""

    def __init__(self, embedding_dim: int, dropout: float = 0.0, fc_dims: list[int] = None):
        super().__init__()
        if fc_dims is None:
            fc_dims = [32, 16]
        layers = []
        in_d = embedding_dim * 4
        for h_d in fc_dims:
            layers.append(nn.Linear(in_d, h_d))
            layers.append(Dice())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_d = h_d
        layers.append(nn.Linear(in_d, 1))
        self.fc = nn.Sequential(*layers)

    def forward(
        self,
        query: torch.Tensor,
        user_behavior: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = user_behavior.shape[1]
        queries = query.unsqueeze(1).expand(-1, seq_len, -1)
        attn_in = torch.cat(
            [queries, user_behavior, queries - user_behavior, queries * user_behavior],
            dim=-1,
        )
        attns = self.fc(attn_in) * mask
        return (user_behavior * attns).sum(dim=1)


class CrossNetV2(nn.Module):
    """DCNv2 matrix cross network matching official KAR layers.py (mode='v2')."""

    def __init__(self, input_dim: int, num_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, input_dim) for _ in range(num_layers)
        ])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for layer in self.layers:
            xl = x0 * layer(xl) + xl
        return xl


class MultiHeadSelfAttentionBlock(nn.Module):
    """AutoInt field-wise self-attention block matching official KAR layers.py."""

    def __init__(
        self,
        input_dim: int,
        attention_dim: int = 64,
        num_heads: int = 1,
        dropout: float = 0.0,
        use_residual: bool = True,
        use_scale: bool = True,
    ):
        super().__init__()
        self.attention_dim = attention_dim
        self.num_heads = num_heads
        self.output_dim = num_heads * attention_dim
        self.use_residual = use_residual
        self.scale = (attention_dim ** 0.5) if use_scale else 1.0

        self.W_q = nn.Linear(input_dim, self.output_dim, bias=False)
        self.W_k = nn.Linear(input_dim, self.output_dim, bias=False)
        self.W_v = nn.Linear(input_dim, self.output_dim, bias=False)
        self.W_res = nn.Linear(input_dim, self.output_dim, bias=False) if use_residual else None
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, F_num, _ = x.shape
        q = self.W_q(x).view(B, F_num, self.num_heads, self.attention_dim).transpose(1, 2)
        k = self.W_k(x).view(B, F_num, self.num_heads, self.attention_dim).transpose(1, 2)
        v = self.W_v(x).view(B, F_num, self.num_heads, self.attention_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, F_num, self.output_dim)
        if self.use_residual and self.W_res is not None:
            out = out + self.W_res(x)
        return F.relu(out)


class _KARCTRBase(nn.Module):
    """Shared embedding, history processing, and knowledge adaptation base."""

    def __init__(
        self,
        item_num: int,
        attr_num: int,
        rating_num: int = 5,
        embed_dim: int = 32,
        max_hist_len: int = 10,
        knowledge_dim: int = 384,
        adaptor_hidden_dim: int = 128,
        adaptor_out_dim: int = 32,
        num_shared_experts: int = 2,
        num_specific_experts: int = 5,
        dropout: float = 0.0,
        convert_dropout: float = 0.0,
        use_residual: bool = False,
        adaptor_type: str = None,
        knowledge_mode: str = "none",
    ):
        super().__init__()
        assert knowledge_mode in ("none", "fact", "reas", "both")
        self.embed_dim = embed_dim
        self.max_hist_len = max_hist_len
        self.knowledge_mode = knowledge_mode
        self.augment_num = 0 if knowledge_mode == "none" else (2 if knowledge_mode == "both" else 1)

        self.item_fnum = 2  # iid + primary genre
        self.hist_fnum = 3  # hist_iid + hist_aid + hist_rating
        self.itm_emb_dim = self.item_fnum * embed_dim
        self.hist_emb_dim = self.hist_fnum * embed_dim
        self.dens_vec_num = adaptor_out_dim * self.augment_num
        self.field_num = self.item_fnum + self.hist_fnum + self.augment_num

        self.item_embedding = nn.Embedding(item_num + 1, embed_dim, padding_idx=0)
        self.attr_embedding = nn.Embedding(attr_num + 1, embed_dim, padding_idx=0)
        self.rating_embedding = nn.Embedding(rating_num + 1, embed_dim, padding_idx=0)

        if self.augment_num > 0:
            self.adaptor = FlexibleHEA(
                input_dim=knowledge_dim,
                hidden_dim=adaptor_hidden_dim,
                output_dim=adaptor_out_dim,
                num_shared_experts=num_shared_experts,
                num_specific_experts=num_specific_experts,
                dropout=convert_dropout,
                use_residual=use_residual,
                adaptor_type=adaptor_type,
                knowledge_mode=knowledge_mode,
            )
        else:
            self.adaptor = None

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_normal_(m.weight)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].fill_(0.0)
        if self.adaptor is not None:
            self.adaptor.init_gated_residual()

    def _encode_base_inputs(
        self,
        iid: torch.Tensor,
        aid: torch.Tensor,
        hist_iid_seq: torch.Tensor,
        hist_aid_seq: torch.Tensor,
        hist_rate_seq: torch.Tensor,
        hist_seq_len: torch.Tensor,
        user_know: torch.Tensor = None,
        item_know: torch.Tensor = None,
        precomputed_aug: torch.Tensor = None,
    ):
        iid_emb = self.item_embedding(iid)
        aid_emb = self.attr_embedding(aid)
        item_emb = torch.cat([iid_emb, aid_emb], dim=-1)

        h_iid = self.item_embedding(hist_iid_seq)
        h_aid = self.attr_embedding(hist_aid_seq)
        h_rate = self.rating_embedding(hist_rate_seq)
        hist_emb = torch.cat([h_iid, h_aid, h_rate], dim=-1)

        if self.augment_num > 0:
            if precomputed_aug is not None:
                dens_vec = precomputed_aug
            else:
                dens_vec = self.adaptor(user_know, item_know)
        else:
            dens_vec = None

        return item_emb, hist_emb, hist_seq_len, dens_vec


class KARDeepFM(_KARCTRBase):
    """Official KAR DeepFM backbone (Table 1 of ACM RecSys '24)."""

    def __init__(self, final_mlp_arch: list[int] = None, **kwargs):
        super().__init__(**kwargs)
        if final_mlp_arch is None:
            final_mlp_arch = [200, 80]

        self.fm_first_iid = nn.Embedding(self.item_embedding.num_embeddings, 1, padding_idx=0)
        self.fm_first_aid = nn.Embedding(self.attr_embedding.num_embeddings, 1, padding_idx=0)
        if self.augment_num > 0:
            self.fm_first_dense_weight = nn.Parameter(torch.randn(self.dens_vec_num, 1) * 0.01)
        else:
            self.fm_first_dense_weight = None

        dnn_in_dim = self.itm_emb_dim + self.hist_emb_dim + self.dens_vec_num
        self.deep_part = SimpleMLP(dnn_in_dim, final_mlp_arch, dropout=kwargs.get("dropout", 0.0))
        self.dnn_fc_out = nn.Linear(final_mlp_arch[-1], 1)
        self._init_weights()

    def forward(
        self,
        iid: torch.Tensor,
        aid: torch.Tensor,
        hist_iid_seq: torch.Tensor,
        hist_aid_seq: torch.Tensor,
        hist_rate_seq: torch.Tensor,
        hist_seq_len: torch.Tensor,
        user_know: torch.Tensor = None,
        item_know: torch.Tensor = None,
        precomputed_aug: torch.Tensor = None,
    ) -> torch.Tensor:
        item_emb, hist_emb, _, dens_vec = self._encode_base_inputs(
            iid, aid, hist_iid_seq, hist_aid_seq, hist_rate_seq, hist_seq_len,
            user_know, item_know, precomputed_aug,
        )
        user_behavior = hist_emb.mean(dim=1)
        dnn_inp = (
            torch.cat([item_emb, user_behavior, dens_vec], dim=-1)
            if dens_vec is not None
            else torch.cat([item_emb, user_behavior], dim=-1)
        )

        # FM 1st-order
        fm_logit = self.fm_first_iid(iid) + self.fm_first_aid(aid)
        if dens_vec is not None:
            fm_logit = fm_logit + dens_vec @ self.fm_first_dense_weight

        # FM 2nd-order over item & behavior fields
        fm_2nd = torch.cat([item_emb, user_behavior], dim=-1).view(
            -1, self.item_fnum + self.hist_fnum, self.embed_dim
        )
        sq_of_sum = fm_2nd.sum(dim=1).pow(2)
        sum_of_sq = fm_2nd.pow(2).sum(dim=1)
        cross_term = 0.5 * (sq_of_sum - sum_of_sq).sum(dim=-1, keepdim=True)
        fm_logit = fm_logit + cross_term

        deep_out = self.dnn_fc_out(self.deep_part(dnn_inp))
        return (fm_logit + deep_out).squeeze(-1)  # raw logits (use BCEWithLogitsLoss)


class KARDCNv2(_KARCTRBase):
    """Official KAR DCNv2 backbone (Table 1 of ACM RecSys '24: 0.7830 -> 0.7935)."""

    def __init__(self, final_mlp_arch: list[int] = None, num_cross_layers: int = 3, **kwargs):
        super().__init__(**kwargs)
        if final_mlp_arch is None:
            final_mlp_arch = [200, 80]

        dropout = kwargs.get("dropout", 0.0)
        inp_dim = self.itm_emb_dim + self.hist_emb_dim + self.dens_vec_num
        self.cross_net = CrossNetV2(inp_dim, num_layers=num_cross_layers)
        self.deep_net = SimpleMLP(inp_dim, final_mlp_arch, dropout=dropout)
        self.final_mlp = SimpleMLP(inp_dim + final_mlp_arch[-1], final_mlp_arch, dropout=dropout)
        self.final_fc = nn.Linear(final_mlp_arch[-1], 1)
        self._init_weights()

    def forward(
        self,
        iid: torch.Tensor,
        aid: torch.Tensor,
        hist_iid_seq: torch.Tensor,
        hist_aid_seq: torch.Tensor,
        hist_rate_seq: torch.Tensor,
        hist_seq_len: torch.Tensor,
        user_know: torch.Tensor = None,
        item_know: torch.Tensor = None,
        precomputed_aug: torch.Tensor = None,
    ) -> torch.Tensor:
        item_emb, hist_emb, _, dens_vec = self._encode_base_inputs(
            iid, aid, hist_iid_seq, hist_aid_seq, hist_rate_seq, hist_seq_len,
            user_know, item_know, precomputed_aug,
        )
        user_behavior = hist_emb.mean(dim=1)
        x = (
            torch.cat([item_emb, user_behavior, dens_vec], dim=-1)
            if dens_vec is not None
            else torch.cat([item_emb, user_behavior], dim=-1)
        )
        cross_part = self.cross_net(x)
        deep_part = self.deep_net(x)
        fused = torch.cat([deep_part, cross_part], dim=-1)
        return self.final_fc(self.final_mlp(fused)).squeeze(-1)


class KARAutoInt(_KARCTRBase):
    """Official KAR AutoInt backbone (Table 1 of ACM RecSys '24: 0.7821 -> 0.7931)."""

    def __init__(
        self,
        final_mlp_arch: list[int] = None,
        num_attn_layers: int = 3,
        attn_size: int = 64,
        num_attn_heads: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        dropout = kwargs.get("dropout", 0.0)
        blocks = []
        for i in range(num_attn_layers):
            in_d = self.embed_dim if i == 0 else num_attn_heads * attn_size
            blocks.append(
                MultiHeadSelfAttentionBlock(
                    input_dim=in_d,
                    attention_dim=attn_size,
                    num_heads=num_attn_heads,
                    dropout=dropout,
                    use_residual=True,
                    use_scale=True,
                )
            )
        self.self_attention = nn.Sequential(*blocks)
        self.attn_out = nn.Linear(self.field_num * attn_size * num_attn_heads, 1)
        self._init_weights()

    def forward(
        self,
        iid: torch.Tensor,
        aid: torch.Tensor,
        hist_iid_seq: torch.Tensor,
        hist_aid_seq: torch.Tensor,
        hist_rate_seq: torch.Tensor,
        hist_seq_len: torch.Tensor,
        user_know: torch.Tensor = None,
        item_know: torch.Tensor = None,
        precomputed_aug: torch.Tensor = None,
    ) -> torch.Tensor:
        item_emb, hist_emb, _, dens_vec = self._encode_base_inputs(
            iid, aid, hist_iid_seq, hist_aid_seq, hist_rate_seq, hist_seq_len,
            user_know, item_know, precomputed_aug,
        )
        user_behavior = hist_emb.mean(dim=1)
        flat = (
            torch.cat([item_emb, user_behavior, dens_vec], dim=-1)
            if dens_vec is not None
            else torch.cat([item_emb, user_behavior], dim=-1)
        )
        fields = flat.view(-1, self.field_num, self.embed_dim)
        attn_out = self.self_attention(fields).flatten(start_dim=1)
        return self.attn_out(attn_out).squeeze(-1)


class KARDIN(_KARCTRBase):
    """Official KAR Deep Interest Network (DIN) backbone (best model in Table 1, RecSys '24)."""

    def __init__(self, final_mlp_arch: list[int] = None, **kwargs):
        super().__init__(**kwargs)
        if final_mlp_arch is None:
            final_mlp_arch = [200, 80]

        dropout = kwargs.get("dropout", 0.0)
        self.map_layer = nn.Linear(self.hist_emb_dim, self.itm_emb_dim)
        self.attention_net = AttentionPoolingLayer(self.itm_emb_dim, dropout=dropout)

        mlp_in_dim = self.itm_emb_dim * 2 + self.dens_vec_num
        self.final_mlp = SimpleMLP(mlp_in_dim, final_mlp_arch, dropout=dropout)
        self.final_fc = nn.Linear(final_mlp_arch[-1], 1)
        self._init_weights()

    def forward(
        self,
        iid: torch.Tensor,
        aid: torch.Tensor,
        hist_iid_seq: torch.Tensor,
        hist_aid_seq: torch.Tensor,
        hist_rate_seq: torch.Tensor,
        hist_seq_len: torch.Tensor,
        user_know: torch.Tensor = None,
        item_know: torch.Tensor = None,
        precomputed_aug: torch.Tensor = None,
    ) -> torch.Tensor:
        query, hist_emb, hist_len, dens_vec = self._encode_base_inputs(
            iid, aid, hist_iid_seq, hist_aid_seq, hist_rate_seq, hist_seq_len,
            user_know, item_know, precomputed_aug,
        )
        rang = torch.arange(self.max_hist_len, device=hist_len.device).unsqueeze(0)
        mask = (rang < hist_len.unsqueeze(-1)).unsqueeze(-1).float()

        mapped_hist = self.map_layer(hist_emb)
        user_interest = self.attention_net(query, mapped_hist, mask)

        concat_in = (
            torch.cat([user_interest, query, dens_vec], dim=-1)
            if dens_vec is not None
            else torch.cat([user_interest, query], dim=-1)
        )
        logits = self.final_fc(self.final_mlp(concat_in))
        return logits.squeeze(-1)  # raw logits (use BCEWithLogitsLoss)
