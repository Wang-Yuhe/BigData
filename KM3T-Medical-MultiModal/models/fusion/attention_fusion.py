"""
KM3T 自适应融合模块 (Adaptive Multi-Head Attention Fusion)
==========================================================

多头注意力自适应融合模块，将 CT 影像、文本报告、化验指标
三模态特征向量融合为统一的跨模态表示。

核心机制:
    使用多头交叉注意力 (Multi-Head Cross-Attention) 让
    CT 影像特征作为 Query 去关注文本和化验特征 (Key/Value)，
    通过多个注意力头从不同子空间捕捉模态间的互补信息。

公式 (来自 project_intro.pdf):
    z_i = Attention(Q=Wq_i * ct_feat, K=Wk_i * concat(txt_feat, lab_feat),
                    V=Wv_i * concat(txt_feat, lab_feat))
    z   = Concat(z_1, z_2, ..., z_h) * W_o

    (h = num_heads, 即论文中的 3 个头对应 3 种模态交互模式)

架构变体 (通过 fusion_mode 参数切换):
    - "cross_attn"  : 交叉注意力融合 (默认, CT query → text+lab context)
    - "self_attn"   : 自注意力融合 (三模态堆叠后做 self-attention)
    - "concat_mlp"  : 简单拼接 + MLP (轻量基线)

输入:
    ct_feat  : (B, ct_dim)   CT 影像特征,   default 1024
    txt_feat : (B, txt_dim)  文本报告特征,   default 768
    lab_feat : (B, lab_dim)  化验指标特征,   default 256

输出:
    fused : (B, fused_dim)  融合后的多模态特征向量

使用示例:
    >>> from models.fusion import AdaptiveFusion
    >>>
    >>> fusion = AdaptiveFusion(
    ...     ct_dim=1024, txt_dim=768, lab_dim=256,
    ...     hidden_dim=512, num_heads=8, fusion_mode="cross_attn"
    ... )
    >>> fused = fusion(ct_feat, txt_feat, lab_feat)  # (B, 1024)

参考:
    Vaswani et al., "Attention Is All You Need", NeurIPS 2017
    project_intro.pdf, Section 2.3 "Adaptive Fusion"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 位置编码 (用于 Self-Attention 融合模式)
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    正弦位置编码: 为序列中的每个位置添加位置信息。

    在 self_attn 模式下，三模态特征堆叠成 3 个 token，
    需要位置编码告知模型哪个是 CT、哪个是文本、哪个是化验。
    """

    def __init__(self, d_model: int, max_len: int = 10):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(1)]


# ============================================================================
# 融合模式 1: 交叉注意力融合 (推荐)
# ============================================================================

class CrossAttentionFusion(nn.Module):
    """
    多头交叉注意力融合

    以 CT 影像特征为 Query，文本和化验特征为 Key/Value，
    通过多头注意力让 CT 特征从多角度参考文本和化验信息。

    结构:
        CT_feat ──→ [Linear_Q] ──→ Q ──┐
                                         ├──→ MultiHeadAttention ──→ fused
        txt_feat ─→ [Linear_K] ──→ K ──┤
        lab_feat ─→ [Linear_V] ──→ V ──┘
    """

    def __init__(self, ct_dim: int, txt_dim: int, lab_dim: int,
                 hidden_dim: int = 512, num_heads: int = 8,
                 dropout: float = 0.1, output_dim: int = None):
        """
        参数:
            ct_dim, txt_dim, lab_dim : 三模态输入维度
            hidden_dim  : 注意力内部维度
            num_heads   : 注意力头数量 (8 个注意力子空间)
            dropout     : Dropout 比率
            output_dim  : 输出融合维度 (默认 = ct_dim)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or ct_dim

        # ---- QKV 投影 ----
        # Query: 来自 CT 影像特征
        self.q_proj = nn.Linear(ct_dim, hidden_dim)

        # Key/Value: 来自拼接后的文本 + 化验特征
        kv_dim = txt_dim + lab_dim
        self.k_proj = nn.Linear(kv_dim, hidden_dim)
        self.v_proj = nn.Linear(kv_dim, hidden_dim)

        # ---- 多头注意力 ----
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # ---- 输出投影 ----
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim)
        )

    def forward(self, ct_feat: torch.Tensor, txt_feat: torch.Tensor,
                lab_feat: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            ct_feat  : (B, ct_dim)
            txt_feat : (B, txt_dim)
            lab_feat : (B, lab_dim)

        返回:
            fused : (B, output_dim)
        """
        # ---- QKV 投影 ----
        # Q: (B, 1, hidden_dim) — CT 作为单个 Query token
        Q = self.q_proj(ct_feat).unsqueeze(1)

        # K, V: (B, 1, hidden_dim) — 文本+化验拼接后投影
        kv_concat = torch.cat([txt_feat, lab_feat], dim=-1)   # (B, kv_dim)
        K = self.k_proj(kv_concat).unsqueeze(1)
        V = self.v_proj(kv_concat).unsqueeze(1)

        # ---- 多头注意力 ----
        # attention(Q, K, V) -> attn_out: (B, 1, hidden_dim)
        attn_out, _ = self.attention(Q, K, V)

        # ---- 输出投影 ----
        fused = self.out_proj(attn_out.squeeze(1))  # (B, output_dim)

        return fused


# ============================================================================
# 融合模式 2: 多头自注意力融合
# ============================================================================

class SelfAttentionFusion(nn.Module):
    """
    多头自注意力融合

    将三模态特征堆叠为 3 个 token 的序列 [CT, Text, Lab]，
    通过 Self-Attention 让它们互相交互，再池化得到融合特征。

    适合希望三模态平等交互 (而非 CT 主导) 的场景。
    """

    def __init__(self, ct_dim: int, txt_dim: int, lab_dim: int,
                 hidden_dim: int = 512, num_heads: int = 8,
                 dropout: float = 0.1, output_dim: int = None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or hidden_dim

        # ---- 统一投影: 三个不同维度的特征投影到相同维度 ----
        self.ct_proj = nn.Linear(ct_dim, hidden_dim)
        self.txt_proj = nn.Linear(txt_dim, hidden_dim)
        self.lab_proj = nn.Linear(lab_dim, hidden_dim)

        # ---- 位置编码: 区分 CT / Text / Lab 三个位置 ----
        self.pos_encoding = PositionalEncoding(hidden_dim)

        # ---- 多头自注意力 ----
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # ---- Transformer Encoder 层 (加深交互) ----
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            self.transformer_layer, num_layers=1
        )

        # ---- 输出投影 ----
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim)
        )

    def forward(self, ct_feat: torch.Tensor, txt_feat: torch.Tensor,
                lab_feat: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        # ---- 统一投影 ----
        ct_tok = self.ct_proj(ct_feat).unsqueeze(1)    # (B, 1, H)
        txt_tok = self.txt_proj(txt_feat).unsqueeze(1)  # (B, 1, H)
        lab_tok = self.lab_proj(lab_feat).unsqueeze(1)  # (B, 1, H)

        # ---- 堆叠为序列 ----
        tokens = torch.cat([ct_tok, txt_tok, lab_tok], dim=1)  # (B, 3, H)
        tokens = self.pos_encoding(tokens)

        # ---- 自注意力交互 ----
        tokens = self.transformer(tokens)  # (B, 3, H)

        # ---- 池化 (取第一个 token = CT，包含了对其他两态的注意力) ----
        fused = tokens.mean(dim=1)  # (B, H)  或 tokens[:, 0, :] 取 CT

        # ---- 输出投影 ----
        fused = self.out_proj(fused)  # (B, output_dim)

        return fused


# ============================================================================
# 融合模式 3: 简单拼接 + MLP (轻量基线)
# ============================================================================

class ConcatMLPFusion(nn.Module):
    """
    简单拼接 + MLP 融合 (基线方法)

    直接将三模态特征拼起来，经过 MLP 得到融合向量。
    不做注意力，速度快但缺乏模态间交互建模。
    用于消融实验对比。
    """

    def __init__(self, ct_dim: int, txt_dim: int, lab_dim: int,
                 hidden_dim: int = 512, dropout: float = 0.1,
                 output_dim: int = None):
        super().__init__()
        concat_dim = ct_dim + txt_dim + lab_dim
        self.output_dim = output_dim or concat_dim

        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim)
        )

    def forward(self, ct_feat: torch.Tensor, txt_feat: torch.Tensor,
                lab_feat: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([ct_feat, txt_feat, lab_feat], dim=-1)
        return self.mlp(concat)


# ============================================================================
# 统一接口: AdaptiveFusion
# ============================================================================

class AdaptiveFusion(nn.Module):
    """
    自适应多模态融合模块 (统一接口)

    根据 fusion_mode 参数自动选择底层融合策略。

    支持的 fusion_mode:
        "cross_attn"  : 多头交叉注意力融合 (推荐，CT query → text+lab context)
        "self_attn"   : 多头自注意力融合 (三模态平等交互)
        "concat_mlp"  : 拼接 + MLP (轻量基线)

    使用示例:
        >>> fusion = AdaptiveFusion(
        ...     ct_dim=1024, txt_dim=768, lab_dim=256,
        ...     hidden_dim=512, num_heads=8, fusion_mode="cross_attn"
        ... )
        >>> fused = fusion(ct_feat, txt_feat, lab_feat)
    """

    def __init__(self, ct_dim: int = 1024, txt_dim: int = 768,
                 lab_dim: int = 256, hidden_dim: int = 512,
                 num_heads: int = 8, dropout: float = 0.1,
                 output_dim: int = None, fusion_mode: str = "cross_attn"):
        """
        参数:
            ct_dim      : CT 影像特征维度
            txt_dim     : 文本报告特征维度
            lab_dim     : 化验指标特征维度
            hidden_dim   : 融合内部隐藏维度
            num_heads   : 注意力头数量
            dropout     : Dropout 比率
            output_dim  : 输出融合特征维度 (默认 = ct_dim)
            fusion_mode : 融合模式 "cross_attn" | "self_attn" | "concat_mlp"
        """
        super().__init__()
        self.fusion_mode = fusion_mode
        self.ct_dim = ct_dim
        self.txt_dim = txt_dim
        self.lab_dim = lab_dim

        output_dim = output_dim or ct_dim
        self.output_dim = output_dim

        # ---- 根据 mode 选择融合模块 ----
        if fusion_mode == "cross_attn":
            self.fusion = CrossAttentionFusion(
                ct_dim, txt_dim, lab_dim, hidden_dim,
                num_heads, dropout, output_dim
            )
        elif fusion_mode == "self_attn":
            self.fusion = SelfAttentionFusion(
                ct_dim, txt_dim, lab_dim, hidden_dim,
                num_heads, dropout, output_dim
            )
        elif fusion_mode == "concat_mlp":
            self.fusion = ConcatMLPFusion(
                ct_dim, txt_dim, lab_dim, hidden_dim,
                dropout, output_dim
            )
        else:
            raise ValueError(
                f"不支持的 fusion_mode: '{fusion_mode}'。"
                f"请选择: 'cross_attn', 'self_attn', 'concat_mlp'"
            )

    def forward(self, ct_feat: torch.Tensor, txt_feat: torch.Tensor,
                lab_feat: torch.Tensor) -> torch.Tensor:
        """
        前向传播: 融合三模态特征

        参数:
            ct_feat  : (B, ct_dim)   CT 影像特征向量
            txt_feat : (B, txt_dim)  文本报告特征向量
            lab_feat : (B, lab_dim)  化验指标特征向量

        返回:
            fused : (B, output_dim)  融合后的多模态特征向量，
                                     可直接传入 Classifier 或 Regressor
        """
        return self.fusion(ct_feat, txt_feat, lab_feat)


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AdaptiveFusion 模块测试")
    print("=" * 60)

    # 模拟三模态输入
    dummy_ct = torch.randn(2, 1024)
    dummy_txt = torch.randn(2, 768)
    dummy_lab = torch.randn(2, 256)
    print(f"\n模拟输入: ct={list(dummy_ct.shape)}, "
          f"txt={list(dummy_txt.shape)}, lab={list(dummy_lab.shape)}")

    for mode in ["cross_attn", "self_attn", "concat_mlp"]:
        fusion = AdaptiveFusion(
            ct_dim=1024, txt_dim=768, lab_dim=256,
            fusion_mode=mode
        )
        fused = fusion(dummy_ct, dummy_txt, dummy_lab)
        param_count = sum(p.numel() for p in fusion.parameters())
        print(f"\n{mode:14s} | 输出 shape: {fused.shape} | "
              f"output_dim: {fusion.output_dim} | 参数量: {param_count:,}")

    print("\n[OK] 所有融合模式测试通过")
