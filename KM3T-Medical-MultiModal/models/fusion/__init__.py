"""
KM3T 融合层
==========
多头注意力自适应融合模块，将 CT / 文本 / 化验三模态特征向量融合为统一表示。

模块清单:
    attention_fusion.py -- AdaptiveFusion : Multi-Head Cross-Attention 自适应融合

公式:
    z_i = Attention(Q=Wq_i * ct_feat, K=Wk_i * [txt_feat, lab_feat], V=Wv_i * [txt_feat, lab_feat])
    z   = Concat(z_1, z_2, z_3) ⋅ W_o        (i = 1, 2, 3 对应三个注意力头)

使用示例:
    >>> from models.fusion import AdaptiveFusion
    >>> fusion = AdaptiveFusion(ct_dim=1024, txt_dim=768, lab_dim=256, hidden_dim=512, num_heads=8)
    >>> fused = fusion(ct_feat, txt_feat, lab_feat)  # (B, 1024)
"""

from .attention_fusion import AdaptiveFusion

__all__ = ["AdaptiveFusion"]
