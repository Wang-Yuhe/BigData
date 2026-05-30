"""
KM3T 特征提取层
==============
三模态独立编码器，将原始数据编码为统一维度的特征向量。

模块清单:
    cnn3d.py       -- CTImageEncoder : 3D-CNN 影像特征提取
    bert_encoder.py -- TextEncoder    : BERT/RoBERTa/ALBERT/DistilBERT 文本编码
    gat_layer.py    -- LabGATEncoder  : GAT 图神经网络化验特征提取

使用示例:
    >>> from models.feature import CTImageEncoder, TextEncoder, LabGATEncoder
    >>> ct_enc = CTImageEncoder(model_type="resnet3d")
    >>> ct_feat = ct_enc(ct_tensor)  # (B, 1024)
"""

from .cnn3d import CTImageEncoder
from .bert_encoder import TextEncoder
from .gat_layer import LabGATEncoder

__all__ = ["CTImageEncoder", "TextEncoder", "LabGATEncoder"]
