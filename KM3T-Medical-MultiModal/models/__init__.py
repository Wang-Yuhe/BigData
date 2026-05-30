"""
KM3T Models Module
==================
多模态医学特征提取、融合与预测模型

子模块:
    feature/  -- 三模态特征提取器 (CT影像 / 文本报告 / 化验指标)
    fusion/   -- 多头注意力自适应融合
    head/     -- 任务头 (SI-ARDS分类 / 生存天数回归)
"""

from .feature import CTImageEncoder, TextEncoder, LabGATEncoder
from .fusion import AdaptiveFusion
from .head import Classifier, Regressor

__all__ = [
    "CTImageEncoder",
    "TextEncoder",
    "LabGATEncoder",
    "AdaptiveFusion",
    "Classifier",
    "Regressor",
]
