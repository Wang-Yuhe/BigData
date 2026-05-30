"""
KM3T 任务头层
============
下游任务预测头，接收融合特征向量，输出诊断预测结果。

模块清单:
    classifier.py -- Classifier : SI-ARDS 分类头 (二分类: 是否感染)
    regressor.py  -- Regressor  : 生存天数回归头 (连续值预测)

损失函数:
    L_total = α · L_classification + β · L_regression
    L_cls   = -Σ y_i · log(ŷ_i)          (二元交叉熵)
    L_reg   = (1/n) · Σ (y_i - ŷ_i)²    (均方误差)

使用示例:
    >>> from models.head import Classifier, Regressor
    >>> cls = Classifier(in_dim=1024)
    >>> prob, cls_loss = cls(fused_feat, labels)  # (B, 1), scalar
    >>> reg = Regressor(in_dim=1024)
    >>> days, reg_loss = reg(fused_feat, targets)  # (B, 1), scalar
"""

from .classifier import Classifier
from .regressor import Regressor

__all__ = ["Classifier", "Regressor"]
