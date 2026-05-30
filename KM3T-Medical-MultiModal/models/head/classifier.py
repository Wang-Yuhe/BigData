"""
KM3T 分类头模块 (SI-ARDS Diagnosis Classifier)
===============================================

基于融合特征的 SI-ARDS (感染性急性呼吸窘迫综合征) 二分类诊断头。

任务定义:
    输入: 融合后的多模态特征向量
    输出: SI-ARDS 感染概率 (0~1)
    损失: 二元交叉熵 (Binary Cross-Entropy)

结构:
    Linear → BatchNorm1D → ReLU → Dropout → Linear → Sigmoid

损失函数 (来自 project_intro.pdf, Eq.4):
    L_cls = -Σ y_i · log(ŷ_i)     (二元交叉熵)

评估指标:
    Accuracy, Recall, Specificity, AUC, F2-score

输入:
    x      : (B, in_dim)  融合后的多模态特征向量
    labels : (B,)          真实标签 (0/1), 可选 (仅在计算 loss 时需要)

输出:
    prob  : (B, 1)        预测概率 ∈ [0, 1], prob > 0.5 判定为阳性
    loss  : scalar         二元交叉熵损失 (仅当提供 labels 时计算)

使用示例:
    >>> from models.head import Classifier
    >>>
    >>> # 独立预测
    >>> cls_head = Classifier(in_dim=1024)
    >>> prob = cls_head(fused_feat)           # (4, 1)
    >>>
    >>> # 训练时同时计算预测和损失
    >>> prob, loss = cls_head(fused_feat, labels=labels)  # loss 用于反向传播

参考:
    project_intro.pdf, Section 2.4 "Task Heads"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 分类头
# ============================================================================

class Classifier(nn.Module):
    """
    SI-ARDS 二分类诊断头

    将融合特征映射到感染概率，使用二元交叉熵作为损失函数。

    结构:
        Linear(in_dim → hidden_dim) → BatchNorm1D → ReLU → Dropout
        → Linear(hidden_dim → 1) → Sigmoid

    超参数 (可调，用于消融实验和超参搜索):
        - hidden_dim: 隐藏层大小
        - num_layers: MLP 层数
        - dropout:    Dropout 比率 (正则化强度)
    """

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 512,
                 num_layers: int = 2, dropout: float = 0.3):
        """
        参数:
            in_dim     : 输入特征维度 (= 融合模块的 output_dim)
            hidden_dim : 隐藏层维度
            num_layers : MLP 层数 (1 或 2)
            dropout    : Dropout 比率 (推荐 0.3, 用于防止过拟合)
        """
        super().__init__()
        self.in_dim = in_dim

        # ---- 构建 MLP 层 ----
        layers = []
        prev_dim = in_dim

        for i in range(num_layers):
            if i == num_layers - 1:
                # 最后一层: 输出 1 维 (概率) + Sigmoid
                layers.append(nn.Linear(prev_dim, 1))
            else:
                # 中间层: Linear → BatchNorm → ReLU → Dropout
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)

        # ---- 损失函数 ----
        self.criterion = nn.BCELoss()

    def forward(self, x: torch.Tensor,
                labels: torch.Tensor = None) -> torch.Tensor | tuple:
        """
        前向传播

        参数:
            x      : (B, in_dim)  融合特征向量
            labels : (B,) 或 (B, 1)  真实标签, None 表示仅推理不计算 loss

        返回:
            如果 labels=None: prob   : (B, 1) 预测概率
            如果 labels 提供: (prob, loss) 预测概率 + 二元交叉熵损失
        """
        # ---- 前向计算 ----
        logits = self.mlp(x)              # (B, 1)
        prob = torch.sigmoid(logits)      # (B, 1), 映射到 [0, 1]

        # ---- 如果提供了标签，计算损失 ----
        if labels is not None:
            # 确保 labels 形状为 (B, 1)
            if labels.dim() == 1:
                labels = labels.unsqueeze(1).float()
            else:
                labels = labels.float()
            loss = self.criterion(prob, labels)
            return prob, loss

        return prob

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        预测离散标签 (推理模式)

        参数:
            x         : (B, in_dim) 融合特征向量
            threshold : 分类阈值, 默认 0.5

        返回:
            pred : (B, 1) 预测标签 (0 或 1), dtype=long
        """
        prob = self.forward(x)
        return (prob > threshold).long()


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Classifier 模块测试")
    print("=" * 60)

    # 模拟融合特征
    dummy_feat = torch.randn(4, 1024)
    dummy_labels = torch.tensor([1, 0, 1, 1]).float()
    print(f"\n模拟输入: feat={list(dummy_feat.shape)}, "
          f"labels={list(dummy_labels.shape)}")

    # ---- 测试 1: 仅推理 (不计算 loss) ----
    cls_head = Classifier(in_dim=1024, hidden_dim=512, num_layers=2)
    prob = cls_head(dummy_feat)
    print(f"\n推理模式: prob shape={list(prob.shape)}, "
          f"range=[{prob.min().item():.3f}, {prob.max().item():.3f}]")

    # ---- 测试 2: 训练模式 (计算 loss) ----
    prob, loss = cls_head(dummy_feat, labels=dummy_labels)
    print(f"训练模式: prob shape={list(prob.shape)}, loss={loss.item():.4f}")

    # ---- 测试 3: 离散预测 ----
    preds = cls_head.predict(dummy_feat)
    print(f"离散预测: {preds.squeeze().tolist()}")

    # ---- 测试 4: 不同层数 ----
    for nl in [1, 2]:
        head = Classifier(in_dim=1024, num_layers=nl)
        param_count = sum(p.numel() for p in head.parameters())
        print(f"\nnum_layers={nl} | 参数量: {param_count:,}")

    print("\n[OK] Classifier 测试通过")
