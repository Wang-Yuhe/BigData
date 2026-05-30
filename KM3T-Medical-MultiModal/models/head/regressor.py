"""
KM3T 回归头模块 (Survival Days Regressor)
========================================

基于融合特征的生存天数预测回归头。

任务定义:
    输入: 融合后的多模态特征向量
    输出: 预测生存天数 (连续值)
    损失: 均方误差 (Mean Squared Error)

结构:
    Linear → BatchNorm1D → ReLU → Dropout → Linear

损失函数 (来自 project_intro.pdf, Eq.5):
    L_reg = (1/n) · Σ (y_i - ŷ_i)²     (均方误差)

总损失 (多任务联合训练):
    L_total = α · L_classification + β · L_regression
    (α, β 为可调权重，在训练脚本中超参搜索)

评估指标:
    MAE (Mean Absolute Error), RMSE (Root Mean Squared Error)

输入:
    x       : (B, in_dim)  融合后的多模态特征向量
    targets : (B,)          真实生存天数, 可选 (仅在计算 loss 时需要)

输出:
    pred  : (B, 1)        预测生存天数
    loss  : scalar         MSE 损失 (仅当提供 targets 时计算)

使用示例:
    >>> from models.head import Regressor
    >>>
    >>> # 独立预测
    >>> reg_head = Regressor(in_dim=1024)
    >>> pred_days = reg_head(fused_feat)         # (4, 1)
    >>>
    >>> # 训练时计算预测和损失
    >>> pred, loss = reg_head(fused_feat, targets=survival_days)
    >>> # L_total = α * cls_loss + β * loss   (在训练脚本中加权)

参考:
    project_intro.pdf, Section 2.4 "Task Heads"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 回归头
# ============================================================================

class Regressor(nn.Module):
    """
    生存天数回归预测头

    将融合特征映射到连续值 (生存天数)，使用 MSE 作为损失函数。

    结构:
        Linear(in_dim → hidden_dim) → BatchNorm1D → ReLU → Dropout
        → Linear(hidden_dim → hidden_dim//2) → BatchNorm1D → ReLU → Dropout
        → Linear(hidden_dim//2 → 1)

    超参数 (可调):
        - hidden_dim: 隐藏层大小
        - num_layers: MLP 层数
        - dropout:    Dropout 比率
        - output_activation: 是否对输出做激活 (默认 None, 直接输出连续值)
    """

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 512,
                 num_layers: int = 3, dropout: float = 0.3,
                 output_activation: str = None):
        """
        参数:
            in_dim             : 输入特征维度 (= 融合模块的 output_dim)
            hidden_dim         : 第一隐藏层维度
            num_layers         : MLP 层数 (推荐 2~3 层)
            dropout            : Dropout 比率
            output_activation  : 输出激活函数
                                  None  → 直接输出 (默认, 适合 MSE 回归)
                                  "relu" → ReLU (确保输出非负, 生存天数必须 ≥ 0)
                                  "softplus" → Softplus (平滑的非负输出)
        """
        super().__init__()
        self.in_dim = in_dim
        self.output_activation = output_activation

        # ---- 构建 MLP 层 ----
        layers = []
        prev_dim = in_dim

        for i in range(num_layers):
            if i == num_layers - 1:
                # 最后一层: 输出 1 维 (预测值)
                layers.append(nn.Linear(prev_dim, 1))
            else:
                # 中间层: Linear → BatchNorm → ReLU → Dropout
                # 逐步降低维度: hidden_dim → hidden_dim//2 → ... 
                curr_dim = hidden_dim // (2 ** i)
                curr_dim = max(curr_dim, 64)  # 不低于 64
                layers.extend([
                    nn.Linear(prev_dim, curr_dim),
                    nn.BatchNorm1d(curr_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                prev_dim = curr_dim

        self.mlp = nn.Sequential(*layers)

        # ---- 损失函数 ----
        self.criterion = nn.MSELoss()

    def forward(self, x: torch.Tensor,
                targets: torch.Tensor = None) -> torch.Tensor | tuple:
        """
        前向传播

        参数:
            x       : (B, in_dim)  融合特征向量
            targets : (B,) 或 (B, 1)  真实生存天数, None 表示仅推理

        返回:
            如果 targets=None: pred  : (B, 1) 预测生存天数
            如果 targets 提供: (pred, loss) 预测值 + MSE 损失
        """
        # ---- 前向计算 ----
        pred = self.mlp(x)  # (B, 1)

        # ---- 输出激活 (可选) ----
        if self.output_activation == "relu":
            pred = F.relu(pred)       # 保证输出 ≥ 0
        elif self.output_activation == "softplus":
            pred = F.softplus(pred)   # 平滑的非负输出

        # ---- 如果提供了真实值，计算损失 ----
        if targets is not None:
            # 确保 targets 形状为 (B, 1)
            if targets.dim() == 1:
                targets = targets.unsqueeze(1).float()
            else:
                targets = targets.float()
            loss = self.criterion(pred, targets)
            return pred, loss

        return pred

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        纯推理模式，返回预测的生存天数。

        参数:
            x : (B, in_dim) 融合特征向量

        返回:
            pred_days : (B, 1) 预测生存天数 (浮点数)
        """
        return self.forward(x)


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Regressor 模块测试")
    print("=" * 60)

    # 模拟融合特征和真实生存天数
    dummy_feat = torch.randn(4, 1024)
    dummy_targets = torch.tensor([12.0, 8.0, 20.0, 5.0])
    print(f"\n模拟输入: feat={list(dummy_feat.shape)}, "
          f"targets={list(dummy_targets.shape)}")

    # ---- 测试 1: 仅推理 ----
    reg_head = Regressor(in_dim=1024, hidden_dim=512, num_layers=3)
    pred = reg_head(dummy_feat)
    print(f"\n推理模式: pred shape={list(pred.shape)}, "
          f"range=[{pred.min().item():.1f}, {pred.max().item():.1f}]")

    # ---- 测试 2: 训练模式 ----
    pred, loss = reg_head(dummy_feat, targets=dummy_targets)
    rmse = loss.sqrt().item()
    print(f"训练模式: pred shape={list(pred.shape)}, "
          f"MSE={loss.item():.4f}, RMSE={rmse:.4f}")

    # ---- 测试 3: 不同输出激活 ----
    for act in [None, "relu", "softplus"]:
        head = Regressor(in_dim=1024, output_activation=act)
        out = head(dummy_feat)
        print(f"\noutput_activation={str(act):10s} | "
              f"range=[{out.min().item():.1f}, {out.max().item():.1f}]")

    # ---- 测试 4: 不同层数 ----
    for nl in [2, 3]:
        head = Regressor(in_dim=1024, num_layers=nl)
        param_count = sum(p.numel() for p in head.parameters())
        print(f"\nnum_layers={nl} | 参数量: {param_count:,}")

    print("\n[OK] Regressor 测试通过")
