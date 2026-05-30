"""
KM3T 影像特征提取模块 (CT Image Feature Extractor)
==================================================

基于 PyTorch 的 3D-CNN 架构，将 DICOM CT 影像序列编码为固定维度特征向量。

支持的模型架构 (通过 model_type 参数切换):
    - "basic3d"    : 基础 3D-CNN (3层 3D卷积 + MaxPool3D + BatchNorm3D)
    - "resnet3d"   : 3D ResNet-18 变体 (残差连接，推荐)
    - "densenet3d" : 3D DenseNet 变体 (稠密连接，参数效率高)

输入:
    x : Tensor, shape = (batch_size, 1, depth, 512, 512)
        - 预处理后的 CT 序列，已做窗口化和归一化

输出:
    feature : Tensor, shape = (batch_size, out_dim), default out_dim=1024

使用示例:
    >>> from models.feature import CTImageEncoder
    >>>
    >>> # 基础 3D-CNN
    >>> model = CTImageEncoder(model_type="basic3d", in_channels=1, out_dim=1024)
    >>> ct_feat = model(ct_tensor)  # (4, 1, 32, 512, 512) -> (4, 1024)
    >>>
    >>> # 3D ResNet (推荐用于医学影像)
    >>> model = CTImageEncoder(model_type="resnet3d", in_channels=1, out_dim=1024)
    >>>
    >>> # 3D DenseNet (参数更少，适合小数据集)
    >>> model = CTImageEncoder(model_type="densenet3d", in_channels=1, out_dim=1024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 基础组件: 3D 卷积块
# ============================================================================

class Conv3DBlock(nn.Module):
    """
    标准 3D 卷积块: Conv3D -> BatchNorm3D -> ReLU -> MaxPool3D

    这是所有 3D-CNN 架构的基础构建单元。
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, pool_size: int = 2):
        """
        参数:
            in_channels  : 输入通道数
            out_channels : 输出通道数
            kernel_size  : 卷积核尺寸，默认 3 (3x3x3)
            stride       : 卷积步长，默认 1
            padding      : 填充大小，默认 1 (保持空间尺寸)
            pool_size    : 池化核大小，默认 2 (下采样 2 倍)
        """
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm3d(out_channels)
        self.pool = nn.MaxPool3d(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播:
            x: (B, C_in, D, H, W) -> (B, C_out, D/2, H/2, W/2)
        """
        x = self.conv(x)        # 3D 卷积
        x = self.bn(x)          # 批归一化 (稳定训练)
        x = F.relu(x)           # ReLU 激活 (引入非线性)
        x = self.pool(x)        # 3D 最大池化 (降维 + 保留显著特征)
        return x


# ============================================================================
# 残差块: 用于 ResNet-3D
# ============================================================================

class ResidualBlock3D(nn.Module):
    """
    3D 残差块: 两个 3D 卷积 + 跳跃连接

    跳跃连接 (Skip Connection) 让梯度直接流过，
    缓解深层网络的梯度消失问题，使训练更稳定。
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        """
        参数:
            in_channels  : 输入通道数
            out_channels : 输出通道数
            stride       : 第一个卷积的步长 (用于下采样)
        """
        super().__init__()
        # 两个连续的 3x3x3 卷积
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        # 跳跃连接: 当输入输出通道数或尺寸不匹配时，用 1x1x1 卷积对齐
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x -> conv1 -> bn1 -> relu -> conv2 -> bn2 -> + shortcut -> relu
        """
        residual = self.shortcut(x)          # 跳跃连接分支

        out = self.conv1(x)                  # 第一层卷积
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)                # 第二层卷积
        out = self.bn2(out)

        out = out + residual                 # 残差相加 (核心操作)
        out = F.relu(out)                    # 最终激活
        return out


# ============================================================================
# 稠密块: 用于 DenseNet-3D
# ============================================================================

class DenseLayer3D(nn.Module):
    """
    3D 稠密层: 将前面所有层的输出拼接在一起作为输入

    DenseNet 的核心思想: 每一层都接收前面所有层的特征图，
    增强了特征复用，减少参数量。
    """

    def __init__(self, in_channels: int, growth_rate: int):
        """
        参数:
            in_channels : 输入通道数 (包含前面所有层的拼接)
            growth_rate : 增长率 k，每层新增的特征通道数
        """
        super().__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.conv = nn.Conv3d(in_channels, growth_rate, kernel_size=3,
                              padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入: x 是前面所有层输出的拼接
        输出: growth_rate 个新特征通道
        """
        out = self.bn(x)
        out = F.relu(out)
        out = self.conv(out)
        return out


class DenseBlock3D(nn.Module):
    """
    3D 稠密块: 包含 num_layers 个 DenseLayer3D

    每层输出 growth_rate 个通道，并拼接到后续层的输入中。
    """

    def __init__(self, num_layers: int, in_channels: int, growth_rate: int):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            # 每层的输入 = 初始通道 + 前面各层的 growth_rate 之和
            layer_in = in_channels + i * growth_rate
            self.layers.append(DenseLayer3D(layer_in, growth_rate))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]                         # 保存所有层的输出
        for layer in self.layers:
            # 将当前所有特征拼接在一起
            new_feat = layer(torch.cat(features, dim=1))
            features.append(new_feat)
        return torch.cat(features, dim=1)      # 拼接所有层的输出


# ============================================================================
# 架构 1: 基础 3D-CNN
# ============================================================================

class Basic3DCNN(nn.Module):
    """
    基础 3D-CNN 架构

    结构:
        Conv3DBlock (1→64)  ->  空间下采样 2x
        Conv3DBlock (64→128) ->  空间下采样 4x
        Conv3DBlock (128→256)->  空间下采样 8x
        AdaptiveAvgPool3D     ->  全局平均池化到 (1,1,1)
        Linear                ->  特征投影到 out_dim

    适用于快速实验和基线对比。
    """

    def __init__(self, in_channels: int = 1, out_dim: int = 1024):
        super().__init__()
        # 三层 3D 卷积块，通道数逐步增加
        self.block1 = Conv3DBlock(in_channels, 64)
        self.block2 = Conv3DBlock(64, 128)
        self.block3 = Conv3DBlock(128, 256)

        # 全局自适应平均池化 -> 无论输入尺寸多大，都压缩到 (1,1,1)
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # 全连接层将池化后的特征投影到输出维度
        self.fc = nn.Linear(256, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播:
            x: (B, 1, D, H, W) -> (B, out_dim)
        """
        x = self.block1(x)       # (B, 64,  D/2, H/2, W/2)
        x = self.block2(x)       # (B, 128, D/4, H/4, W/4)
        x = self.block3(x)       # (B, 256, D/8, H/8, W/8)
        x = self.global_pool(x)  # (B, 256, 1, 1, 1)
        x = x.view(x.size(0), -1)  # 展平 (B, 256)
        x = self.fc(x)           # (B, out_dim)
        return x


# ============================================================================
# 架构 2: 3D ResNet-18
# ============================================================================

class ResNet3D(nn.Module):
    """
    3D ResNet-18 架构

    结构:
        Conv3D (7x7x7, stride=2)  ->  初始下采样
        MaxPool3D                  ->  进一步下采样
        ResidualBlock ×2 (64→64)   ->  残差层组 1
        ResidualBlock ×2 (64→128)  ->  残差层组 2 (空间减半)
        ResidualBlock ×2 (128→256) ->  残差层组 3 (空间减半)
        ResidualBlock ×2 (256→512) ->  残差层组 4 (空间减半)
        AdaptiveAvgPool3D          ->  全局平均池化
        Linear                     ->  特征投影到 out_dim

    残差连接使深层网络训练更稳定，推荐作为默认选择。
    """

    def __init__(self, in_channels: int = 1, out_dim: int = 1024):
        super().__init__()
        # 初始 7x7x7 卷积，stride=2 快速下采样
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # 4 组残差块，每组 2 个 ResidualBlock [2,2,2,2] = ResNet-18
        self.layer1 = self._make_layer(64, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, num_blocks=2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512, out_dim)

    def _make_layer(self, in_channels: int, out_channels: int,
                    num_blocks: int, stride: int) -> nn.Sequential:
        """
        构建一组残差块。

        参数:
            num_blocks : 该组包含的残差块数量
            stride     : 第一个残差块的步长 (用于空间下采样)
        """
        layers = []
        # 第一个残差块可能改变通道数和空间尺寸
        layers.append(ResidualBlock3D(in_channels, out_channels, stride))
        # 后续残差块保持通道数和空间尺寸不变
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock3D(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)      # (B, 64,   D/4,  H/4,  W/4)
        x = self.layer2(x)      # (B, 128,  D/8,  H/8,  W/8)
        x = self.layer3(x)      # (B, 256,  D/16, H/16, W/16)
        x = self.layer4(x)      # (B, 512,  D/32, H/32, W/32)

        x = self.global_pool(x)  # (B, 512, 1, 1, 1)
        x = x.view(x.size(0), -1)
        x = self.fc(x)           # (B, out_dim)
        return x


# ============================================================================
# 架构 3: 3D DenseNet
# ============================================================================

class DenseNet3D(nn.Module):
    """
    3D DenseNet 架构 (轻量版)

    结构:
        Conv3D (初始)            -> 基础特征
        DenseBlock (4层, gr=32)  -> 稠密连接块 1
        Transition (压缩)        -> 通道压缩 + 池化
        DenseBlock (4层, gr=32)  -> 稠密连接块 2
        Transition (压缩)        -> 通道压缩 + 池化
        DenseBlock (4层, gr=32)  -> 稠密连接块 3
        AdaptiveAvgPool3D        -> 全局池化
        Linear                   -> 特征投影

    特点: 参数效率高，适合小数据集训练。
    """

    def __init__(self, in_channels: int = 1, growth_rate: int = 32,
                 out_dim: int = 1024):
        super().__init__()
        # 初始卷积 -> 将输入投影到 growth_rate*2 通道
        self.conv1 = nn.Conv3d(in_channels, growth_rate * 2, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(growth_rate * 2)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # 稠密块 + 过渡层 的组合
        num_layers_per_block = 4

        # DenseBlock 1: 输入 growth_rate*2 通道
        self.dense1 = DenseBlock3D(num_layers_per_block, growth_rate * 2, growth_rate)
        num_channels1 = growth_rate * 2 + num_layers_per_block * growth_rate
        self.trans1 = self._transition(num_channels1)

        # DenseBlock 2
        num_channels2 = num_channels1 // 2
        self.dense2 = DenseBlock3D(num_layers_per_block, num_channels2, growth_rate)
        num_channels2_out = num_channels2 + num_layers_per_block * growth_rate
        self.trans2 = self._transition(num_channels2_out)

        # DenseBlock 3
        num_channels3 = num_channels2_out // 2
        self.dense3 = DenseBlock3D(num_layers_per_block, num_channels3, growth_rate)
        num_channels3_out = num_channels3 + num_layers_per_block * growth_rate

        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(num_channels3_out, out_dim)

    def _transition(self, in_channels: int) -> nn.Sequential:
        """
        过渡层: 用 1x1x1 卷积压缩通道数 (减半)，再用平均池化下采样。
        """
        return nn.Sequential(
            nn.BatchNorm3d(in_channels),
            nn.ReLU(),
            nn.Conv3d(in_channels, in_channels // 2, kernel_size=1, bias=False),
            nn.AvgPool3d(kernel_size=2, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)

        x = self.trans1(self.dense1(x))  # 稠密块 + 过渡
        x = self.trans2(self.dense2(x))
        x = self.dense3(x)               # 最后一个稠密块不加过渡

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ============================================================================
# 统一接口: CTImageEncoder
# ============================================================================

class CTImageEncoder(nn.Module):
    """
    CT 影像编码器统一接口

    根据 model_type 参数自动选择底层架构，对外提供统一的 forward 接口。

    支持的 model_type:
        "basic3d"    : Basic3DCNN   - 基础版，快速实验
        "resnet3d"   : ResNet3D     - 残差版，推荐默认 (深层稳定)
        "densenet3d" : DenseNet3D   - 稠密版，小数据集友好

    使用示例:
        >>> encoder = CTImageEncoder(model_type="resnet3d")
        >>> feature = encoder(ct_tensor)  # (B, 1, D, 512, 512) -> (B, 1024)
    """

    def __init__(self, model_type: str = "resnet3d", in_channels: int = 1,
                 out_dim: int = 1024):
        """
        参数:
            model_type  : 架构类型 ("basic3d" | "resnet3d" | "densenet3d")
            in_channels : 输入通道数，CT 灰度图为 1
            out_dim     : 输出特征向量维度，默认 1024
        """
        super().__init__()
        self.model_type = model_type
        self.out_dim = out_dim

        # 根据 model_type 实例化对应的底层网络
        if model_type == "basic3d":
            self.backbone = Basic3DCNN(in_channels, out_dim)
        elif model_type == "resnet3d":
            self.backbone = ResNet3D(in_channels, out_dim)
        elif model_type == "densenet3d":
            self.backbone = DenseNet3D(in_channels, out_dim)
        else:
            raise ValueError(
                f"不支持的 model_type: '{model_type}'。"
                f"请选择: 'basic3d', 'resnet3d', 'densenet3d'"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播: 提取 CT 影像特征向量

        参数:
            x : (B, C, D, H, W) 预处理后的 CT 序列张量

        返回:
            feature : (B, out_dim) 影像特征向量，已准备好传入融合模块
        """
        return self.backbone(x)


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CTImageEncoder 模块测试")
    print("=" * 60)

    # 模拟输入: batch=2, 单通道, 深度32, 高512, 宽512
    dummy_ct = torch.randn(2, 1, 32, 512, 512)
    print(f"\n模拟输入 shape: {dummy_ct.shape}")

    for arch in ["basic3d", "resnet3d", "densenet3d"]:
        model = CTImageEncoder(model_type=arch, out_dim=1024)
        feat = model(dummy_ct)
        param_count = sum(p.numel() for p in model.parameters())
        print(f"\n{arch:12s} | 输出 shape: {feat.shape} | 参数量: {param_count:,}")
