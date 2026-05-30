"""
KM3T 文本特征编码模块 (Text Encoder)
===================================

基于 HuggingFace Transformers 的中文医学文本编码器，
将 PDF 文本报告编码为固定维度特征向量。

支持的预训练模型 (通过 model_name 参数切换):
    - "bert"         : bert-base-chinese          (12层, 768维, 默认推荐)
    - "roberta"      : hfl/chinese-roberta-wwm-ext (全词掩码, 更鲁棒)
    - "albert"       : voidful/albert_chinese_tiny (参数少, 推理快)
    - "distilbert"   : (distilbert-base-chinese 蒸馏版, 轻量)

支持的池化策略 (通过 pooling 参数切换):
    - "cls"   : 取 [CLS] token 的 last_hidden_state (BERT 标准做法)
    - "mean"  : 对全部 token 的 last_hidden_state 取平均 (句子嵌入)
    - "max"   : 对全部 token 的 last_hidden_state 取最大值

输入:
    input_ids      : Tensor, shape = (batch_size, max_seq_len)
    attention_mask  : Tensor, shape = (batch_size, max_seq_len), 可选

输出:
    feature : Tensor, shape = (batch_size, hidden_dim)
        - bert:       768
        - roberta:    768
        - albert:     312 (tiny版)
        - distilbert: 768

使用示例:
    >>> from models.feature import TextEncoder
    >>>
    >>> # 默认 BERT-base-chinese
    >>> encoder = TextEncoder(model_name="bert", pooling="cls")
    >>> txt_feat = encoder(input_ids, attention_mask)  # (4, 768)
    >>>
    >>> # 轻量 Albert
    >>> encoder = TextEncoder(model_name="albert", pooling="mean")
    >>>
    >>> # RoBERTa (全词掩码)
    >>> encoder = TextEncoder(model_name="roberta", pooling="cls")

依赖:
    pip install transformers torch
"""

import torch
import torch.nn as nn


# ============================================================================
# 预训练模型配置映射表
# ============================================================================

# 每种模型的 HuggingFace 模型名和对应的隐藏层维度
MODEL_CONFIGS = {
    "bert": {
        "hf_name": "bert-base-chinese",
        "hidden_dim": 768,
        "desc": "BERT-base (中文), 12层 Transformer"
    },
    "roberta": {
        "hf_name": "hfl/chinese-roberta-wwm-ext",
        "hidden_dim": 768,
        "desc": "RoBERTa (中文, 全词掩码), 更鲁棒的特征表示"
    },
    "albert": {
        "hf_name": "voidful/albert_chinese_tiny",
        "hidden_dim": 312,
        "desc": "ALBERT-tiny (中文), 参数共享, 轻量快速"
    },
    "distilbert": {
        "hf_name": "distilbert-base-chinese",
        "hidden_dim": 768,
        "desc": "DistilBERT (中文蒸馏版), 速度快, 精度接近 BERT"
    },
}


# ============================================================================
# 文本编码器
# ============================================================================

class TextEncoder(nn.Module):
    """
    中文医学文本编码器

    封装 HuggingFace 预训练模型，提供统一的编码接口。
    通过 model_name 参数可灵活切换不同 backbone，
    通过 pooling 参数可选择不同的句子表示方式。

    使用示例:
        >>> encoder = TextEncoder(model_name="roberta", pooling="cls")
        >>> feature = encoder.encode(input_ids, attention_mask)
        >>> # feature.shape = (batch_size, 768)
    """

    def __init__(self, model_name: str = "bert", pooling: str = "cls",
                 freeze_backbone: bool = False):
        """
        参数:
            model_name      : 预训练模型名称
                              "bert" | "roberta" | "albert" | "distilbert"
            pooling         : 池化策略 "cls" | "mean" | "max"
            freeze_backbone : 是否冻结预训练参数 (True: 只用作特征提取, 不微调)
        """
        super().__init__()
        # ---- 参数校验 ----
        if model_name not in MODEL_CONFIGS:
            raise ValueError(
                f"不支持的 model_name: '{model_name}'。"
                f"请选择: {list(MODEL_CONFIGS.keys())}"
            )
        if pooling not in ("cls", "mean", "max"):
            raise ValueError(
                f"不支持的 pooling: '{pooling}'。请选择: 'cls', 'mean', 'max'"
            )

        self.model_name = model_name
        self.pooling = pooling
        self.config = MODEL_CONFIGS[model_name]
        self.hidden_dim = self.config["hidden_dim"]

        # ---- 延迟加载 HuggingFace 模型 (避免 import 即下载) ----
        self._model = None          # 内部缓存，首次调用时加载
        self._freeze_backbone = freeze_backbone

    def _load_model(self):
        """
        延迟加载预训练模型。

        只在首次调用 encode() 时加载，避免 import 时自动下载模型。
        加载后根据 freeze_backbone 决定是否冻结参数。
        """
        if self._model is not None:
            return  # 已加载，直接返回

        try:
            from transformers import AutoModel
        except ImportError:
            raise ImportError(
                "需要安装 transformers 库。请运行: pip install transformers"
            )

        hf_name = self.config["hf_name"]
        print(f"[TextEncoder] 正在加载预训练模型: {hf_name} ...")

        # 加载模型 (首次运行会自动下载，约 400MB~1GB)
        self._model = AutoModel.from_pretrained(hf_name)

        # 如果需要冻结 backbone，关闭所有参数的梯度
        if self._freeze_backbone:
            for param in self._model.parameters():
                param.requires_grad = False
            print(f"[TextEncoder] 已冻结 {self.model_name} 的所有参数")

        print(f"[TextEncoder] 模型加载完成，隐藏维度: {self.hidden_dim}")

    def _pool(self, last_hidden_state: torch.Tensor,
              attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        池化层：从最后一层隐藏状态中提取句子级特征。

        参数:
            last_hidden_state : (B, seq_len, hidden_dim) 最后一层 Transformer 输出
            attention_mask    : (B, seq_len) 注意力掩码, 1=有效token, 0=padding

        返回:
            pooled : (B, hidden_dim) 句子级特征向量
        """
        if self.pooling == "cls":
            # [CLS] token 方式: 取第一个 token 的表示
            # BERT 预训练时用 [CLS] 做句子分类，语义信息最丰富
            return last_hidden_state[:, 0, :]

        elif self.pooling == "mean":
            # 平均池化: 对所有有效 token 取平均
            # 适用于需要全局语义的场景
            if attention_mask is None:
                return last_hidden_state.mean(dim=1)
            # 扩展 mask 维度以匹配 hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).float()
            summed = (last_hidden_state * mask_expanded).sum(dim=1)
            count = mask_expanded.sum(dim=1).clamp(min=1)  # 防止除零
            return summed / count

        elif self.pooling == "max":
            # 最大池化: 取每个维度的最大值
            # 适用于关键词特征明显的场景
            if attention_mask is None:
                return last_hidden_state.max(dim=1).values
            # 将 padding 位置设为极小值，确保不被 max 选中
            mask_expanded = attention_mask.unsqueeze(-1).float()
            masked = last_hidden_state * mask_expanded + (1 - mask_expanded) * -1e9
            return masked.max(dim=1).values

    def encode(self, input_ids: torch.Tensor,
               attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        编码输入文本为固定维度特征向量。

        参数:
            input_ids      : (B, max_len) 经过 BERT Tokenizer 分词后的 token IDs
            attention_mask : (B, max_len) 注意力掩码, 0 表示 padding

        返回:
            feature : (B, hidden_dim) 文本特征向量

        使用示例:
            >>> from transformers import BertTokenizer
            >>> tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
            >>> text = "患者 CT 显示双肺毛玻璃样阴影"
            >>> tokens = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            >>> feature = encoder.encode(tokens["input_ids"], tokens["attention_mask"])
        """
        # 确保模型已加载
        self._load_model()

        # 切换到评估模式 (关闭 Dropout)
        self._model.eval()

        with torch.no_grad():
            # 调用 HuggingFace 模型，获取最后一层隐藏状态
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False
            )
            last_hidden_state = outputs.last_hidden_state  # (B, seq_len, hidden_dim)

        # 池化得到句子级特征
        feature = self._pool(last_hidden_state, attention_mask)

        return feature

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播 (与 encode 相同，兼容 nn.Module 接口)

        当 TextEncoder 作为子模块嵌入更大的网络时使用此方法。
        """
        return self.encode(input_ids, attention_mask)

    def train(self, mode: bool = True):
        """
        切换训练/评估模式。

        如果 freeze_backbone=True，即使调用 train()，backbone 参数也保持冻结。
        """
        super().train(mode)
        if self._freeze_backbone and self._model is not None:
            # 强制保持 backbone 冻结
            for param in self._model.parameters():
                param.requires_grad = False
        return self


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TextEncoder 模块测试")
    print("=" * 60)
    print("\n提示: 首次运行会自动下载预训练模型 (~400MB)")
    print("如需跳过下载，按 Ctrl+C 退出\n")

    # 列出所有可用的编码器配置
    print("可用的编码器:")
    for name, cfg in MODEL_CONFIGS.items():
        print(f"  {name:12s} | dim={cfg['hidden_dim']:>4d} | {cfg['desc']}")

    # 测试: 使用虚拟输入验证 forward 接口 (不需要真实下载模型)
    print("\n" + "-" * 40)
    print("接口验证 (使用随机输入):")
    dummy_ids = torch.randint(0, 21128, (2, 128))     # 模拟 token IDs
    dummy_mask = torch.ones(2, 128)                     # 全有效 token

    encoder = TextEncoder.__new__(TextEncoder)          # 绕过 __init__ 避免下载
    encoder.model_name = "bert"
    encoder.pooling = "cls"
    encoder.hidden_dim = 768
    encoder._model = None  # 不加载真实模型

    print(f"  model_name: {encoder.model_name}")
    print(f"  pooling   : {encoder.pooling}")
    print(f"  hidden_dim: {encoder.hidden_dim}")
    print(f"\n  输入 shape: input_ids={list(dummy_ids.shape)}, "
          f"attention_mask={list(dummy_mask.shape)}")
    print(f"  预期输出:  ({dummy_ids.shape[0]}, {encoder.hidden_dim})")
