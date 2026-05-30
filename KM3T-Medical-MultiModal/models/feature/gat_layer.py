"""
KM3T 化验特征提取模块 (Lab Feature Extractor with GAT)
======================================================

基于图注意力网络 (Graph Attention Network, GAT) 的化验指标特征编码器。

核心思想:
    将每项化验指标 (WBC, CRP, Oxygen...) 视为图中的节点，
    通过自注意力机制学习指标之间的交互关系，
    最终聚合得到患者整体化验特征向量。

图构建方式 (通过 graph_type 参数切换):
    - "correlation" : 基于特征相关矩阵 + 阈值构建邻接矩阵
    - "knn"         : K 近邻图 (特征空间中的 K 个最相似邻居)
    - "full"        : 全连接图 (所有节点两两相连)

输入:
    x : Tensor, shape = (batch_size, num_features)
        - 预处理后的化验指标 (已做 StandardScaler 归一化)
        - num_features 对应 lab_data.csv 中的 features (排除 id 和 label)

输出:
    feature : Tensor, shape = (batch_size, out_dim), default out_dim=256

使用示例:
    >>> from models.feature import LabGATEncoder
    >>>
    >>> # 默认 GAT 编码器
    >>> encoder = LabGATEncoder(in_dim=6, hidden_dim=128, out_dim=256, heads=4)
    >>> lab_feat = encoder(lab_tensor)  # (4, 6) -> (4, 256)
    >>>
    >>> # 全连接图 + 8 注意力头
    >>> encoder = LabGATEncoder(in_dim=6, graph_type="full", heads=8)

参考:
    Veličković et al., "Graph Attention Networks", ICLR 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 图构建模块
# ============================================================================

class GraphBuilder:
    """
    将表格型化验数据转换为图结构 (邻接矩阵)

    不同的 graph_type 对应不同的建图策略。
    所有方法都返回归一化的邻接矩阵 A ∈ [0, 1]^(N×N)。
    """

    @staticmethod
    def build_correlation_graph(features: torch.Tensor,
                                threshold: float = 0.5) -> torch.Tensor:
        """
        基于特征间皮尔逊相关系数构建图。

        步骤:
            1. 计算特征矩阵的相关系数矩阵
            2. 取绝对值 (正负相关都保留)
            3. 用阈值过滤弱相关边

        参数:
            features : (num_features, batch_size) 或 (batch_size, num_features)
            threshold: 相关度阈值，低于此值的边被裁剪

        返回:
            adj : (batch_size, num_features, num_features) 邻接矩阵
        """
        # 转置为 (num_features, batch_size) 格式计算特征间相关
        if features.dim() == 2:
            ft = features.T  # (num_features, B)
        else:
            ft = features

        # 计算相关系数矩阵
        ft_centered = ft - ft.mean(dim=1, keepdim=True)
        cov = ft_centered @ ft_centered.T / (ft.size(1) - 1)
        std = ft_centered.std(dim=1)
        std_mat = std.unsqueeze(0) * std.unsqueeze(1)
        std_mat = std_mat.clamp(min=1e-8)          # 防止除零
        corr = cov / std_mat                        # Pearson 相关系数

        # 取绝对值 + 阈值过滤
        adj = corr.abs()
        adj[adj < threshold] = 0

        # 自连接 (每个节点保留自身信息)
        adj = adj + torch.eye(adj.size(0), device=adj.device)

        # 对称归一化: D^(-1/2) * A * D^(-1/2)
        deg = adj.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        adj_norm = deg_inv_sqrt.unsqueeze(0) * adj * deg_inv_sqrt.unsqueeze(1)

        return adj_norm

    @staticmethod
    def build_knn_graph(features: torch.Tensor, k: int = 3) -> torch.Tensor:
        """
        基于特征空间的 K 近邻图。

        步骤:
            1. 将特征矩阵转置，在特征维度上计算成对距离
               (batch_size, num_features) → 转置 → (num_features, batch_size)
            2. 计算 num_features 个特征之间的欧氏距离 → (N, N)
            3. 每个特征节点取 K 个最近邻居
            4. 用高斯核将距离转为相似度

        参数:
            features : (batch_size, num_features) 每列是一个特征在所有患者上的取值
            k        : 邻居数量

        返回:
            adj : (num_features, num_features) 特征节点邻接矩阵
        """
        # 转置: 在特征维度(N)上计算距离，不是在批次(B)上
        # features: (B, N) -> ft: (N, B)
        ft = features.T  # (N, B)
        N = ft.size(0)

        # 计算特征间成对欧氏距离
        # ||fi - fj||^2 = ||fi||^2 + ||fj||^2 - 2*fi·fj
        sq_norm = (ft ** 2).sum(dim=1, keepdim=True)  # (N, 1)
        dist = sq_norm + sq_norm.T - 2 * (ft @ ft.T)   # (N, N)
        dist = dist.clamp(min=0).sqrt()

        adj = torch.zeros(N, N, device=features.device)
        for i in range(N):
            # 找到距离最近的 K 个邻居 (排除自身)
            _, indices = dist[i].topk(min(k + 1, N), largest=False)
            neighbors = indices[indices != i][:k]

            if len(neighbors) == 0:
                continue

            # 高斯核相似度
            sigma = dist[i, neighbors].std() + 1e-6
            weights = torch.exp(-dist[i, neighbors] ** 2 / (2 * sigma ** 2))
            adj[i, neighbors] = weights / weights.sum()

        return adj

    @staticmethod
    def build_full_graph(num_features: int, device: torch.device = None) -> torch.Tensor:
        """
        全连接图: 所有节点两两相连，权重均匀。

        适用于特征数量少 (< 20) 且希望模型自行学习边权重的场景。

        返回:
            adj : (num_features, num_features) 全连接归一化邻接矩阵
        """
        adj = torch.ones(num_features, num_features, device=device) / num_features
        return adj


# ============================================================================
# GAT 层
# ============================================================================

class GATLayer(nn.Module):
    """
    单层图注意力网络 (GAT)

    对每个节点 i，计算其与邻居节点 j 的注意力权重 α_ij，
    然后对邻居特征加权求和，得到节点 i 的新表示。

    公式:
        e_ij = LeakyReLU(a^T · [W·h_i || W·h_j])   (注意力分数)
        α_ij = softmax_j(e_ij)                       (归一化注意力权重)
        h_i' = σ( Σ_j α_ij · W·h_j )                (特征聚合)

    支持多头注意力 (Multi-Head): 多个独立的注意力机制并行，
    最后拼接或平均各头输出。
    """

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4,
                 dropout: float = 0.2, concat: bool = True):
        """
        参数:
            in_dim    : 输入特征维度
            out_dim   : 每个注意力头的输出维度
            num_heads : 注意力头数量 (多头 = 更丰富的特征交互)
            dropout   : Dropout 比率 (正则化)
            concat    : True=拼接各头输出, False=平均各头输出
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.concat = concat

        # 线性变换矩阵 W: (num_heads, in_dim, out_dim)
        self.W = nn.Parameter(torch.empty(num_heads, in_dim, out_dim))
        nn.init.xavier_uniform_(self.W)

        # 注意力向量 a: (num_heads, 2 * out_dim, 1)
        # 前半对应节点 i，后半对应节点 j
        self.a = nn.Parameter(torch.empty(num_heads, 2 * out_dim, 1))
        nn.init.xavier_uniform_(self.a)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x   : (batch_size, num_nodes, in_dim) 节点特征
            adj : (batch_size, num_nodes, num_nodes) 邻接矩阵

        返回:
            out : (batch_size, num_nodes, out_dim * num_heads) 如果 concat=True
                  (batch_size, num_nodes, out_dim)              如果 concat=False
        """
        B, N, _ = x.shape

        # ---- Step 1: 线性变换 ----
        # x: (B, N, in_dim) @ W: (H, in_dim, out_dim) -> (H, B, N, out_dim)
        x_transformed = torch.einsum('bni,hio->hbno', x, self.W)

        # ---- Step 2: 计算注意力分数 ----
        # 对每个节点 i 和 j，计算注意力分数 e_ij
        # a_l: (H, out_dim, 1) — 用于源节点 i
        # a_r: (H, out_dim, 1) — 用于目标节点 j
        a_l = self.a[:, :self.out_dim, :]   # (H, out_dim, 1)
        a_r = self.a[:, self.out_dim:, :]   # (H, out_dim, 1)

        # a_i: (H, B, N, 1) — 每个源节点的注意力分数
        a_i = torch.einsum('hbno,hoi->hbni', x_transformed, a_l)
        # a_j: (H, B, N, 1) — 每个目标节点的注意力分数
        a_j = torch.einsum('hbno,hoi->hbni', x_transformed, a_r)

        # e: (H, B, N, N) — 通过广播得到所有节点对的分数
        e = self.leaky_relu(a_i + a_j.transpose(-2, -1))

        # ---- Step 3: Masked Softmax ----
        # 只对邻接矩阵中有边的节点对计算注意力
        # adj: (B, N, N) -> (1, B, N, N)
        adj_expanded = adj.unsqueeze(0)
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj_expanded > 0, e, zero_vec)
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)

        # ---- Step 4: 加权聚合 ----
        # (H, B, N, N) @ (H, B, N, O) -> (H, B, N, O)
        out = torch.einsum('hbnm,hbmo->hbno', attention, x_transformed)
        out = F.elu(out)  # ELU 激活 (论文推荐)

        # ---- Step 5: 多头输出处理 ----
        if self.concat:
            # 拼接: (H, B, N, O) -> (B, N, H*O)
            out = out.permute(1, 2, 0, 3).contiguous()
            out = out.view(B, N, self.num_heads * self.out_dim)
        else:
            # 平均: (H, B, N, O) -> (B, N, O)
            out = out.mean(dim=0)

        return out


# ============================================================================
# GAT 编码器
# ============================================================================

class LabGATEncoder(nn.Module):
    """
    化验指标 GAT 编码器

    将化验指标值编码为固定维度特征向量。

    流程图:
        化验数据 (B, num_features)
          │
          ▼
        图构建 (correlation/knn/full)
          │
          ▼
        GAT Layer 1  (多头注意力, 学习指标间交互)
          │
          ▼
        GAT Layer 2  (可选, 堆叠加深)
          │
          ▼
        图读出 (Readout: mean/max/add)
          │
          ▼
        特征向量 (B, out_dim)

    使用示例:
        >>> encoder = LabGATEncoder(
        ...     in_dim=6,          # WBC, CRP, Oxygen 等 6 个特征
        ...     hidden_dim=128,
        ...     out_dim=256,
        ...     heads=4,
        ...     num_layers=2,
        ...     graph_type="correlation"
        ... )
        >>> lab_feat = encoder(lab_tensor)  # (B, 6) -> (B, 256)
    """

    def __init__(self, in_dim: int = 6, hidden_dim: int = 128,
                 out_dim: int = 256, heads: int = 4, num_layers: int = 2,
                 graph_type: str = "correlation", dropout: float = 0.2,
                 readout: str = "mean"):
        """
        参数:
            in_dim      : 输入特征维度 (化验指标数量)
            hidden_dim   : GAT 隐藏层维度 (每头)
            out_dim     : 最终输出特征向量维度
            heads       : 注意力头数量
            num_layers  : GAT 层数 (1 或 2)
            graph_type  : 图构建方式 "correlation" | "knn" | "full"
            dropout     : Dropout 比率
            readout     : 图读出方式 "mean" | "max" | "add"
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.graph_type = graph_type
        self.readout = readout

        # ---- 图构建器 ----
        self.graph_builder = GraphBuilder()

        # ---- 特征投影 (将标量特征投影到 hidden_dim 以便 GAT 处理) ----
        self.input_proj = nn.Linear(1, hidden_dim)

        # ---- GAT 层 ----
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            if i == 0:
                # 第一层: 输入 hidden_dim，输出 hidden_dim
                # 中间层用 concat 增加表达力，最后一层用 mean 做降维
                self.gat_layers.append(
                    GATLayer(hidden_dim, hidden_dim, heads,
                             dropout=dropout, concat=not is_last)
                )
            else:
                # 后续层: 输入=上一层的输出维度
                prev_dim = hidden_dim * heads  # 上一层 concat 后的维度
                self.gat_layers.append(
                    GATLayer(prev_dim, hidden_dim, heads,
                             dropout=dropout, concat=not is_last)
                )

        # ---- 图读出后的投影 ----
        # 计算最后一层 GAT 的输出维度
        # 单层: concat=True  → 输出 = hidden_dim * heads
        # 多层: 最后一层 concat=False → 输出 = hidden_dim
        if num_layers == 1:
            readout_in_dim = hidden_dim * heads
        else:
            readout_in_dim = hidden_dim
        self.output_proj = nn.Linear(readout_in_dim, out_dim)

        self.dropout = nn.Dropout(dropout)

    def _build_graph(self, x: torch.Tensor) -> torch.Tensor:
        """
        根据 graph_type 构建邻接矩阵。

        参数:
            x : (batch_size, num_features) 化验数据

        返回:
            adj : (batch_size, num_features, num_features) 归一化邻接矩阵
        """
        B, N = x.shape

        if self.graph_type == "correlation":
            # 基于特征相关矩阵建图 (共享同一张图)
            adj_single = self.graph_builder.build_correlation_graph(x, threshold=0.3)
            adj = adj_single.unsqueeze(0).repeat(B, 1, 1)

        elif self.graph_type == "knn":
            # KNN 图基于特征间距离 (共享同一张图)
            adj_single = self.graph_builder.build_knn_graph(x, k=3)
            adj = adj_single.unsqueeze(0).repeat(B, 1, 1)

        elif self.graph_type == "full":
            # 全连接图
            adj_single = self.graph_builder.build_full_graph(N, x.device)
            adj = adj_single.unsqueeze(0).repeat(B, 1, 1)

        else:
            raise ValueError(f"不支持的 graph_type: '{self.graph_type}'")

        return adj

    def _readout(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        图读出: 将所有节点特征聚合为单个图级特征向量。

        参数:
            node_features : (B, num_nodes, hidden_dim)

        返回:
            graph_feature : (B, hidden_dim)
        """
        if self.readout == "mean":
            return node_features.mean(dim=1)
        elif self.readout == "max":
            return node_features.max(dim=1).values
        elif self.readout == "add":
            return node_features.sum(dim=1)
        else:
            raise ValueError(f"不支持的 readout: '{self.readout}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播: 从化验数据提取特征向量

        参数:
            x : (batch_size, num_features) 归一化后的化验指标值

        返回:
            feature : (batch_size, out_dim) 化验特征向量，已准备好传入融合模块
        """
        B, N = x.shape

        # ---- Step 1: 构建图 ----
        adj = self._build_graph(x)

        # ---- Step 2: 特征投影 ----
        # (B, N) -> (B, N, 1) -> 投影 -> (B, N, hidden_dim)
        node_feat = self.input_proj(x.unsqueeze(-1))
        node_feat = self.dropout(node_feat)

        # ---- Step 3: GAT 消息传递 ----
        for gat in self.gat_layers:
            node_feat = gat(node_feat, adj)
            node_feat = self.dropout(F.elu(node_feat))

        # ---- Step 4: 图读出 ----
        graph_feat = self._readout(node_feat)  # (B, readout_dim)

        # ---- Step 5: 输出投影 ----
        feature = self.output_proj(graph_feat)  # (B, out_dim)

        return feature


# ============================================================================
# 快速测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LabGATEncoder 模块测试")
    print("=" * 60)

    # 模拟输入: batch=4, 6 个化验指标
    dummy_lab = torch.randn(4, 6)
    print(f"\n模拟输入 shape: {dummy_lab.shape} (batch=4, features=6)")

    # 测试不同的图构建方式
    for graph in ["correlation", "knn", "full"]:
        encoder = LabGATEncoder(
            in_dim=6, hidden_dim=128, out_dim=256,
            heads=4, num_layers=2, graph_type=graph
        )
        feat = encoder(dummy_lab)
        param_count = sum(p.numel() for p in encoder.parameters())
        print(f"\n{graph:14s} | 输出 shape: {feat.shape} | 参数量: {param_count:,}")

    print("\n[OK] 所有图构建方式测试通过")
