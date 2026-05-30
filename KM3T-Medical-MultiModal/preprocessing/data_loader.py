"""
KM3T 数据加载器 (Data Loader)
============================

桥接 data/ 目录下的真实数据与 models 层的特征提取网络。
支持三模态数据加载和端到端测试。

数据路径:
    CT 影像 : data/ct_images/series-0000X/image-XXXXX.dcm (49 个 DICOM)
    文本报告: data/text_reports/report_0X.pdf           (2 个 PDF)
    化验指标: data/lab_indicators/lab_data.csv          (5 名患者)

依赖 (按需安装):
    pip install pydicom numpy torch pandas
    pip install PyPDF2           # PDF 文本提取
    pip install scikit-learn     # StandardScaler

使用示例:
    >>> from preprocessing.data_loader import DataLoader
    >>> loader = DataLoader(data_root="data")
    >>> ct_batch = loader.load_ct_images(series="series-00000")   # tensor
    >>> txt_batch = loader.load_text_reports()                     # token IDs
    >>> lab_batch, labels = loader.load_lab_data()                 # tensor
"""

import os
import sys
from typing import Tuple, List, Optional, Dict

import numpy as np

# ============================================================================
# 基础路径处理
# ============================================================================

# 自动检测 data 目录: 相对于本文件 ../data 或从 cwd 查找
def _find_data_root() -> str:
    """自动查找 data 目录。"""
    candidates = [os.path.join(os.getcwd(), "data")]
    try:
        candidates.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
    except NameError:
        pass
    for path in candidates:
        if os.path.isdir(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        f"找不到 data/ 目录 (查找: {candidates}), 请确保在项目根目录运行"
    )


# ============================================================================
# CT 影像加载器
# ============================================================================

class CtDataLoader:
    """
    DICOM CT 影像加载器

    功能:
        - 读取指定序列下的所有 DICOM (.dcm) 文件
        - 按文件名排序 (确保切片顺序正确)
        - 提取像素数组，堆叠为 3D volume
        - 窗口化 (WL/WW) + 归一化 到 [0, 1]
        - 转换为 PyTorch Tensor: (1, D, H, W)

    使用前需安装:
        pip install pydicom
    """

    def __init__(self, ct_root: str, window_level: int = 40,
                 window_width: int = 400, target_size: int = 512):
        """
        参数:
            ct_root     : CT 影像根目录 (如 data/ct_images)
            window_level: 窗位 (WL), 肺部 CT 推荐 40 HU
            window_width: 窗宽 (WW), 肺部 CT 推荐 400 HU
            target_size : 统一缩放到 target_size × target_size
        """
        self.ct_root = ct_root
        self.window_level = window_level
        self.window_width = window_width
        self.target_size = target_size

    def _apply_window(self, pixels: np.ndarray) -> np.ndarray:
        """
        对 CT 像素值做窗口化处理 (Windowing)。

        CT 值的原始范围通常是 -1000 ~ 3000 HU，
        窗口化将关注范围 (如肺部 -160 ~ 240 HU) 映射到 [0, 1]，
        增强软组织对比度，抑制骨骼和空气的干扰。

        公式:
            lower = WL - WW/2
            upper = WL + WW/2
            pixels = clip((pixels - lower) / (upper - lower), 0, 1)
        """
        lower = self.window_level - self.window_width / 2
        upper = self.window_level + self.window_width / 2

        pixels = (pixels - lower) / (upper - lower)
        pixels = np.clip(pixels, 0.0, 1.0)
        return pixels

    def load_single(self, dcm_path: str) -> np.ndarray:
        """加载单个 DICOM 文件的像素数组。"""
        try:
            import pydicom
        except ImportError:
            raise ImportError("需要安装 pydicom: pip install pydicom")

        ds = pydicom.dcmread(dcm_path)
        pixels = ds.pixel_array.astype(np.float32)

        # 如果 DICOM 包含 RescaleSlope/Intercept，转换为 HU 值
        rescale_slope = getattr(ds, "RescaleSlope", 1.0)
        rescale_intercept = getattr(ds, "RescaleIntercept", 0.0)
        if rescale_slope != 1.0 or rescale_intercept != 0.0:
            pixels = pixels * rescale_slope + rescale_intercept

        return pixels

    def load_series(self, series_name: str,
                    max_slices: int = None) -> np.ndarray:
        """
        加载一个序列的所有 DICOM 切片，堆叠为 3D volume。

        参数:
            series_name: 序列名 (如 "series-00000")
            max_slices : 最多加载切片数 (None=全部)

        返回:
            volume : (D, H, W) 3D numpy 数组, 已窗口化+归一化
        """
        series_dir = os.path.join(self.ct_root, series_name)

        if not os.path.isdir(series_dir):
            raise FileNotFoundError(f"序列目录不存在: {series_dir}")

        # 获取所有 .dcm 文件并排序
        dcm_files = sorted([
            f for f in os.listdir(series_dir)
            if f.endswith(".dcm")
        ])

        if not dcm_files:
            raise FileNotFoundError(f"序列 {series_name} 中没有 DICOM 文件")

        if max_slices:
            dcm_files = dcm_files[:max_slices]

        print(f"[CT Loader] 正在加载 {series_name} ({len(dcm_files)} 个切片)...")

        slices = []
        for i, fname in enumerate(dcm_files):
            fpath = os.path.join(series_dir, fname)
            try:
                slc = self.load_single(fpath)
                slices.append(slc)
            except Exception as e:
                # 标准输出流不支持非 ascii，跳过无法读取的文件
                print(f"  [警告] 跳过 {fname}: {e}")

        if not slices:
            raise RuntimeError(f"无法加载序列 {series_name} 的任何切片")

        # 堆叠为 3D volume: (D, H, W)
        volume = np.stack(slices, axis=0)

        # 窗口化处理
        volume = self._apply_window(volume)

        # 统一尺寸 (简单的中心裁剪或双线性缩放)
        if self.target_size:
            volume = self._resize_volume(volume, self.target_size)

        print(f"  volume shape: {volume.shape}, "
              f"range: [{volume.min():.3f}, {volume.max():.3f}]")

        return volume

    def _resize_volume(self, volume: np.ndarray,
                       target_size: int) -> np.ndarray:
        """将 volume 的 (H, W) 缩放到 target_size。"""
        if volume.shape[1] == target_size and volume.shape[2] == target_size:
            return volume

        # 尝试用 cv2 或 PIL，都没有则用 numpy 简单裁剪/填充
        try:
            import cv2
            resized = []
            for slc in volume:
                resized.append(cv2.resize(slc, (target_size, target_size)))
            return np.stack(resized, axis=0)
        except ImportError:
            pass

        try:
            from PIL import Image
            resized = []
            for slc in volume:
                img = Image.fromarray((slc * 255).astype(np.uint8))
                img = img.resize((target_size, target_size), Image.BILINEAR)
                resized.append(np.array(img).astype(np.float32) / 255.0)
            return np.stack(resized, axis=0)
        except ImportError:
            pass

        # 回退: 中心裁剪或零填充
        h, w = volume.shape[1], volume.shape[2]
        if h > target_size:
            start = (h - target_size) // 2
            volume = volume[:, start:start+target_size, start:start+target_size]
        elif h < target_size:
            pad = (target_size - h) // 2
            volume = np.pad(volume, ((0, 0), (pad, pad), (pad, pad)))
        return volume


# ============================================================================
# 文本报告加载器
# ============================================================================

class TextDataLoader:
    """
    PDF 文本报告加载器

    功能:
        - 读取 PDF 文件，提取原始文本
        - 简单分词 (按字符 / 按 jieba 分词)
        - 转换为 BERT Tokenizer 可用的格式

    使用前需安装:
        pip install PyPDF2
        (可选) pip install jieba   # 中文分词
    """

    def __init__(self, text_root: str):
        """
        参数:
            text_root : 文本报告根目录 (如 data/text_reports)
        """
        self.text_root = text_root

    def extract_text(self, pdf_filename: str) -> str:
        """
        从 PDF 文件中提取纯文本。

        参数:
            pdf_filename : PDF 文件名 (如 "report_01.pdf")

        返回:
            text : 提取的文本字符串
        """
        fpath = os.path.join(self.text_root, pdf_filename)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"PDF 文件不存在: {fpath}")

        print(f"\n[Text Loader] 正在提取 PDF: {pdf_filename}")

        # ---- 方案 1: PyPDF2 ----
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(fpath)
            text_parts = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            text = "\n".join(text_parts)
            if text.strip():
                print(f"  (PyPDF2) 提取成功: {len(text)} 字符, {len(reader.pages)} 页")
                return text
        except ImportError:
            pass
        except Exception as e:
            print(f"  [警告] PyPDF2 提取失败: {e}")

        # ---- 方案 2: pdfplumber ----
        try:
            import pdfplumber
            with pdfplumber.open(fpath) as pdf:
                text_parts = []
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                text = "\n".join(text_parts)
                if text.strip():
                    print(f"  (pdfplumber) 提取成功: {len(text)} 字符")
                    return text
        except ImportError:
            pass
        except Exception as e:
            print(f"  [警告] pdfplumber 提取失败: {e}")

        # ---- 方案 3: 从 PDF 原始字节中暴力提取可读字符串 (兜底) ----
        print("  [兜底] 使用原始字节提取文本...")
        with open(fpath, "rb") as f:
            raw = f.read()

        # 尝试提取 PDF stream 中的文本
        text = self._extract_text_fallback(raw)
        print(f"  (fallback) 提取: {len(text)} 字符")
        return text

    def _extract_text_fallback(self, raw_bytes: bytes) -> str:
        """
        兜底方案: 从 PDF 原始字节中提取可打印字符序列。
        不是完美的 PDF 解析，但能拿到一些文本内容。
        """
        import re

        # 尝试 UTF-8 解码
        try:
            text = raw_bytes.decode("utf-8", errors="ignore")
        except Exception:
            text = raw_bytes.decode("latin-1", errors="ignore")

        # 过滤掉 PDF 控制字符，保留中文和 ASCII 可读部分
        # 提取连续可读字符段 (中文字符 + ASCII 字母/数字/标点)
        chunks = re.findall(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffefa-zA-Z0-9\s,.;:!?()\[\]{}\-+=*/<>@#$%^&]+', text)
        readable = " ".join(ch for ch in chunks if len(ch) > 2)

        return readable

    def load_all(self) -> Dict[str, str]:
        """
        加载所有 PDF 报告的文本。

        返回:
            reports : {filename: text} 字典
        """
        reports = {}
        for fname in sorted(os.listdir(self.text_root)):
            if fname.endswith(".pdf"):
                try:
                    text = self.extract_text(fname)
                    reports[fname] = text
                    # 打印文本片段预览
                    preview = text[:200].replace("\n", " ")
                    print(f"  预览: {preview}...")
                except Exception as e:
                    print(f"  [错误] 无法处理 {fname}: {e}")
        return reports

    def tokenize_for_bert(self, text: str, tokenizer_name: str = "bert-base-chinese",
                          max_length: int = 512) -> Dict[str, "torch.Tensor"]:
        """
        使用 BERT Tokenizer 将文本转为模型输入。

        参数:
            text           : 原始文本
            tokenizer_name : HuggingFace tokenizer 名称
            max_length     : 最大 token 长度

        返回:
            tokens : {"input_ids": Tensor, "attention_mask": Tensor}
        """
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError("需要安装 transformers: pip install transformers")

        print(f"  [Tokenizer] 加载 {tokenizer_name} ...")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

        encoded = tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        print(f"  tokenized: input_ids shape={list(encoded['input_ids'].shape)}, "
              f"max_length={max_length}")

        return {"input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"]}


# ============================================================================
# 化验数据加载器
# ============================================================================

class LabDataLoader:
    """
    CSV 化验数据加载器

    功能:
        - 读取 CSV 文件
        - 特征/标签分离
        - StandardScaler 归一化
        - 转换为 PyTorch Tensor

    CSV 格式 (lab_data.csv):
        id, age, wbc, crp, oxygen, survival_days, label
        ...
    """

    # 特征列名 (排除 id / survival_days / label)
    FEATURE_COLS = ["age", "wbc", "crp", "oxygen"]
    LABEL_COL = "label"
    REGRESSION_COL = "survival_days"

    def __init__(self, csv_path: str):
        """
        参数:
            csv_path : CSV 文件路径 (如 data/lab_indicators/lab_data.csv)
        """
        self.csv_path = csv_path
        self.scaler = None           # StandardScaler 实例 (fit 后可用)

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        加载 CSV 并分离特征/标签。

        返回:
            features          : (N, num_features) 化验特征
            labels            : (N,) 分类标签 (0/1)
            survival_days     : (N,) 生存天数
            patient_ids       : (N,) 患者 ID
        """
        print(f"\n[Lab Loader] 正在加载: {self.csv_path}")

        df = self._read_csv()
        print(f"  读取: {len(df)} 行, {len(df.columns)} 列")
        print(f"  列名: {list(df.columns)}")

        # 提取各列
        patient_ids = df["id"].values.astype(np.int64)
        features = df[self.FEATURE_COLS].values.astype(np.float32)
        labels = df[self.LABEL_COL].values.astype(np.float32)
        survival_days = df[self.REGRESSION_COL].values.astype(np.float32)

        print(f"  患者 ID: {patient_ids.tolist()}")
        print(f"  特征 shape: {features.shape}")
        print(f"  标签分布: 阳性={int(labels.sum())}, 阴性={int(len(labels) - labels.sum())}")

        return features, labels, survival_days, patient_ids

    def _read_csv(self):
        """读取 CSV，自动适配编码。"""
        try:
            import pandas as pd
            return pd.read_csv(self.csv_path)
        except ImportError:
            pass

        # 没有 pandas，手动解析 CSV
        import csv
        rows = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 转换数值列
                converted = {}
                for k, v in row.items():
                    try:
                        converted[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        converted[k] = v
                rows.append(converted)

        # 简单的字典转 DataFrame 模拟
        class SimpleDF:
            def __init__(self, data):
                self._data = data
                self.columns = list(data[0].keys()) if data else []

            def __getitem__(self, key):
                if isinstance(key, list):
                    return np.array([[r[k] for k in key] for r in self._data])
                return np.array([r[key] for r in self._data])

            def __len__(self):
                return len(self._data)

        return SimpleDF(rows)

    def normalize(self, features: np.ndarray,
                  fit: bool = True) -> np.ndarray:
        """
        StandardScaler 归一化: 将特征转为均值 0、标准差 1。

        参数:
            features : (N, F) 原始特征
            fit      : True = 计算并保存 mean/std, False = 使用已保存的

        返回:
            normalized : (N, F) 归一化后特征
        """
        try:
            from sklearn.preprocessing import StandardScaler
            if fit or self.scaler is None:
                self.scaler = StandardScaler()
                normalized = self.scaler.fit_transform(features)
                print(f"  [Normalize] mean={self.scaler.mean_}, std={self.scaler.scale_}")
            else:
                normalized = self.scaler.transform(features)
            return normalized.astype(np.float32)
        except ImportError:
            # 手动 StandardScaler
            if fit or self.scaler is None:
                mean = features.mean(axis=0, keepdims=True)
                std = features.std(axis=0, keepdims=True) + 1e-8
                self.scaler = {"mean": mean, "std": std}
            else:
                mean = self.scaler["mean"]
                std = self.scaler["std"]
            normalized = (features - mean) / std
            print(f"  [Normalize] manual scaler, mean={mean.flatten()}, std={std.flatten()}")
            return normalized.astype(np.float32)


# ============================================================================
# 统一 DataLoader 接口
# ============================================================================

class DataLoader:
    """
    KM3T 统一数据加载器

    聚合 CT / 文本 / 化验三种数据加载器，
    提供统一的接口方便端到端测试。

    使用示例:
        >>> loader = DataLoader()
        >>> # CT 影像
        >>> ct_volume = loader.load_ct_volume("series-00000")
        >>> ct_tensor = loader.ct_to_tensor(ct_volume)  # (1, D, 512, 512)
        >>>
        >>> # 文本报告
        >>> reports = loader.load_all_reports()
        >>> tokens = loader.tokenize_text(reports["report_01.pdf"])
        >>>
        >>> # 化验数据
        >>> lab_feat, labels, survival, ids = loader.load_lab()
        >>> lab_feat = loader.normalize_lab(lab_feat)
    """

    def __init__(self, data_root: str = None,
                 window_level: int = 40, window_width: int = 400):
        """
        参数:
            data_root     : data 目录路径 (None=自动检测)
            window_level  : CT 窗位 (肺部推荐 40)
            window_width  : CT 窗宽 (肺部推荐 400)
        """
        if data_root is None:
            data_root = _find_data_root()
        self.data_root = os.path.abspath(data_root)

        # 子加载器
        self.ct_loader = CtDataLoader(
            os.path.join(self.data_root, "ct_images"),
            window_level, window_width
        )
        self.text_loader = TextDataLoader(
            os.path.join(self.data_root, "text_reports")
        )
        self.lab_loader = LabDataLoader(
            os.path.join(self.data_root, "lab_indicators", "lab_data.csv")
        )

        print(f"[DataLoader] data 根目录: {self.data_root}")

    # ---- CT 接口 ----
    def load_ct_volume(self, series: str = "series-00000",
                       max_slices: int = None) -> np.ndarray:
        """加载 CT 序列为 3D volume numpy 数组 (D, H, W)。"""
        return self.ct_loader.load_series(series, max_slices)

    @staticmethod
    def ct_to_tensor(volume: np.ndarray,
                     add_batch: bool = True,
                     add_channel: bool = True) -> "torch.Tensor":
        """
        将 numpy volume 转为 model-ready tensor。

        参数:
            volume      : (D, H, W) numpy 数组
            add_batch   : 是否添加 batch 维度
            add_channel : 是否添加 channel 维度

        返回:
            tensor : (1, 1, D, H, W) 或 (1, D, H, W) 或 (D, H, W)
        """
        import torch
        t = torch.from_numpy(volume).float()
        if add_channel:
            t = t.unsqueeze(0)  # (1, D, H, W)
        if add_batch:
            t = t.unsqueeze(0)  # (1, 1, D, H, W)
        return t

    # ---- 文本接口 ----
    def load_all_reports(self) -> Dict[str, str]:
        """加载所有 PDF 报告文本。"""
        return self.text_loader.load_all()

    def tokenize_text(self, text: str,
                      tokenizer_name: str = "bert-base-chinese",
                      max_length: int = 512) -> Dict[str, "torch.Tensor"]:
        """对文本做 BERT Tokenization。"""
        return self.text_loader.tokenize_for_bert(text, tokenizer_name, max_length)

    # ---- 化验接口 ----
    def load_lab(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """加载化验数据: (features, labels, survival_days, patient_ids)。"""
        return self.lab_loader.load()

    def normalize_lab(self, features: np.ndarray,
                      fit: bool = True) -> np.ndarray:
        """对化验特征做 StandardScaler 归一化。"""
        return self.lab_loader.normalize(features, fit)

    @staticmethod
    def lab_to_tensor(features: np.ndarray,
                      labels: np.ndarray = None) -> Tuple["torch.Tensor", ...]:
        """
        将 numpy 化验数据转为 tensor。

        返回:
            feat_tensor : (N, F)
            label_tensor: (N,) 可选
        """
        import torch
        feat_t = torch.from_numpy(features).float()
        if labels is not None:
            label_t = torch.from_numpy(labels).float()
            return feat_t, label_t
        return feat_t


# ============================================================================
# 端到端测试入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("KM3T DataLoader 端到端测试")
    print("=" * 65)

    # ---- 1. 初始化 ----
    loader = DataLoader()

    # ---- 2. CT 影像测试 (仅加载少量切片，避免内存爆炸) ----
    print("\n" + "-" * 40)
    print("2. CT 影像加载测试")
    print("-" * 40)
    try:
        ct_vol = loader.load_ct_volume("series-00000", max_slices=5)
        ct_tensor = loader.ct_to_tensor(ct_vol)
        print(f"  => CT tensor shape: {list(ct_tensor.shape)}")
        print(f"  => dtype: {ct_tensor.dtype}, "
              f"range: [{ct_tensor.min():.3f}, {ct_tensor.max():.3f}]")
    except ImportError as e:
        print(f"  [跳过] {e}")
    except Exception as e:
        print(f"  [错误] {e}")

    # ---- 3. 文本报告测试 ----
    print("\n" + "-" * 40)
    print("3. 文本报告加载测试")
    print("-" * 40)
    try:
        reports = loader.load_all_reports()
        for fname, text in reports.items():
            print(f"  {fname}: {len(text)} 字符")
    except ImportError as e:
        print(f"  [跳过] {e}")
    except Exception as e:
        print(f"  [错误] {e}")

    # ---- 4. 化验数据测试 ----
    print("\n" + "-" * 40)
    print("4. 化验数据加载测试")
    print("-" * 40)
    try:
        features, labels, survival, ids = loader.load_lab()
        print(f"  原始特征:\n{features}")
        normalized = loader.normalize_lab(features)
        print(f"  归一化后:\n{normalized}")
        feat_t, label_t = loader.lab_to_tensor(normalized, labels)
        print(f"  => feature tensor: {list(feat_t.shape)}")
        print(f"  => label tensor: {list(label_t.shape)}, values: {label_t.tolist()}")
    except Exception as e:
        print(f"  [错误] {e}")

    # ---- 5. 端到端: 真实数据 → Models ----
    print("\n" + "-" * 40)
    print("5. 端到端: 化验数据 → LabGATEncoder")
    print("-" * 40)
    try:
        import torch
        from models.feature import LabGATEncoder

        # 真实化验数据 → GAT 编码
        features, labels, survival, ids = loader.load_lab()
        normalized = loader.normalize_lab(features)
        feat_tensor = torch.from_numpy(normalized).float()

        encoder = LabGATEncoder(in_dim=feat_tensor.shape[1], out_dim=256)
        lab_feat = encoder(feat_tensor)
        print(f"  输入: {list(feat_tensor.shape)}")
        print(f"  输出: {list(lab_feat.shape)}")
        print(f"  => 5 名患者的化验特征向量已生成")
    except ImportError as e:
        print(f"  [跳过] {e}")
    except Exception as e:
        print(f"  [错误] {e}")

    print("\n" + "=" * 65)
    print("[OK] DataLoader 测试完成")
    print("=" * 65)
