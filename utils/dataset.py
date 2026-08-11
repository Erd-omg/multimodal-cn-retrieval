"""数据集工具：读取统一格式 CSV（image_path, text 两列），构造 PyTorch Dataset 与 Collator。

统一 CSV 格式示例（由 data/prepare_data.py 生成）：
    image_path,text
    data/images/00001.jpg,白色短袖T恤 简约百搭
    data/images/00002.jpg,红色连衣裙 夏季新款
"""
from typing import List, Dict

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

# Chinese-CLIP 文本编码器训练时使用的最大文本长度（BERT 结构）
TEXT_MAX_LENGTH = 52


def load_csv(csv_path: str) -> pd.DataFrame:
    """读取标准 CSV（image_path, text），返回 DataFrame。"""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["image_path", "text"]).reset_index(drop=True)
    return df


class ImageTextPairDataset(Dataset):
    """图片-文本对数据集。

    __getitem__ 只返回 (PIL 图, 文本字符串)，真正的编码
    （图片归一化、文本分词）交给 collator 在整批上一次完成，速度更快。
    """

    def __init__(self, csv_path: str):
        self.df = load_csv(csv_path)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        # convert("RGB") 统一通道数，防止个别灰度图报错
        image = Image.open(row["image_path"]).convert("RGB")
        return {"image": image, "text": str(row["text"])}


def make_collator(processor, max_length: int = TEXT_MAX_LENGTH):
    """根据 processor 构造 DataLoader / Trainer 的 collator。

    返回的 dict 包含：pixel_values / input_ids / attention_mask / token_type_ids，
    正好是 ChineseCLIPModel 前向所需的输入。
    """

    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        images = [item["image"] for item in batch]
        texts = [item["text"] for item in batch]
        # 图片与文本分开调用 processor，避免把 max_length 传给图像处理器的兼容问题
        pixel_values = processor(images=images, return_tensors="pt")["pixel_values"]
        text_inputs = processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        return {"pixel_values": pixel_values, **text_inputs}

    return collate
