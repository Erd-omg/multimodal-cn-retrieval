"""检索工具：批量计算嵌入、余弦相似度、Recall@k / MRR。

说明：本项目检索规模为千级，直接内存算余弦即可；
若要扩展到大库（十万级以上），可替换为 FAISS 建索引（README 有说明）。
"""
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def encode_images(model, processor, image_paths: List[str], device: str,
                  batch_size: int = 32) -> torch.Tensor:
    """批量计算图片嵌入，返回 shape=(N, D) 的【归一化】向量。"""
    model.eval()
    embeddings = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        feat = model.get_image_features(pixel_values=pixel_values)
        feat = feat / feat.norm(dim=-1, keepdim=True)  # L2 归一化，内积=余弦相似度
        embeddings.append(feat.cpu())
    return torch.cat(embeddings, dim=0)


@torch.no_grad()
def encode_texts(model, processor, texts: List[str], device: str,
                 batch_size: int = 64) -> torch.Tensor:
    """批量计算文本嵌入，返回 shape=(M, D) 的【归一化】向量。"""
    model.eval()
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        text_inputs = processor(
            text=batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=52,  # 与 Chinese-CLIP 训练时一致
        )
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        feat = model.get_text_features(**text_inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        embeddings.append(feat.cpu())
    return torch.cat(embeddings, dim=0)


def recall_at_k(sim_matrix: torch.Tensor, k_list=(1, 5, 10)) -> dict:
    """给定相似度矩阵，计算 Recall@k 与 MRR。

    Args:
        sim_matrix: (Q, C)，对角线上的 (i, i) 表示第 i 个查询与第 i 个库项是一对正样本。
                    （即查询与库一一对应）
    Returns:
        {"R@1": .., "R@5": .., "R@10": .., "MRR": ..}
    """
    sim = sim_matrix.numpy()
    q = sim.shape[0]
    if q == 0:
        return {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0, "MRR": 0.0}

    k_max = max(k_list)
    order = np.argsort(-sim, axis=1)[:, :k_max]  # 每个查询得分最高的 k_max 个下标
    gt = np.arange(q)[:, None]                   # 正样本下标 = 行号

    result = {}
    for k in k_list:
        hit = (order[:, :k] == gt).any(axis=1).sum()
        result[f"R@{k}"] = hit / q

    # MRR = 每个查询 1/rank 的均值（只统计命中的查询）
    matched = np.arange(q)[:, None] == order
    ranks = np.argmax(matched, axis=1) + 1        # 正样本所在位置（1 起）
    hit_mask = matched.any(axis=1)
    result["MRR"] = (1.0 / ranks[hit_mask]).sum() / q if q > 0 else 0.0
    return result


def retrieve_topk(query_emb: torch.Tensor, corpus_emb: torch.Tensor, k: int
                  ) -> Tuple[List[int], List[float]]:
    """单条查询向量在库里找 top-k 个最相似的项。

    Returns:
        (下标列表, 相似度列表)，均按相似度降序。
    """
    scores = (query_emb @ corpus_emb.t()).squeeze(0)   # (C,)
    topk = torch.topk(scores, k=k)
    return topk.indices.tolist(), topk.values.tolist()
