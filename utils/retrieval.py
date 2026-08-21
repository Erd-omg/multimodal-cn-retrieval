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
        out = model.get_image_features(pixel_values=pixel_values)
        feat = out.pooler_output if hasattr(out, 'pooler_output') else out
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
        out = model.get_text_features(**text_inputs)
        feat = out.pooler_output if hasattr(out, 'pooler_output') else out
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
        MRR 采用业界标准口径：每个查询 1/rank 的均值，未命中 top-k_max 的查询记 0。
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

    # MRR = 每个查询 1/rank 的均值（按总查询数 q 求均值，未命中记 0）。
    # rank 只在前 k_max 名内寻找，超过 k_max 一律视为未命中（1/rank = 0）。
    matched = np.arange(q)[:, None] == order      # (q, k_max) 布尔矩阵
    hit = matched.any(axis=1)                     # 每个查询是否在 top-k_max 内命中
    ranks = np.full(q, np.inf, dtype=np.float64)  # 未命中默认 inf → 1/rank = 0
    ranks[hit] = np.argmax(matched[hit], axis=1) + 1  # 命中位置（1 起）
    result["MRR"] = float((1.0 / ranks).mean()) if q > 0 else 0.0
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


# ════════════════════════════════════════════════════════════════════
# 嵌入空间质量评估（Wang & Isola, ICML 2020）
# 参考: "Understanding Contrastive Representation Learning through
#        Alignment and Uniformity on the Hypersphere"
# ════════════════════════════════════════════════════════════════════

def alignment(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """正样本对的平均 L2 距离平方。

    度量「正样本对在嵌入空间中是否靠近」。值越低 = 对齐越好。

    Args:
        emb1: (N, D) L2 归一化的嵌入矩阵（如图片嵌入）。
        emb2: (N, D) L2 归一化的嵌入矩阵（如对应文本嵌入）。
    Returns:
        alignment 值（非负浮点数）。
    """
    return emb1.sub(emb2).norm(p=2, dim=-1).pow(2).mean().item()


def uniformity(emb: torch.Tensor, t: float = 2.0, max_samples: int = 500,
               seed: int = 42) -> float:
    """嵌入在超球面上的均匀性（log avg pairwise Gaussian kernel）。

    度量「所有嵌入是否均匀覆盖超球面」。值越低 = 均匀性越好。
    如果嵌入塌缩到球面局部区域，uniformity 会显著升高。

    Args:
        emb: (N, D) L2 归一化的嵌入矩阵。
        t:   高斯核温度参数（论文默认 2）。
        max_samples: 参与计算的采样点数（O(n²) 复杂度，超过 500 自动采样）。
        seed: 采样随机种子（默认 42），保证结果可复现。
    Returns:
        uniformity 值（可为负，越低越好）。
    """
    n = emb.shape[0]
    if n < 2:
        return 0.0

    # 超过 max_samples 时随机采样，避免 O(n²) 计算量爆炸
    # 用独立 generator + 固定 seed，避免污染全局随机状态、保证复现
    if n > max_samples:
        gen = torch.Generator(device=emb.device).manual_seed(seed)
        indices = torch.randperm(n, generator=gen, device=emb.device)[:max_samples]
        emb = emb[indices]
        n = emb.shape[0]

    # pairwise L2 距离平方
    dist2 = (emb.unsqueeze(0) - emb.unsqueeze(1)).norm(p=2, dim=-1).pow(2)

    # 排除对角线（自己和自己的距离）
    mask = ~torch.eye(n, dtype=torch.bool, device=emb.device)
    kernel_sum = torch.exp(-t * dist2[mask]).mean()

    return torch.log(kernel_sum).item()
