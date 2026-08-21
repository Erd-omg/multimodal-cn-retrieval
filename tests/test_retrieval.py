"""utils.retrieval 纯函数的单元测试。

覆盖：recall_at_k（含 MRR 口径）、alignment、uniformity（复现性）、retrieve_topk。
运行：pytest tests/ -q   （或 python -m pytest tests/ -q）
"""
import numpy as np
import pytest
import torch

from utils.retrieval import alignment, recall_at_k, retrieve_topk, uniformity


# ---------------------------------------------------------------------------
# recall_at_k
# ---------------------------------------------------------------------------

def test_recall_at_k_perfect_diagonal():
    """对角线相似度最高时，R@1 / MRR 都应为 1.0。"""
    q = 4
    sim = torch.eye(q)  # 对角线=1，其余=0
    r = recall_at_k(sim, k_list=(1, 5, 10))
    assert r["R@1"] == pytest.approx(1.0)
    assert r["R@5"] == pytest.approx(1.0)
    assert r["R@10"] == pytest.approx(1.0)
    assert r["MRR"] == pytest.approx(1.0)


def test_recall_at_k_rank_two_mrr():
    """所有查询正样本都排第 2 名时，MRR 应等于 1/2。"""
    sim = torch.tensor([
        [0.5, 0.9, 0.1],  # 查询0：col1 排第1，col0(正样本)排第2
        [0.9, 0.5, 0.1],  # 查询1：col0 排第1，col1(正样本)排第2
        [0.9, 0.1, 0.5],  # 查询2：col0 排第1，col2(正样本)排第2
    ], dtype=torch.float32)
    r = recall_at_k(sim, k_list=(1, 5, 10))
    assert r["R@1"] == pytest.approx(0.0)
    assert r["R@5"] == pytest.approx(1.0)
    assert r["MRR"] == pytest.approx(0.5)


def test_recall_at_k_miss_counts_zero_in_mrr():
    """MRR 采用「按总查询数求均值、未命中记 0」的口径，而非只对命中项求均值。

    2 个查询、k=1：查询0 命中第1，查询1 未命中（正样本在第2）。
    标准 MRR = (1/1 + 0)/2 = 0.5（若误用「只统计命中」，会得到 1.0）。
    """
    sim = torch.tensor([
        [1.0, 0.5],  # 查询0：col0 排第1（命中）
        [0.9, 0.8],  # 查询1：col0 排第1，col1(正样本)排第2（未命中 top-1）
    ], dtype=torch.float32)
    r = recall_at_k(sim, k_list=(1,))
    assert r["R@1"] == pytest.approx(0.5)
    assert r["MRR"] == pytest.approx(0.5)


def test_recall_at_k_empty():
    """空矩阵不报错，返回全 0。"""
    r = recall_at_k(torch.empty((0, 0)), k_list=(1, 5, 10))
    assert r == {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0, "MRR": 0.0}


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------

def test_alignment_identical_is_zero():
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    emb = emb / emb.norm(dim=-1, keepdim=True)
    assert alignment(emb, emb) == pytest.approx(0.0)


def test_alignment_known_distance():
    """正交向量对的距离平方 = 2，alignment 应为 2.0。"""
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[0.0, 1.0]])
    assert alignment(a, b) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# uniformity（复现性）
# ---------------------------------------------------------------------------

def test_uniformity_reproducible_with_seed():
    """超过 max_samples 触发随机采样时，相同 seed 应给出完全相同的结果。"""
    torch.manual_seed(0)
    emb = torch.randn(600, 16)
    emb = emb / emb.norm(dim=-1, keepdim=True)

    v1 = uniformity(emb, max_samples=500, seed=42)
    v2 = uniformity(emb, max_samples=500, seed=42)
    assert v1 == v2  # 相同 seed → 相同采样子集 → 完全一致


def test_uniformity_returns_finite_value():
    torch.manual_seed(1)
    emb = torch.randn(32, 8)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    v = uniformity(emb)
    assert np.isfinite(v)


def test_uniformity_too_few_samples_is_zero():
    assert uniformity(torch.randn(1, 8)) == 0.0


# ---------------------------------------------------------------------------
# retrieve_topk
# ---------------------------------------------------------------------------

def test_retrieve_topk_order_and_scores():
    query = torch.tensor([[1.0, 0.0, 0.0]])
    corpus = torch.tensor([
        [0.0, 0.0, 1.0],  # 相似度 0
        [1.0, 0.0, 0.0],  # 相似度 1
        [0.5, 0.5, 0.0],  # 相似度 0.5
    ])
    idx, scores = retrieve_topk(query, corpus, k=3)
    assert idx == [1, 2, 0]
    assert scores == pytest.approx([1.0, 0.5, 0.0])
