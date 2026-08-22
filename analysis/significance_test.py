"""检索指标显著性检验：McNemar 精确检验 + Bootstrap 置信区间。

针对「两个模型在同一测试集上的 R@1 / MRR 差异是否统计显著」：
  - 对每个 query 计算 R@1 是否命中（二值），做 McNemar 精确二项检验（配对设计）；
  - 对 R@1 与 MRR 的逐 query 差做 Bootstrap（配对重采样）得到 95% 置信区间。

用法：
    # LoRA vs 零样本（零样本用占位符 zero，不加载 checkpoint）
    python analysis/significance_test.py \
        --csv data/annotations/test.csv \
        --checkpoint_a output/lora_bs4 \
        --checkpoint_b zero

    # 任意两个 checkpoint 对比
    python analysis/significance_test.py \
        --csv data/annotations/test.csv \
        --checkpoint_a output/full_bs4_lr5e5 \
        --checkpoint_b output/full_bs4_lr1e5

    # 只看图→文方向 / 调整 bootstrap 次数
    python analysis/significance_test.py ... --direction i2t --n_bootstrap 5000

说明：
  - "zero"（或空串 / "none"）表示零样本，等价于不加载微调权重；
  - McNemar 检验比较「A 对 B 错」与「A 错 B 对」两个不一致格，检验 R@1 命中率
    差异是否由偶然造成；Bootstrap 则对逐 query 配对差做有放回重采样，
    得到均值差的 95% 置信区间。
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

# 允许从任意目录运行：把项目根目录加入 sys.path，否则 import models/utils 会失败
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import encode_images, encode_texts

ZERO_SENTINELS = {"zero", "none", "", "zs", "零样本"}


def resolve_checkpoint(spec: str):
    """把命令行里的 checkpoint 参数解析为 None（零样本）或目录路径。"""
    s = (spec or "").strip()
    return None if s.lower() in ZERO_SENTINELS else s


def per_query_ranks(sim: np.ndarray) -> np.ndarray:
    """相似度矩阵 → 每个 query 的正确项排名（1 起）。

    sim: (Q, C)，对角线 (i,i) 是 query i 的正样本。
    """
    order = np.argsort(-sim, axis=1)          # 每行按相似度降序
    q = sim.shape[0]
    gt = np.arange(q)[:, None]
    ranks = (order == gt).argmax(axis=1) + 1  # 正样本在排序中的位置（1 起）
    return ranks


def compute_query_metrics(model, processor, device, image_paths, texts, batch_size):
    """编码 → 计算两个方向的 per-query rank。

    Returns:
        {"i2t": ranks, "t2i": ranks}，ranks 为 1 起的 numpy 数组。
    """
    img_emb = encode_images(model, processor, image_paths, device, batch_size)
    txt_emb = encode_texts(model, processor, texts, device, batch_size)
    sim = (img_emb @ txt_emb.T).cpu().numpy()  # (Q, Q)，sim[i,j]=图片i 与 文本j 的余弦
    return {"i2t": per_query_ranks(sim), "t2i": per_query_ranks(sim.T)}


def mcnemar_exact(hit_a: np.ndarray, hit_b: np.ndarray):
    """配对 R@1 命中的 McNemar 精确二项检验。

    hit_a / hit_b：0/1 数组，同一组 query 在两个模型上是否命中 R@1。
    Returns:
        (p_value, b, c, n_discordant)，b=「A 对 B 错」数，c=「A 错 B 对」数。
    """
    a = hit_a.astype(bool)
    bb = hit_b.astype(bool)
    b = int(np.sum(a & ~bb))   # A 对、B 错
    c = int(np.sum(~a & bb))   # A 错、B 对
    n = b + c
    if n == 0:
        return 1.0, b, c, n
    # H0 下两个不一致格等概率：b ~ Binomial(n, 0.5)
    # 双边精确 p = 2 * P(Bin(n, 0.5) <= min(b, c))
    m = min(b, c)
    p_tail = sum(math.comb(n, k) for k in range(m + 1)) * (0.5 ** n)
    return min(2.0 * p_tail, 1.0), b, c, n


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int):
    """配对差 (a - b) 的 Bootstrap 95% 置信区间与均值。

    Returns:
        (mean_diff, lower, upper)
    """
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = a.astype(np.float64) - b.astype(np.float64)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[i] = diffs[idx].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def main():
    parser = argparse.ArgumentParser(
        description="检索指标显著性检验：McNemar 精确 + Bootstrap 置信区间"
    )
    parser.add_argument("--csv", required=True, help="测试集 CSV（image_path,text）")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--checkpoint_a", required=True,
                        help="模型 A：checkpoint 目录，或 zero 表示零样本")
    parser.add_argument("--checkpoint_b", required=True,
                        help="模型 B：checkpoint 目录，或 zero 表示零样本")
    parser.add_argument("--direction", choices=["i2t", "t2i", "both"], default="both",
                        help="检索方向：图→文 / 文→图 / 双向")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap 重采样种子")
    args = parser.parse_args()

    ckpt_a = resolve_checkpoint(args.checkpoint_a)
    ckpt_b = resolve_checkpoint(args.checkpoint_b)

    df = load_csv(args.csv)
    image_paths = df["image_path"].tolist()
    texts = df["text"].tolist()
    n_query = len(df)

    # ---------- 依次加载两个模型，算 per-query rank（逐个释放显存） ----------
    metrics = {}
    for tag, ckpt in (("A", ckpt_a), ("B", ckpt_b)):
        desc = ckpt if ckpt else "零样本"
        print(f">> 加载模型 {tag}（{desc}）...")
        model, processor, device = load_model_and_processor(args.model_id, ckpt)
        metrics[tag] = compute_query_metrics(
            model, processor, device, image_paths, texts, args.batch_size
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    directions = ["i2t", "t2i"] if args.direction == "both" else [args.direction]
    dir_label = {"i2t": "图→文", "t2i": "文→图"}

    print(f"\n{'=' * 76}")
    print(f"  显著性检验（{n_query} 个 query 配对）  |  A={args.checkpoint_a}   B={args.checkpoint_b}")
    print(f"{'=' * 76}")

    for d in directions:
        ranks_a = metrics["A"][d]
        ranks_b = metrics["B"][d]
        hit_a = (ranks_a == 1).astype(int)
        hit_b = (ranks_b == 1).astype(int)
        rr_a = 1.0 / ranks_a
        rr_b = 1.0 / ranks_b

        r1_a = float(hit_a.mean())
        r1_b = float(hit_b.mean())
        p, b, c, n_disc = mcnemar_exact(hit_a, hit_b)
        d_mean, d_lo, d_hi = bootstrap_diff(hit_a, hit_b, args.n_bootstrap, args.seed)
        mrr_a = float(rr_a.mean())
        mrr_b = float(rr_b.mean())
        dm_mean, dm_lo, dm_hi = bootstrap_diff(rr_a, rr_b, args.n_bootstrap, args.seed)

        print(f"\n--- {dir_label[d]} ---")
        print(f"  R@1 :  A={r1_a:.4f}  B={r1_b:.4f}   Δ(A-B)={d_mean:+.4f}  95%CI=[{d_lo:+.4f}, {d_hi:+.4f}]")
        print(f"        McNemar 精确检验 p={p:.4f}  （不一致格：A对B错={b}, A错B对={c}）")
        print(f"  MRR :  A={mrr_a:.4f}  B={mrr_b:.4f}   Δ(A-B)={dm_mean:+.4f}  95%CI=[{dm_lo:+.4f}, {dm_hi:+.4f}]")

    print(f"\n{'=' * 76}")
    print("  判读：若 R@1 的 95% CI 不含 0 且 McNemar p<0.05，则 A/B 差异统计显著。")
    print("        CI 含 0 或 p≥0.05 → 差异落在随机波动范围内，不可下结论。")
    print(f"{'=' * 76}")


if __name__ == "__main__":
    main()
