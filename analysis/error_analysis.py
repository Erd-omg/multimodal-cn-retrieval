"""检索错误分层分析：难度分布、文本长度影响、错误模式归类。

在零样本模型上分析：
1. 每样本检索难度分布（rank histogram）
2. 文本长度对 R@1 的影响（分词前先按字符数粗分组）
3. 错误类型：近似混淆 vs 语义丢失
4. 双向失败样本（可能的标注问题/极端长尾）
5. Hard negatives 典型案例展示

用法：
    python analysis/error_analysis.py --csv data/annotations/test.csv
"""
import argparse
import re

import numpy as np
import torch

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import encode_images, encode_texts


def _word_overlap(text_a: str, text_b: str) -> int:
    """两个文本的字符级 2-gram 重叠数（简单但有效的近似）。
    不使用 jieba 分词——电商短文本很多是关键词串（如"无袖oversize可爱"），
    分词器容易切碎，字符 2-gram 更鲁棒。
    """
    def bigrams(s):
        return set(s[i:i + 2] for i in range(len(s) - 1))
    return len(bigrams(text_a) & bigrams(text_b))


def main():
    parser = argparse.ArgumentParser(
        description="检索错误分层分析 — 难度分布 / 文本长度影响 / 错误归类"
    )
    parser.add_argument("--csv", required=True, help="测试集 CSV（image_path,text）")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    df = load_csv(args.csv)
    image_paths = df["image_path"].tolist()
    texts = df["text"].tolist()
    n = len(df)
    print(f">> 测试集 {n} 对")

    # ---------- 加载模型并编码 ----------
    print(">> 加载零样本模型...")
    model, processor, device = load_model_and_processor(args.model_id, checkpoint=None)
    print(">> 计算嵌入...")
    img_emb = encode_images(model, processor, image_paths, device)
    txt_emb = encode_texts(model, processor, texts, device)

    # ---------- 相似度矩阵 + 排序 ----------
    sim_i2t = (img_emb @ txt_emb.t()).numpy()  # (N, N), 行=图, 列=文
    sim_t2i = sim_i2t.T                        # 行=文, 列=图

    # 每个查询的正样本 rank（1 起，1 = 最好）
    order_i2t = np.argsort(-sim_i2t, axis=1)   # 每行降序排列的列下标
    gt = np.arange(n)
    ranks_i2t = np.argmax(order_i2t == gt[:, None], axis=1) + 1

    order_t2i = np.argsort(-sim_t2i, axis=1)
    ranks_t2i = np.argmax(order_t2i == gt[:, None], axis=1) + 1

    # ================================================================
    # 1. 检索难度分布
    # ================================================================
    print("\n" + "=" * 60)
    print("  1. 检索难度分布（rank = 正样本在排序中的位置）")
    print("=" * 60)

    for direction, ranks in [("图→文", ranks_i2t), ("文→图", ranks_t2i)]:
        r1 = (ranks == 1).sum()
        r5 = (ranks <= 5).sum()
        r10 = (ranks <= 10).sum()
        median_rank = np.median(ranks)
        mean_rank = ranks.mean()
        print(f"\n  [{direction}]")
        print(f"    Rank=1:    {r1:>4} / {n}  ({r1/n*100:5.1f}%)")
        print(f"    Rank≤5:    {r5:>4} / {n}  ({r5/n*100:5.1f}%)")
        print(f"    Rank≤10:   {r10:>4} / {n}  ({r10/n*100:5.1f}%)")
        print(f"    Median rank: {median_rank:.0f}")
        print(f"    Mean rank:   {mean_rank:.1f}")

        # 难度分桶
        buckets = [(1, 1), (2, 5), (6, 10), (11, 50), (51, 100), (101, n)]
        for lo, hi in buckets:
            cnt = ((ranks >= lo) & (ranks <= hi)).sum()
            bar = "█" * max(1, cnt // 5)
            label = f"Rank={lo}" if lo == hi else f"Rank {lo}-{hi}"
            print(f"    {label:<14} {cnt:>4} ({cnt/n*100:5.1f}%)  {bar}")

    # ================================================================
    # 2. 文本长度 vs R@1
    # ================================================================
    print("\n" + "=" * 60)
    print("  2. 文本长度对检索精度的影响")
    print("=" * 60)

    df["text_len"] = df["text"].apply(len)
    df["rank_i2t"] = ranks_i2t
    df["rank_t2i"] = ranks_t2i

    bins = [
        ("短 (≤5字)",    df["text_len"] <= 5),
        ("中 (6-10字)", (df["text_len"] >= 6) & (df["text_len"] <= 10)),
        ("长 (>10字)",   df["text_len"] > 10),
    ]

    for label, mask in bins:
        subset = df[mask]
        cnt = len(subset)
        if cnt == 0:
            continue
        r1_i = (subset["rank_i2t"] == 1).sum() / cnt * 100
        r1_t = (subset["rank_t2i"] == 1).sum() / cnt * 100
        avg_len = subset["text_len"].mean()
        print(f"  {label:<16} {cnt:>4} 对  "
              f"平均{avg_len:.0f}字  "
              f"图→文 R@1={r1_i:.1f}%  "
              f"文→图 R@1={r1_t:.1f}%")

    # ================================================================
    # 3. 错误类型分类（图→文方向）
    # ================================================================
    print("\n" + "=" * 60)
    print("  3. 错误类型分类（图→文，rank > 1 的样本）")
    print("=" * 60)

    errors = df[df["rank_i2t"] > 1].copy()
    confusion = []   # 近似混淆
    lost = []        # 语义丢失

    for _, row in errors.iterrows():
        idx = row.name
        gt_text = str(row["text"])
        top5_indices = order_i2t[idx, :5]
        top5_texts = [texts[i] for i in top5_indices if i != idx]

        # 检查 Top-5 中是否有与正确文本存在字符重叠的
        max_overlap = max((_word_overlap(gt_text, t) for t in top5_texts), default=0)
        if max_overlap >= 1:
            confusion.append((idx, gt_text, top5_texts[:3], max_overlap, row["rank_i2t"]))
        else:
            lost.append((idx, gt_text, top5_texts[:3], row["rank_i2t"]))

    n_err = len(errors)
    print(f"  错误样本总数: {n_err} / {n}  ({n_err/n*100:.1f}%)")
    print(f"  近似混淆:     {len(confusion):>4}  ({len(confusion)/max(n_err,1)*100:.1f}%)  "
          f"— Top-5 中有语义相近但不完全对的描述")
    print(f"  语义丢失:     {len(lost):>4}  ({len(lost)/max(n_err,1)*100:.1f}%)  "
          f"— Top-5 与正确文本无词汇重叠")

    # ================================================================
    # 4. 双向失败样本
    # ================================================================
    print("\n" + "=" * 60)
    print("  4. 双向失败样本（I→T 且 T→I 同时 rank > 5）")
    print("=" * 60)

    both_fail = df[(df["rank_i2t"] > 5) & (df["rank_t2i"] > 5)]
    print(f"  双向失败数: {len(both_fail)} / {n}  ({len(both_fail)/n*100:.1f}%)")

    if len(both_fail) > 0:
        print(f"\n  可能原因:")
        print(f"  - 标注质量问题（图片与描述不匹配）")
        print(f"  - 极端长尾品类（训练/预训练中未见过的商品类型）")
        print(f"  - 图片质量差（模糊、多商品混杂、非白底）")
        print(f"\n  示例 (前 5):")
        for _, row in both_fail.head(5).iterrows():
            print(f"  [{row.name}] 文本: {row['text'][:50]}  "
                  f"rank_i2t={row['rank_i2t']}  rank_t2i={row['rank_t2i']}")

    # ================================================================
    # 5. Hard Negatives 典型案例
    # ================================================================
    print("\n" + "=" * 60)
    print("  5. Hard Negatives 典型案例（近似混淆 Top-5）")
    print("=" * 60)

    confusion.sort(key=lambda x: -x[3])  # 按重叠度降序
    for i, (idx, gt, top3, overlap, rank) in enumerate(confusion[:5]):
        print(f"\n  [{i+1}] 正确文本: {gt}")
        print(f"      正样本排名: Rank={rank}")
        print(f"      Top-3 混淆项 (overlap={overlap}):")
        for t in top3:
            marker = " ← 与正确文本重叠" if _word_overlap(gt, t) >= 1 else ""
            print(f"        - {t[:60]}{marker}")

    print("\n" + "=" * 60)
    print("  分析完成。")
    print("=" * 60)


if __name__ == "__main__":
    main()
