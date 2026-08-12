"""短文本语义增强实验：基于伪相关反馈 (Pseudo-Relevance Feedback)。

实验动机：error_analysis.py 发现短文本 (<=5字) 的 T→I R@1 仅 ~52%，
比长文本低 ~22pp。本实验验证一个低成本改进方案——用训练集中与查询
最相似的文本的关键词来扩充短查询，观察检索精度变化。

方法（伪相关反馈）：
1. 对每条短文本查询，在训练集文本库中找 Top-3 最相似文本
2. 从这 3 条文本中提取原查询没有的高频 2-gram
3. 拼接到原文本后，形成"增强查询"
4. 对比增强前后的 T→I 检索 R@1/R@5/MRR

这是经典 IR 技术，零额外依赖，无需 LLM API。

用法：
    python analysis/text_augment_exp.py --csv data/annotations/test.csv
"""
import argparse
from collections import Counter

import numpy as np
import torch

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import encode_images, encode_texts, retrieve_topk


def expand_text(model, processor, device, short_text, train_texts, train_emb, topk=3):
    """用训练集中最相似的 topk 条文本扩充短查询。

    返回: (expanded_text, source_tokens)
    """
    # 1. 编码短文本
    text_inputs = processor(
        text=[short_text], return_tensors="pt", padding=True,
        truncation=True, max_length=52,
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    with torch.no_grad():
        out = model.get_text_features(**text_inputs)
        feat = out.pooler_output if hasattr(out, 'pooler_output') else out
        feat = feat / feat.norm(dim=-1, keepdim=True)

    # 2. 在训练集文本中找 topk 最相似
    idx, _ = retrieve_topk(feat.cpu(), train_emb, k=topk)
    similar_texts = [train_texts[i] for i in idx]

    # 3. 从 topk 文本中提取区别于原文本的 2-gram
    def bigrams(s):
        return [s[i:i+2] for i in range(len(s) - 1)]

    orig_grams = set(bigrams(short_text))
    new_grams = []
    for t in similar_texts:
        for g in bigrams(t):
            if g not in orig_grams:
                new_grams.append(g)

    if not new_grams:
        return short_text, []

    # 取频次最高的 3 个 2-gram
    top_grams = [g for g, _ in Counter(new_grams).most_common(3)]
    expansion = "".join(top_grams)

    return short_text + " " + expansion, top_grams


def main():
    parser = argparse.ArgumentParser(
        description="短文本语义增强实验 — Pseudo-Relevance Feedback"
    )
    parser.add_argument("--csv", required=True, help="测试集 CSV（image_path,text）")
    parser.add_argument("--train_csv", default="data/annotations/train.csv",
                        help="训练集 CSV（用作扩充词源）")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--max_len", type=int, default=5,
                        help="短文本字符数阈值（<= 此值视为短文本）")
    args = parser.parse_args()

    # ---------- 加载数据 ----------
    test_df = load_csv(args.csv)
    train_df = load_csv(args.train_csv)
    train_texts = train_df["text"].tolist()
    image_paths = test_df["image_path"].tolist()
    all_texts = test_df["text"].tolist()

    # 筛选短文本
    short_mask = test_df["text"].str.len() <= args.max_len
    short_indices = test_df[short_mask].index.tolist()
    short_texts = test_df[short_mask]["text"].tolist()
    n_short = len(short_texts)
    print(f">> 测试集 {len(test_df)} 对，短文本 (<= {args.max_len} 字): {n_short} 条")

    # ---------- 加载模型 ----------
    print(">> 加载零样本模型...")
    model, processor, device = load_model_and_processor(args.model_id, checkpoint=None)

    # ---------- 编码（只做一次） ----------
    print(">> 编码图片库 (600 张)...")
    image_emb = encode_images(model, processor, image_paths, device)

    print(f">> 编码训练集文本 ({len(train_texts)} 条，用作扩充词源)...")
    train_emb = encode_texts(model, processor, train_texts, device)

    print(f">> 编码测试集全部文本 ({len(all_texts)} 条)...")
    all_text_emb = encode_texts(model, processor, all_texts, device)

    # ---------- 原始检索（T→I 基线） ----------
    sim_orig = all_text_emb @ image_emb.t()  # (600, 600)
    gt = torch.arange(len(all_texts))
    ranks_orig = (sim_orig.argsort(dim=1, descending=True) == gt.unsqueeze(1)).int().argmax(dim=1) + 1

    # ---------- 扩充 + 检索 ----------
    improved = 0
    unchanged = 0
    degraded = 0
    rank_deltas = []
    examples = []

    print(f"\n>> 逐条扩充并检索 (n={n_short})...")
    for i, (orig_idx, orig_text) in enumerate(zip(short_indices, short_texts)):
        expanded_text, tokens = expand_text(
            model, processor, device, orig_text, train_texts, train_emb
        )

        # 编码增强文本
        text_inputs = processor(
            text=[expanded_text], return_tensors="pt", padding=True,
            truncation=True, max_length=52,
        )
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        with torch.no_grad():
            out = model.get_text_features(**text_inputs)
            feat = out.pooler_output if hasattr(out, 'pooler_output') else out
            feat = feat / feat.norm(dim=-1, keepdim=True)

        # 检索
        idx_list, scores = retrieve_topk(feat.cpu(), image_emb, k=10)
        new_rank = (idx_list.index(orig_idx) + 1) if orig_idx in idx_list else 11

        orig_rank = ranks_orig[orig_idx].item()
        delta = orig_rank - new_rank  # 正数 = 改善（rank 减小了）

        if delta > 0:
            improved += 1
        elif delta < 0:
            degraded += 1
        else:
            unchanged += 1

        rank_deltas.append(delta)

        # 记录典型案例
        if len(examples) < 8 and (delta >= 2 or delta <= -2):
            examples.append({
                "orig": orig_text,
                "expanded": expanded_text,
                "tokens": tokens,
                "orig_rank": orig_rank,
                "new_rank": new_rank,
                "delta": delta,
            })

        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{n_short}")

    # ---------- 汇总 ----------
    # 计算原始 vs 增强的 R@k（仅短文本子集）
    short_indices_tensor = torch.tensor(short_indices)

    def compute_r_at_k(sim_matrix, gt_indices, k):
        order = sim_matrix.argsort(dim=1, descending=True)
        # 只取短文本行
        sub_order = order[short_indices_tensor, :k]
        sub_gt = gt_indices[short_indices_tensor].unsqueeze(1)
        hit = (sub_order == sub_gt).any(dim=1).sum().item()
        return hit / n_short

    # 构建增强后的 sim 矩阵（只更新短文本行）
    sim_aug = sim_orig.clone()
    for i, orig_idx in enumerate(short_indices):
        expanded_text, _ = expand_text(
            model, processor, device, short_texts[i], train_texts, train_emb
        )
        text_inputs = processor(
            text=[expanded_text], return_tensors="pt", padding=True,
            truncation=True, max_length=52,
        )
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        with torch.no_grad():
            out = model.get_text_features(**text_inputs)
            feat = out.pooler_output if hasattr(out, 'pooler_output') else out
            feat = feat / feat.norm(dim=-1, keepdim=True)
        sim_aug[orig_idx] = (feat.cpu() @ image_emb.t()).squeeze(0)

    r1_orig = compute_r_at_k(sim_orig, gt, 1)
    r5_orig = compute_r_at_k(sim_orig, gt, 5)
    r1_aug = compute_r_at_k(sim_aug, gt, 1)
    r5_aug = compute_r_at_k(sim_aug, gt, 5)

    # MRR
    def compute_mrr(sim_matrix, gt_indices):
        order = sim_matrix.argsort(dim=1, descending=True)
        sub_order = order[short_indices_tensor]
        sub_gt = gt_indices[short_indices_tensor].unsqueeze(1)
        ranks = (sub_order == sub_gt).int().argmax(dim=1) + 1
        return (1.0 / ranks.float()).mean().item()

    mrr_orig = compute_mrr(sim_orig, gt)
    mrr_aug = compute_mrr(sim_aug, gt)

    # ---------- 输出 ----------
    print("\n" + "=" * 65)
    print("  短文本 T→I 检索增强实验 (Pseudo-Relevance Feedback)")
    print(f"  短文本数: {n_short} / {len(test_df)}  (<= {args.max_len} 字)")
    print("=" * 65)
    print(f"{'指标':<12} {'原始':>10} {'增强':>10} {'变化':>10}")
    print("-" * 48)
    print(f"{'R@1':<12} {r1_orig:>9.4f} {r1_aug:>9.4f} {r1_aug - r1_orig:>+9.4f}")
    print(f"{'R@5':<12} {r5_orig:>9.4f} {r5_aug:>9.4f} {r5_aug - r5_orig:>+9.4f}")
    print(f"{'MRR':<12} {mrr_orig:>9.4f} {mrr_aug:>9.4f} {mrr_aug - mrr_orig:>+9.4f}")
    print("-" * 48)

    avg_delta = np.mean(rank_deltas)
    print(f"\n  改善样本: {improved:>4} / {n_short}  ({improved/n_short*100:.1f}%)")
    print(f"  持平样本: {unchanged:>4} / {n_short}  ({unchanged/n_short*100:.1f}%)")
    print(f"  退化样本: {degraded:>4} / {n_short}  ({degraded/n_short*100:.1f}%)")
    print(f"  平均 rank 变化: {avg_delta:+.2f}  (正=改善)")

    # 典型案例
    if examples:
        print(f"\n  典型案例 (rank 变化 >= 2):")
        examples.sort(key=lambda x: -x["delta"])
        for j, ex in enumerate(examples[:5]):
            arrow = "improved" if ex["delta"] > 0 else "degraded"
            print(f"\n  [{j+1}] 原始: {ex['orig']}")
            print(f"      增强: {ex['expanded'][:80]}")
            print(f"      扩充词: {ex['tokens']}")
            print(f"      原始 rank={ex['orig_rank']} → 增强 rank={ex['new_rank']} "
                  f"({arrow}, delta={ex['delta']:+d})")


if __name__ == "__main__":
    main()
