"""负样本信息量分析：正/负样本对的相似度分布对比。

实验动机：error_analysis.py 发现 71.4% 检索错误是"完全语义丢失"——
大多数负样本相似度极低，模型缺乏"有信息量的对比"。本实验通过
正/负样本相似度分布可视化来量化这一直觉。

分析维度：
1. 正样本对 vs 负样本对的相似度分布直方图
2. 负样本"难度"分档统计
3. Hard negative 重叠分析（有多少负样本的相似度接近正样本）
4. 三模型对比（零样本 / 冻结 / 全量）看分布差异

输出：
- analysis/neg_info_hist.png  — 直方图
- 终端统计报告

用法：
    python analysis/negative_info_analysis.py --csv data/annotations/test.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import encode_images, encode_texts


def _setup_plot_style():
    """设置 matplotlib 中文字体 + 样式。"""
    candidates = [
        "Microsoft YaHei", "SimHei",
        "PingFang SC", "Heiti SC", "Hiragino Sans GB",
        "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
    ]
    import matplotlib.font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def analyze_sim_distribution(sim_matrix, model_name):
    """分析一个相似度矩阵的正/负样本分布。

    Args:
        sim_matrix: (N, N) 余弦相似度矩阵，对角线是正样本对。

    Returns:
        dict with positive_sims, negative_sims, stats
    """
    n = sim_matrix.shape[0]
    diag_idx = np.arange(n)

    positive_sims = sim_matrix[diag_idx, diag_idx]  # (N,)

    # 负样本：所有非对角线元素
    mask = ~np.eye(n, dtype=bool)
    negative_sims = sim_matrix[mask]  # (N*(N-1),)

    # 统计
    stats = {
        "name": model_name,
        "n": n,
        "pos_mean": float(positive_sims.mean()),
        "pos_std": float(positive_sims.std()),
        "pos_min": float(positive_sims.min()),
        "pos_max": float(positive_sims.max()),
        "neg_mean": float(negative_sims.mean()),
        "neg_std": float(negative_sims.std()),
        "neg_min": float(negative_sims.min()),
        "neg_max": float(negative_sims.max()),
        # 重叠分析
        "neg_above_pos_min": float((negative_sims > positive_sims.min()).mean()),
        "neg_above_pos_mean": float((negative_sims > positive_sims.mean()).mean()),
        "neg_above_pos_25p": float(
            (negative_sims > np.percentile(positive_sims, 25)).mean()
        ),
    }

    # 负样本难度分档
    bins = [(0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20),
            (0.20, 0.25), (0.25, 0.30), (0.30, 0.50), (0.50, 1.0)]
    bin_counts = {}
    for lo, hi in bins:
        cnt = ((negative_sims >= lo) & (negative_sims < hi)).sum()
        bin_counts[f"[{lo:.2f}, {hi:.2f})"] = int(cnt)

    stats["bins"] = bin_counts

    return positive_sims, negative_sims, stats


def plot_distributions(results, save_path):
    """绘制多组正/负样本相似度分布直方图。"""
    _setup_plot_style()

    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4),
                             squeeze=False)
    colors = {"pos": "#2196F3", "neg": "#FF9800"}

    for ax_idx, (name, pos, neg, _) in enumerate(results):
        ax = axes[0, ax_idx]
        bins = np.linspace(-0.1, 1.0, 50)
        ax.hist(pos, bins=bins, alpha=0.6, color=colors["pos"], label="Positive pairs",
                density=True)
        ax.hist(neg, bins=bins, alpha=0.5, color=colors["neg"], label="Negative pairs",
                density=True)
        ax.axvline(x=pos.mean(), color=colors["pos"], linestyle="--", linewidth=1.5,
                   alpha=0.8)
        ax.axvline(x=neg.mean(), color=colors["neg"], linestyle="--", linewidth=1.5,
                   alpha=0.8)
        ax.set_xlabel("Cosine Similarity")
        ax.set_ylabel("Density")
        ax.set_title(name, fontsize=11)
        ax.legend(fontsize=8)
        ax.set_xlim(-0.1, 1.0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n>> 直方图已保存: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="负样本信息量分析 — 正/负样本相似度分布"
    )
    parser.add_argument("--csv", required=True, help="测试集 CSV")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--checkpoint_frozen", default="output/finetuned")
    parser.add_argument("--checkpoint_full", default="output/finetuned_full")
    parser.add_argument("--output_plot", default="analysis/neg_info_hist.png")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    df = load_csv(args.csv)
    image_paths = df["image_path"].tolist()
    texts = df["text"].tolist()
    n = len(df)
    print(f">> 测试集 {n} 对")

    # ---------- 三组模型 ----------
    configs = [
        ("Zero-shot", args.model_id, None),
        ("Frozen bs=4", args.model_id, args.checkpoint_frozen),
        ("Full bs=2", args.model_id, args.checkpoint_full),
    ]

    all_results = []

    for name, model_id, ckpt in configs:
        print(f"\n>> 加载: {name} ...")
        model, processor, device = load_model_and_processor(model_id, ckpt)

        img_emb = encode_images(model, processor, image_paths, device, args.batch_size)
        txt_emb = encode_texts(model, processor, texts, device, args.batch_size)

        # 双向相似度矩阵都分析
        sim_i2t = (img_emb @ txt_emb.t()).numpy()
        sim_t2i = sim_i2t.T

        # I→T 方向
        pos_i2t, neg_i2t, stats_i2t = analyze_sim_distribution(sim_i2t, f"{name} (I->T)")
        # T→I 方向（对称，统计量应接近）
        pos_t2i, neg_t2i, stats_t2i = analyze_sim_distribution(sim_t2i, f"{name} (T->I)")

        all_results.append((name, pos_i2t, neg_i2t, stats_i2t))

        # 打印该模型的统计
        print(f"\n  {name} — 正负样本相似度分布")
        print(f"  {'':<24} {'Positive':>10} {'Negative':>10}")
        print(f"  {'Mean':<24} {stats_i2t['pos_mean']:>10.4f} {stats_i2t['neg_mean']:>10.4f}")
        print(f"  {'Std':<24} {stats_i2t['pos_std']:>10.4f} {stats_i2t['neg_std']:>10.4f}")
        print(f"  {'Min':<24} {stats_i2t['pos_min']:>10.4f} {stats_i2t['neg_min']:>10.4f}")
        print(f"  {'Max':<24} {stats_i2t['pos_max']:>10.4f} {stats_i2t['neg_max']:>10.4f}")

        # 清理显存
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------- 重叠分析对比 ----------
    print("\n" + "=" * 70)
    print("  Hard Negative 重叠分析: 负样本中相似度超过正样本阈值的占比")
    print("=" * 70)
    print(f"{'模型':<20} {'> Pos Min':>12} {'> Pos 25%':>12} {'> Pos Mean':>12}")
    print("-" * 60)
    for name, _, _, s in all_results:
        print(f"{name:<20} {s['neg_above_pos_min']:>11.2%} "
              f"{s['neg_above_pos_25p']:>11.2%} {s['neg_above_pos_mean']:>11.2%}")

    # ---------- 负样本难度分档 ----------
    print("\n  负样本相似度分档 (Zero-shot, I->T):")
    bins = all_results[0][3]["bins"]
    total_neg = sum(bins.values())
    for label, cnt in bins.items():
        bar = "#" * max(1, cnt // (total_neg // 50 + 1))
        print(f"    {label:<14} {cnt:>7,}  ({cnt/total_neg*100:5.1f}%)  {bar}")

    # ---------- 解读 ----------
    s0 = all_results[0][3]  # zero-shot stats
    print(f"\n  解读:")
    print(f"  正样本平均相似度: {s0['pos_mean']:.4f}")
    print(f"  负样本平均相似度: {s0['neg_mean']:.4f}")
    print(f"  差距: {s0['pos_mean'] - s0['neg_mean']:.4f} — "
          f"约 {s0['pos_mean'] / max(s0['neg_mean'], 0.001):.0f}x")
    print(f"  仅 {s0['neg_above_pos_min']*100:.1f}% 的负样本超过正样本最低相似度")
    print(f"  → 绝大多数负样本过于'简单'(相似度极低)")
    print(f"  → 模型在训练时缺乏有信息量的对比信号")
    print(f"  → 硬负样本挖掘(Hard Negative Mining)可能显著改善这一问题")

    # ---------- 画图 ----------
    plot_distributions(all_results, args.output_plot)


if __name__ == "__main__":
    main()
