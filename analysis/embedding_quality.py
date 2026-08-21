"""嵌入空间质量评估：Alignment & Uniformity 对比分析。

用 Wang & Isola (ICML 2020) 的理论框架，对比多组模型在测试集上的嵌入空间质量。

Alignment（对齐度）：正样本对接近程度，越低越好。
Uniformity（均匀性）：嵌入在超球面上是否均匀分布，越低越好。

用法：
    # 默认四组（零样本 / 冻结bs4 / 全量bs2 / LoRA bs4）
    python analysis/embedding_quality.py --csv data/annotations/test.csv

    # 自定义多组（逗号分隔 标签:路径；路径留空 = 零样本）
    python analysis/embedding_quality.py \
        --csv data/annotations/test.csv \
        --checkpoints "零样本:,冻结bs4:output/finetuned,全量bs2:output/finetuned_full,LoRAbs4:output/lora,全量bs32:output/finetuned_bs32,全量bs64:output/finetuned_bs64,LoRAbs32:output/lora_bs32"

说明：第一行（通常是零样本）作为基线，其余行的 Δ 均为相对它的变化。
"""
import argparse
import os
import sys

import torch

# 允许从任意目录运行：把项目根目录加入 sys.path，否则 import models/utils 会失败
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import alignment, encode_images, encode_texts, uniformity


def compute_quality(model, processor, device, image_paths, texts):
    """计算一组模型的 Alignment 和 Uniformity。"""
    img_emb = encode_images(model, processor, image_paths, device)
    txt_emb = encode_texts(model, processor, texts, device)

    align_val = alignment(img_emb, txt_emb)

    # Uniformity: 分别算图片嵌入和文本嵌入的均匀性，取平均
    uni_img = uniformity(img_emb)
    uni_txt = uniformity(txt_emb)
    uni_val = (uni_img + uni_txt) / 2.0

    return align_val, uni_val, uni_img, uni_txt


def parse_checkpoints(spec: str, model_id: str):
    """解析 "标签:路径,标签:路径" 为 [(label, model_id, checkpoint_or_None)]。"""
    configs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        label, _, path = item.partition(":")
        label = label.strip() or path.strip() or "unnamed"
        path = path.strip()
        configs.append((label, model_id, path or None))
    return configs


def main():
    parser = argparse.ArgumentParser(
        description="Alignment & Uniformity — 嵌入空间质量对比分析"
    )
    parser.add_argument("--csv", required=True, help="测试集 CSV（image_path,text）")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--checkpoints",
                        default="零样本:,冻结bs4:output/finetuned,全量bs2:output/finetuned_full,LoRAbs4:output/lora",
                        help="逗号分隔的 标签:路径 列表；路径留空=零样本（用 --model_id）")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    configs = parse_checkpoints(args.checkpoints, args.model_id)

    df = load_csv(args.csv)
    image_paths = df["image_path"].tolist()
    texts = df["text"].tolist()
    print(f">> 测试集 {len(df)} 对，共 {len(configs)} 组模型\n")

    # ---------- 逐组计算 ----------
    results = []
    for name, model_id, ckpt in configs:
        print(f">> 加载: {name} ...")
        model, processor, device = load_model_and_processor(model_id, ckpt)
        a, u, ui, ut = compute_quality(model, processor, device, image_paths, texts)
        results.append((name, a, u, ui, ut))
        print(f"   Alignment={a:.4f}  Uniformity={u:.4f}  (img={ui:.4f}  txt={ut:.4f})")
        # 释放显存
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------- 汇总表 ----------
    print("\n" + "=" * 78)
    print("  Alignment & Uniformity 对比表  (越低越好)")
    print("=" * 78)
    header = (f"{'模型':<18} {'Alignment ↓':>12} {'Δ':>9} "
              f"{'Uniformity ↓':>14} {'Δ':>9} {'Img-Uni':>10} {'Txt-Uni':>10}")
    print(header)
    print("-" * 78)
    baseline_align = results[0][1]
    baseline_uni = results[0][2]
    for name, a, u, ui, ut in results:
        da = a - baseline_align
        du = u - baseline_uni
        da_str = f"{'+' if da > 0 else ''}{da:.4f}"
        du_str = f"{'+' if du > 0 else ''}{du:.4f}"
        print(f"{name:<18} {a:>8.4f} {da_str:>9} {u:>8.4f} {du_str:>9} {ui:>10.4f} {ut:>10.4f}")
    print("-" * 78)
    print("  Δ = 相对第一行基线的变化\n")


if __name__ == "__main__":
    main()
