"""检索评估脚本：在测试集上计算 Recall@1/5/10 与 MRR（图→文、文→图两个方向）。

用法：
    # 零样本基线（用预训练权重，不微调）
    python eval.py --csv data/annotations/test.csv

    # 微调后评估
    python eval.py --csv data/annotations/test.csv --checkpoint output/finetuned

建议：先跑零样本，再跑微调后，把两组指标记进实验对比表（README 有模板）。
"""
import argparse

from models.clip_wrapper import load_model_and_processor
from utils.dataset import load_csv
from utils.retrieval import encode_images, encode_texts, recall_at_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="测试集 CSV（image_path,text）")
    parser.add_argument("--model_id", default="OFA-Sys/chinese-clip-vit-base-patch16")
    parser.add_argument("--checkpoint", default=None, help="微调权重目录（None 则用预训练=零样本）")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    df = load_csv(args.csv)
    print(f">> 测试集 {len(df)} 对")
    print(">> 加载模型...", f"(checkpoint: {args.checkpoint})" if args.checkpoint else "(预训练=零样本)")
    model, processor, device = load_model_and_processor(args.model_id, args.checkpoint)

    print(">> 计算图片嵌入...")
    image_emb = encode_images(model, processor, df["image_path"].tolist(), device, args.batch_size)
    print(">> 计算文本嵌入...")
    text_emb = encode_texts(model, processor, df["text"].tolist(), device, args.batch_size)

    # 相似度矩阵（对角线上即正样本对）
    sim_i2t = image_emb @ text_emb.t()
    sim_t2i = text_emb @ image_emb.t()

    print("\n===== 图→文检索（给图片，找正确描述在 Top-k 内） =====")
    for k, v in recall_at_k(sim_i2t).items():
        print(f"  {k}: {v:.4f}")

    print("\n===== 文→图检索（给描述，找正确图片在 Top-k 内） =====")
    for k, v in recall_at_k(sim_t2i).items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
