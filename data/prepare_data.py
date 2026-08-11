#!/usr/bin/env python3
"""数据预处理：把原始图文数据统一成 train / val / test 三个 CSV。

支持的输入格式：
  A) 通用 TSV：  <图片路径>\t<中文描述>              （无表头）
  B) 通用 CSV：  image_path,text                     （第一行为表头）
  C) Flickr30k-CN 字幕：  <图片名>#<编号>\t<中文描述>
     （配合 --images_dir 指定图片文件夹，会自动拼成完整路径）

用法示例：
  # MUGE 原始 tsv（主路）
  python data/prepare_data.py --input /path/to/muge_train.tsv --output_dir data/annotations

  # Flickr30k-CN 字幕 + 图片目录（备路）
  python data/prepare_data.py --input /path/to/flickr30k-cn.txt \
        --images_dir /path/to/flickr30k_images --output_dir data/annotations

  # 自建 csv（备路：图片路径,中文描述）
  python data/prepare_data.py --input my_data.csv --output_dir data/annotations

  # 限制总样本数（省时间，比如 --limit 3000）
  python data/prepare_data.py --input my_data.tsv --limit 3000 --output_dir data/annotations

输出：
  data/annotations/train.csv / val.csv / test.csv （两列：image_path,text）
"""
import argparse
import os
import random
from pathlib import Path


def load_pairs(input_path: str, images_dir: str):
    """从文件读入 (图片引用, 文本) 列表，图片引用可能是路径或文件名。

    - .tsv / .txt：按 TAB 分列，每行 `<图片引用>\t<描述>`；
    - .csv：用标准 csv 模块解析（自动处理带引号/逗号的文本），
      第一行若为表头 `image_path,text` 则跳过。
    """
    import csv as _csv

    p = Path(input_path)
    pairs = []

    if p.suffix.lower() == ".csv":
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(_csv.reader(f))
        if rows and rows[0] and rows[0][0].strip() == "image_path":
            rows = rows[1:]  # 跳过表头
        for row in rows:
            if len(row) >= 2 and row[0].strip():
                pairs.append((row[0].strip(), row[1].strip()))
    else:  # tsv / txt：TAB 分隔
        with open(p, encoding="utf-8") as f:
            for raw in f:
                line = raw.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                ref, text = parts[0].strip(), "\t".join(parts[1:]).strip()
                pairs.append((ref, text))

    # Flickr30k-CN 格式 "xxx.jpg#0" -> 去掉 #编号；再拼上图片目录（如果有）
    resolved = []
    for ref, text in pairs:
        if "#" in ref:
            ref = ref.split("#")[0]
        img_path = str(Path(images_dir) / ref) if images_dir else ref
        resolved.append((img_path, text))
    return resolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="原始数据文件（tsv/txt/csv）")
    parser.add_argument("--images_dir", default=None,
                        help="图片所在目录；原始文件里是相对文件名时用")
    parser.add_argument("--output_dir", default="data/annotations")
    parser.add_argument("--limit", type=int, default=None, help="最多保留多少对（可选）")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ---------- 1. 读取原始对 ----------
    pairs = load_pairs(args.input, args.images_dir)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f">> 原始数据 {len(pairs)} 对")

    # ---------- 2. 只保留图片真实存在的对 ----------
    existing, missing = [], 0
    for img_path, text in pairs:
        if os.path.exists(img_path):
            existing.append((img_path, text))
        else:
            missing += 1
    print(f">> 图片存在 {len(existing)} 对，缺失 {missing} 对（已丢弃）")
    if len(existing) < 100:
        print("!! 有效数据太少（<100 对）。请检查 --input 里图片路径是否正确、"
              "是否忘了 --images_dir。")
    if len(existing) == 0:
        return

    # ---------- 3. 划分 train / val / test ----------
    random.seed(args.seed)
    random.shuffle(existing)
    n = len(existing)
    n_val = int(n * args.val_ratio)
    n_test = int(n * args.test_ratio)
    n_train = n - n_val - n_test
    splits = {
        "train": existing[:n_train],
        "val": existing[n_train:n_train + n_val],
        "test": existing[n_train + n_val:],
    }

    # ---------- 4. 写 CSV ----------
    os.makedirs(args.output_dir, exist_ok=True)
    for name, items in splits.items():
        out = Path(args.output_dir) / f"{name}.csv"
        with open(out, "w", encoding="utf-8") as f:
            f.write("image_path,text\n")
            for img_path, text in items:
                # 文本里若有逗号/引号会破坏 CSV，做简单转义
                t = text.replace('"', '""')
                f.write(f"{img_path},\"{t}\"\n")
        print(f">> 写入 {out}（{len(items)} 对）")

    # ---------- 5. 打印几条样例，方便人工核对 ----------
    print("\n样例（来自 test.csv）:")
    with open(Path(args.output_dir) / "test.csv", encoding="utf-8") as f:
        lines = f.readlines()[1:4]
    for ln in lines:
        print("   ", ln.rstrip()[:100])


if __name__ == "__main__":
    main()
