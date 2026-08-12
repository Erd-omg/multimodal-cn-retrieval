#!/usr/bin/env python3
"""MUGE 原始数据转换脚本：base64 图片解码 + 图文配对 → 标准 CSV。

输入：MUGE 的 TSV（图片 base64）+ JSONL（文本 + 图文配对）
输出：data/annotations/train.csv / val.csv / test.csv（两列：image_path,text）

用法：
    python data/convert_muge.py \
        --raw_dir data/muge_raw \
        --output_dir data/annotations \
        --images_dir data/muge_images \
        --limit 6000

说明：
    - 每个文本可能关联多张图片，每对（图, 文）产生一行。
    - --limit 限制的是最终输出的【图文对总数】。
    - 图片解码后保存为 JPEG，跳过已存在的文件（可断点续跑）。
"""
import argparse
import base64
import json
import os
import random
from pathlib import Path

from tqdm import tqdm


def load_tsv_index(tsv_path: str):
    """读 TSV（每行: image_id<TAB>base64_data），返回 {image_id: base64_data}。"""
    idx = {}
    print(f"  读取图片索引: {tsv_path} ...")
    with open(tsv_path, encoding="utf-8") as f:
        for line in tqdm(f, desc="  索引图片"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                idx[int(parts[0])] = parts[1]
    return idx


def load_jsonl_pairs(jsonl_path: str):
    """读 JSONL，返回 [(image_id, text), ...] 列表。

    每个 JSON 行格式：{"text_id": N, "text": "描述", "image_ids": [id1, id2, ...]}
    一个文本关联多个图片 → 展开为多个 (image_id, text) 对。
    """
    pairs = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            for img_id in obj.get("image_ids", []):
                pairs.append((img_id, text))
    return pairs


def decode_images(image_ids, tsv_index, images_dir):
    """把指定 image_id 列表对应的 base64 解码保存为 JPEG 文件。

    返回 {image_id: 磁盘路径}，跳过已存在的图片。
    """
    os.makedirs(images_dir, exist_ok=True)
    path_map = {}
    missing = 0
    for img_id in tqdm(image_ids, desc="  解码图片"):
        out_path = os.path.join(images_dir, f"{img_id}.jpg")
        path_map[img_id] = out_path
        if os.path.exists(out_path):
            continue
        b64 = tsv_index.get(img_id)
        if b64 is None:
            missing += 1
            continue
        try:
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(b64))
        except Exception:
            missing += 1
    if missing:
        print(f"  ⚠ {missing} 张图片解码失败或 TSV 中缺失")
    return path_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="data/muge_raw",
                        help="MUGE 原始数据目录（含 *_imgs.tsv 和 *_texts.jsonl）")
    parser.add_argument("--output_dir", default="data/annotations")
    parser.add_argument("--images_dir", default="data/muge_images",
                        help="解码后图片保存目录")
    parser.add_argument("--limit", type=int, default=6000,
                        help="最终图文对总数上限（默认 6000）")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    splits = {
        "train": (raw / "train_imgs.tsv", raw / "train_texts.jsonl"),
        "valid": (raw / "valid_imgs.tsv", raw / "valid_texts.jsonl"),
        "test":  (raw / "test_imgs.tsv",  raw / "test_texts.jsonl"),
    }

    # ---------- 1. 收集所有分片的图文对 ----------
    all_pairs = {}  # split_name -> [(image_id, text), ...]
    all_tsv_index = {}  # image_id -> base64 (合并所有分片)
    needed_ids = set()

    for name, (tsv_path, jsonl_path) in splits.items():
        if not tsv_path.exists() or not jsonl_path.exists():
            print(f"  ⚠ 跳过 {name}：文件不存在")
            continue
        print(f"\n>> 处理 {name} 分片 ...")
        pairs = load_jsonl_pairs(jsonl_path)
        print(f"  {len(pairs)} 个图文对")
        all_pairs[name] = pairs

    # ---------- 2. 合并 + 洗牌 + 划分 ----------
    # MUGE test 集不公开图文配对（image_ids 为空数组），不能用。
    # 策略：从 train + valid 中取所有有效图文对，合并后按 8:1:1 切分。
    pool = []
    for name in ["train", "valid"]:
        pairs = all_pairs.get(name, [])
        pool.extend(pairs)
        print(f"  {name} 原始: {len(pairs)} 对")

    random.seed(args.seed)
    random.shuffle(pool)
    pool = pool[:args.limit]

    n_total = len(pool)
    n_test = int(n_total * args.test_ratio)
    n_val = int(n_total * args.val_ratio)
    n_train = n_total - n_val - n_test

    selected = {
        "train": pool[:n_train],
        "valid": pool[n_train:n_train + n_val],
        "test":  pool[n_train + n_val:],
    }
    for name, pairs in selected.items():
        for img_id, _ in pairs:
            needed_ids.add(img_id)
        print(f"  选中 {name}: {len(pairs)} 对")

    # ---------- 3. 加载图片 TSV 并解码 ----------
    for name, (tsv_path, _) in splits.items():
        if tsv_path.exists():
            tsv_idx = load_tsv_index(tsv_path)
            all_tsv_index.update(tsv_idx)

    print(f"\n>> 需要解码 {len(needed_ids)} 张图片 ...")
    path_map = decode_images(needed_ids, all_tsv_index, args.images_dir)

    # ---------- 4. 写 CSV ----------
    os.makedirs(args.output_dir, exist_ok=True)
    for name in ["train", "valid", "test"]:
        pairs = selected.get(name, [])
        if not pairs:
            continue
        out_name = "val.csv" if name == "valid" else f"{name}.csv"
        out_path = Path(args.output_dir) / out_name
        valid = 0
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("image_path,text\n")
            for img_id, text in pairs:
                img_path = path_map.get(img_id)
                if img_path is None or not os.path.exists(img_path):
                    continue
                t = text.replace('"', '""')
                f.write(f'{img_path},"{t}"\n')
                valid += 1
        print(f">> 写入 {out_path}（{valid} 对）")

    # ---------- 5. 样例 ----------
    test_csv = Path(args.output_dir) / "test.csv"
    if test_csv.exists():
        print("\n样例（来自 test.csv）:")
        with open(test_csv, encoding="utf-8") as f:
            lines = f.readlines()[1:4]
        for ln in lines:
            print("   ", ln.rstrip()[:120])


if __name__ == "__main__":
    main()
