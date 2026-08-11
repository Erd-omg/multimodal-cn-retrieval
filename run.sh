#!/usr/bin/env bash
# 一键流程：零样本基线评估 -> 微调 -> 微调后评估
#
# 用法：
#   bash run.sh data/annotations
# （默认从 data/annotations 读取 train/val/test.csv）
set -euo pipefail

CSV_DIR="${1:-data/annotations}"

echo "========== 1/3 零样本基线评估 =========="
python eval.py --csv "$CSV_DIR/test.csv"

echo "========== 2/3 微调训练 =========="
python train.py \
    --train_csv "$CSV_DIR/train.csv" \
    --val_csv "$CSV_DIR/val.csv" \
    --output_dir output/finetuned

echo "========== 3/3 微调后评估 =========="
python eval.py --csv "$CSV_DIR/test.csv" --checkpoint output/finetuned

echo ""
echo "全部完成！启动演示系统："
echo "  python app.py --csv $CSV_DIR/test.csv --checkpoint output/finetuned"
