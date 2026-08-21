#!/usr/bin/env bash
# 云端一键：装依赖 → 下模型 → 全量大 batch 微调 → 评估
# 用法：bash cloud_run.sh [batch_size]    （默认 32）
set -euo pipefail

BATCH=${1:-32}
OUT="output/finetuned_bs${BATCH}"

echo "==> [1/4] 安装依赖（torch 2.5.1 已满足 >=2.1，pip 不会重装）"
PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
pip install -r requirements.txt -i "$PIP_MIRROR"

echo "==> [2/4] 配置 HuggingFace 国内镜像（模型约 1GB）"
export HF_ENDPOINT=https://hf-mirror.com

echo "==> [3/4] 全量微调 batch_size=${BATCH}（2 epoch）"
python train.py \
    --train_csv data/annotations/train.csv \
    --val_csv data/annotations/val.csv \
    --output_dir "$OUT" \
    --batch_size "$BATCH" \
    --epochs 2

echo "==> [4/4] 评估（图→文 / 文→图 Recall@1/5/10 + MRR）"
python eval.py --csv data/annotations/test.csv --checkpoint "$OUT"

echo ""
echo "==> 完成。权重保存在 ${OUT}，可下载回本地再复评。"
