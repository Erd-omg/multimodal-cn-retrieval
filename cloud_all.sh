#!/usr/bin/env bash
# 云端完整实验矩阵：10 组（零样本 + 9 组微调）→ 评估 → A&U
# 前提：依赖已装好（torch 2.6 + torchvision 0.21 + transformers/peft/safetensors）
# 用法：bash cloud_all.sh
#
# lr/epoch 来自本地 checkpoint 的 trainer_state.json（真实配置）：
#   冻结 2e-5/1ep；全量原 bs=2 用 1e-5/1ep；LoRA 用 5e-5/1ep
# 全量家族额外跑 2e-5/2ep 一套，做 lr/epoch 敏感性对照。
set -euo pipefail

export HF_ENDPOINT=https://hf-mirror.com
# 模型/权重缓存放数据盘，避免塞满系统盘
export HF_HOME=${HF_HOME:-/root/autodl-tmp/hf_cache}

TRAIN="data/annotations/train.csv"
VAL="data/annotations/val.csv"
TEST="data/annotations/test.csv"

echo "==> [零样本] 直接评估预训练模型"
python eval.py --csv "$TEST"

train_eval() {
  local label="$1"; local out="$2"; shift 2
  echo ""
  echo "================================================================"
  echo "==> [${label}] 训练 → 评估"
  echo "================================================================"
  python train.py --train_csv "$TRAIN" --val_csv "$VAL" --output_dir "$out" "$@"
  python eval.py --csv "$TEST" --checkpoint "$out"
}

# ---------- 基线（与原本地真实配置一致）----------
train_eval "冻结 bs=4 (2e-5/1ep)"  output/frozen_bs4     --freeze vision --batch_size 4  --epochs 1 --lr 2e-5
train_eval "LoRA bs=4 (5e-5/1ep)"  output/lora_bs4       --lora          --batch_size 4  --epochs 1 --lr 5e-5

# ---------- 全量家族：lr/epoch 敏感性（bs × {1e-5/1ep, 2e-5/2ep}）----------
train_eval "全量 bs=2 (1e-5/1ep)"  output/full_bs2_lr1e5   --batch_size 2  --epochs 1 --lr 1e-5
train_eval "全量 bs=2 (2e-5/2ep)"  output/full_bs2_lr2e5   --batch_size 2  --epochs 2 --lr 2e-5
train_eval "全量 bs=32 (1e-5/1ep)" output/full_bs32_lr1e5  --batch_size 32 --epochs 1 --lr 1e-5
train_eval "全量 bs=32 (2e-5/2ep)" output/full_bs32_lr2e5  --batch_size 32 --epochs 2 --lr 2e-5
# bs=64 显存最紧，统一加梯度检查点保平安
train_eval "全量 bs=64 (1e-5/1ep)" output/full_bs64_lr1e5  --batch_size 64 --epochs 1 --lr 1e-5 --gradient_checkpointing
train_eval "全量 bs=64 (2e-5/2ep)" output/full_bs64_lr2e5  --batch_size 64 --epochs 2 --lr 2e-5 --gradient_checkpointing

# ---------- LoRA 大 batch ----------
train_eval "LoRA bs=32 (5e-5/1ep)" output/lora_bs32      --lora          --batch_size 32 --epochs 1 --lr 5e-5

echo ""
echo "==> A&U 嵌入空间质量对比（10 组）"
python analysis/embedding_quality.py \
    --csv "$TEST" \
    --checkpoints "零样本:,冻结bs4:output/frozen_bs4,LoRAbs4:output/lora_bs4,全量bs2_1e5:output/full_bs2_lr1e5,全量bs2_2e5:output/full_bs2_lr2e5,全量bs32_1e5:output/full_bs32_lr1e5,全量bs32_2e5:output/full_bs32_lr2e5,全量bs64_1e5:output/full_bs64_lr1e5,全量bs64_2e5:output/full_bs64_lr2e5,LoRAbs32:output/lora_bs32"

echo ""
echo "==> 全部完成"
