#!/usr/bin/env bash
# 云端完整实验矩阵：23 组训练/评估（零样本 + 22 组微调）→ 评估 → A&U(17 组)
# 前提：依赖已装好（torch 2.6 + torchvision 0.21 + transformers/peft/safetensors）
# 用法：bash cloud_all.sh
#
# lr/epoch 来自本地 checkpoint 的 trainer_state.json（真实配置）：
#   冻结 2e-5/1ep；全量原 bs=2 用 1e-5/1ep；LoRA 用 5e-5/1ep
# 全量家族额外跑 2e-5/2ep 一套，做 lr/epoch 敏感性对照。
# 本轮新增三类：
#   ① 全量 batch 中间点 bs=4/8/16（1e-5/1ep）：补齐 2→32 响应曲线 + full bs4 作 LoRA bs4 的同 batch 对照
#   ② LoRA rank 消融 r=4/8/32/64 @ bs=4（r=16 已有 output/lora_bs4）
#   ③ 关键格 3-seed 误差棒（seed=123/2026，42 已含）：full bs4 / full bs64@1e5 / LoRA bs4 r16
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

# ---------- 全量 batch 中间点：补齐 2→32 响应曲线 + full bs4 作 LoRA bs4 的同 batch 对照 ----------
train_eval "全量 bs=4 (1e-5/1ep)"   output/full_bs4_lr1e5   --batch_size 4  --epochs 1 --lr 1e-5
train_eval "全量 bs=8 (1e-5/1ep)"   output/full_bs8_lr1e5   --batch_size 8  --epochs 1 --lr 1e-5
train_eval "全量 bs=16 (1e-5/1ep)"  output/full_bs16_lr1e5  --batch_size 16 --epochs 1 --lr 1e-5

# ---------- LoRA rank 消融 @ bs=4（r=16 已有 output/lora_bs4） ----------
train_eval "LoRA bs=4 r=4 (5e-5/1ep)"   output/lora_bs4_r4   --lora --lora_r 4  --batch_size 4 --epochs 1 --lr 5e-5
train_eval "LoRA bs=4 r=8 (5e-5/1ep)"   output/lora_bs4_r8   --lora --lora_r 8  --batch_size 4 --epochs 1 --lr 5e-5
train_eval "LoRA bs=4 r=32 (5e-5/1ep)"  output/lora_bs4_r32  --lora --lora_r 32 --batch_size 4 --epochs 1 --lr 5e-5
train_eval "LoRA bs=4 r=64 (5e-5/1ep)"  output/lora_bs4_r64  --lora --lora_r 64 --batch_size 4 --epochs 1 --lr 5e-5

# ---------- 关键格多 seed 重复（误差棒；seed=123/2026，42 已在上面） ----------
for SEED in 123 2026; do
  train_eval "全量 bs=4 (1e-5/1ep) s=$SEED"  output/full_bs4_lr1e5_s$SEED  --batch_size 4  --epochs 1 --lr 1e-5 --seed $SEED
  train_eval "全量 bs=64 (1e-5/1ep) s=$SEED" output/full_bs64_lr1e5_s$SEED --batch_size 64 --epochs 1 --lr 1e-5 --gradient_checkpointing --seed $SEED
  train_eval "LoRA bs=4 r=16 (5e-5/1ep) s=$SEED" output/lora_bs4_r16_s$SEED --lora --batch_size 4 --epochs 1 --lr 5e-5 --seed $SEED
done

echo ""
echo "==> A&U 嵌入空间质量对比（17 组）"
python analysis/embedding_quality.py \
    --csv "$TEST" \
    --checkpoints "零样本:,冻结bs4:output/frozen_bs4,全量bs2_1e5:output/full_bs2_lr1e5,全量bs2_2e5:output/full_bs2_lr2e5,全量bs4_1e5:output/full_bs4_lr1e5,全量bs8_1e5:output/full_bs8_lr1e5,全量bs16_1e5:output/full_bs16_lr1e5,全量bs32_1e5:output/full_bs32_lr1e5,全量bs32_2e5:output/full_bs32_lr2e5,全量bs64_1e5:output/full_bs64_lr1e5,全量bs64_2e5:output/full_bs64_lr2e5,LoRAbs4:output/lora_bs4,LoRAbs4_r4:output/lora_bs4_r4,LoRAbs4_r8:output/lora_bs4_r8,LoRAbs4_r32:output/lora_bs4_r32,LoRAbs4_r64:output/lora_bs4_r64,LoRAbs32:output/lora_bs32"

echo ""
echo "==> 全部完成"
