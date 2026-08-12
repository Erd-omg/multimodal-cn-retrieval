#!/usr/bin/env bash
# 一键流程：零样本基线评估 -> 微调 -> 微调后评估
#
# 用法：
#   bash run.sh data/annotations           # 全量/冻结微调（默认）
#   bash run.sh data/annotations --lora    # LoRA 参数高效微调
set -euo pipefail

CSV_DIR="${1:-data/annotations}"
LORA_MODE=false

# 解析 --lora 标志
for arg in "$@"; do
    if [ "$arg" = "--lora" ]; then
        LORA_MODE=true
    fi
done

echo "========== 1/3 零样本基线评估 =========="
python eval.py --csv "$CSV_DIR/test.csv"

if $LORA_MODE; then
    echo "========== 2/3 LoRA 微调训练 =========="
    python train.py \
        --train_csv "$CSV_DIR/train.csv" \
        --val_csv "$CSV_DIR/val.csv" \
        --output_dir output/lora \
        --lora --batch_size 4 --epochs 1 --lr 5e-5

    echo "========== 3/3 LoRA 微调后评估 =========="
    python eval.py --csv "$CSV_DIR/test.csv" --checkpoint output/lora

    echo ""
    echo "全部完成！LoRA 模型位于 output/lora/"
    echo ""
    echo "启动演示系统："
    echo "  python app.py --csv $CSV_DIR/test.csv --checkpoint output/lora"
    echo ""
    echo "A&U 质量分析（含 LoRA 四组对比）："
    echo "  python analysis/embedding_quality.py --csv $CSV_DIR/test.csv --checkpoint_lora output/lora"
else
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
fi
