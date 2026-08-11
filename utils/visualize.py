"""可视化：t-SNE 把图像 / 文本嵌入降到 2 维，观察两种模态的对齐情况。"""
from typing import List, Optional

import torch

# 无图形界面的服务器上也能保存图片
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.manifold import TSNE


def _setup_cjk_font():
    """设置中文字体，避免中文标题/图例渲染成方框（tofu）。

    matplotlib 默认的 DejaVu Sans 不含中文，这里从系统已安装字体里
    找一个常见中文字体；找不到时保持默认（仅标题乱码，不影响数据）。
    """
    candidates = [
        "Microsoft YaHei", "SimHei",               # Windows
        "PingFang SC", "Heiti SC", "Hiragino Sans GB",  # macOS
        "Noto Sans CJK SC", "Source Han Sans SC",  # Linux
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False  # 避免负号显示为方块


def plot_tsne(
    image_emb: torch.Tensor,
    text_emb: torch.Tensor,
    sample: int = 150,
    save_path: str = "tsne.png",
    title: str = "图文嵌入对齐 (t-SNE)",
) -> str:
    """画图：蓝色圆点=图片，橙色叉=文本。

    Args:
        image_emb: (N, D) 归一化图片嵌入。
        text_emb:  (M, D) 归一化文本嵌入。
        sample:    每种模态最多采样多少个点（t-SNE 点数太多会很慢）。
        save_path: 输出 PNG 路径。
    Returns:
        保存路径。
    """
    _setup_cjk_font()  # 让中文标题/图例正常显示

    n = min(sample, image_emb.shape[0])
    m = min(sample, text_emb.shape[0])
    if n + m < 6:
        raise ValueError("点数太少，无法做 t-SNE，请增大 sample")

    x = torch.cat([image_emb[:n], text_emb[:m]], dim=0).numpy()
    # perplexity 必须严格小于样本数，且对少样本要设低一些
    perplexity = min(30, (n + m) // 4)
    perplexity = max(5, min(perplexity, (n + m) - 1))

    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    xy = tsne.fit_transform(x)

    plt.figure(figsize=(8, 6))
    plt.scatter(xy[:n, 0], xy[:n, 1], c="tab:blue", s=14, label="图片", alpha=0.7)
    plt.scatter(xy[n:, 0], xy[n:, 1], c="tab:orange", s=14, marker="x", label="文本", alpha=0.7)
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path
