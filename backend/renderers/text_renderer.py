import os
import numpy as np
import matplotlib.pyplot as plt


def render_text_attribution(
    tokens: list[str],
    attribution: np.ndarray,
    output_path: str,
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    attr = attribution.flatten()
    if len(attr) > len(tokens):
        attr = attr[:len(tokens)]
    elif len(attr) < len(tokens):
        attr = np.pad(attr, (0, len(tokens) - len(attr)))

    attr_max = np.abs(attr).max(initial=0)
    if attr_max > 0:
        attr = attr / attr_max

    # Render as horizontal bar chart with token labels
    fig, ax = plt.subplots(figsize=(6, max(2, len(tokens) * 0.4)), dpi=100)

    colors = np.where(attr < 0, "#2563eb", "#e45756")

    y_pos = np.arange(len(tokens))
    ax.barh(y_pos, attr, color=colors, edgecolor="gray", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tokens, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Attribution", fontsize=10)
    ax.axvline(0, color="#475569", linewidth=0.9)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_title("Token Attribution", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    return output_path
