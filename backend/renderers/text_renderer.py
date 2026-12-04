import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def render_text_attribution(
    words: list[str],
    attribution: np.ndarray,
    output_path: str,
    directionality: str = "signed",
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    attr = attribution.flatten()
    if len(attr) > len(words):
        attr = attr[:len(words)]
    elif len(attr) < len(words):
        attr = np.pad(attr, (0, len(words) - len(attr)))

    # Signed contributions use opposing colors. Sensitivity/variance magnitude has
    # no direction and therefore gets one neutral brown color.
    unsigned = directionality == "unsigned"
    colors = ["#9a5b2b"] * len(attr) if unsigned else np.where(attr < 0, "#2563eb", "#e45756")

    fig, ax = plt.subplots(figsize=(7, max(2, len(words) * 0.4)), dpi=100)
    y_pos = np.arange(len(words))
    ax.barh(y_pos, attr, color=colors, edgecolor="gray", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized attribution magnitude" if unsigned else "Normalized word attribution", fontsize=10)
    if unsigned:
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.legend(handles=[Patch(facecolor="#9a5b2b", label="Magnitude (directionless)")], loc="lower right", frameon=False, fontsize=8)
    else:
        ax.axvline(0, color="#475569", linewidth=0.9)
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.legend(handles=[Patch(facecolor="#e45756", label="Positive"), Patch(facecolor="#2563eb", label="Negative")], loc="lower right", frameon=False, fontsize=8)
    ax.set_title("Word Attribution", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)

    return output_path
