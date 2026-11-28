"""Pictures and charts (PID Section 9.9).

Image helpers (colourised masks, overlays, error maps, comparison grids, legend) use only NumPy and
OpenCV, so they run anywhere. Charts use matplotlib, which is imported only inside the chart
functions (it is preinstalled on Colab).

IMAGE RULE: images are RGB uint8 (H, W, 3); masks are uint8 (H, W) trainIds with 255 = ignore.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from lowlight.labels import CLASSES, IGNORE_COLOR, IGNORE_INDEX, PALETTE

# One fixed colour per method in every chart (Okabe-Ito palette, readable with colour blindness).
METHOD_COLORS = {
    "none": "#000000",
    "gamma": "#E69F00",
    "he": "#56B4E9",
    "clahe": "#009E73",
    "gamma_clahe": "#D55E00",
    "adaptive_gamma": "#CC79A7",
    "agcwd": "#0072B2",
    "zero_dce_pp": "#F0E442",
}

_MASK_LUT = np.zeros((256, 3), dtype=np.uint8)
_MASK_LUT[: len(PALETTE)] = PALETTE
_MASK_LUT[IGNORE_INDEX] = IGNORE_COLOR


def colorize(mask: np.ndarray) -> np.ndarray:
    """Turn a trainId mask into an RGB picture with the Cityscapes colours (ignore = black)."""
    return _MASK_LUT[mask]


def overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend the coloured mask over the image; ignored pixels show the plain image."""
    color = colorize(mask).astype(np.float32)
    out = img.astype(np.float32)
    keep = mask != IGNORE_INDEX
    out[keep] = (1 - alpha) * out[keep] + alpha * color[keep]
    return np.rint(out).astype(np.uint8)


def error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Green = correct, red = wrong, black = ignored in the ground truth."""
    out = np.zeros((*gt.shape, 3), dtype=np.uint8)
    valid = gt != IGNORE_INDEX
    out[valid & (pred == gt)] = (0, 200, 0)
    out[valid & (pred != gt)] = (220, 0, 0)
    return out


def _label_bar(text: str, width: int, height: int = 28) -> np.ndarray:
    bar = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        bar, text, (6, height - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA
    )
    return bar


def _fit(img: np.ndarray, width: int) -> np.ndarray:
    """Resize to `width` keeping the aspect ratio (nearest neighbour keeps mask colours exact)."""
    h, w = img.shape[:2]
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_NEAREST)


def comparison_grid(
    rows: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, float | None]],
    tile_width: int = 320,
) -> np.ndarray:
    """One row per method: [enhanced image | predicted mask | error map].

    Args:
        rows: (method name, enhanced image, predicted mask, ground truth or None, mIoU or None).
            Without ground truth, the third column is left blank.
    """
    out_rows = []
    for name, img, pred, gt, miou in rows:
        tiles = [_fit(img, tile_width), _fit(colorize(pred), tile_width)]
        if gt is not None:
            tiles.append(_fit(error_map(pred, gt), tile_width))
        else:
            tiles.append(np.full_like(tiles[0], 255))
        row = np.concatenate(tiles, axis=1)
        title = name if miou is None or np.isnan(miou) else f"{name}   mIoU {100 * miou:.1f}%"
        out_rows.append(np.concatenate([_label_bar(title, row.shape[1]), row], axis=0))
    return np.concatenate(out_rows, axis=0)


def legend(columns: int = 4, cell: tuple[int, int] = (190, 24)) -> np.ndarray:
    """A picture of the 19 class colours with their names."""
    cw, ch = cell
    n_rows = -(-len(CLASSES) // columns)  # ceiling division
    img = np.full((n_rows * ch, columns * cw, 3), 255, dtype=np.uint8)
    for i, name in enumerate(CLASSES):
        r, c = divmod(i, columns)
        x, y = c * cw, r * ch
        img[y + 4 : y + ch - 4, x + 4 : x + 24] = PALETTE[i]
        cv2.putText(img, name, (x + 30, y + ch - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return img


# --------------------------------------------------------------------------------------------
# Charts (matplotlib)
# --------------------------------------------------------------------------------------------


def _plt():
    import matplotlib

    matplotlib.use("Agg")  # draw to files, no screen needed
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig, path_without_ext: str | Path) -> None:
    """Save a chart as PNG (200 dpi) and PDF, as the PID asks for the report."""
    path = Path(path_without_ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")


def plot_l_histograms(images: dict[str, np.ndarray], path_without_ext: str | Path) -> None:
    """L-channel histogram of each version of one image (e.g. none, gamma, clahe ...)."""
    from lowlight.features import l_histogram

    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.linspace(0, 1, 256)
    for name, img in images.items():
        ax.plot(x, l_histogram(img), label=name, color=METHOD_COLORS.get(name), linewidth=1.5)
    ax.set_xlabel("lightness L (0 = black, 1 = white)")
    ax.set_ylabel("share of pixels")
    ax.set_title("Lightness histogram before and after enhancement")
    ax.legend()
    save_figure(fig, path_without_ext)
    plt.close(fig)


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, "#777777")


def plot_miou_bars(
    methods: Sequence[str],
    miou: Sequence[float],
    ci_low: Sequence[float],
    ci_high: Sequence[float],
    title: str,
    path_without_ext: str | Path,
) -> None:
    """Bar chart of mIoU (%) per method with 95% CI error bars (E1)."""
    plt = _plt()
    m = 100 * np.asarray(miou, float)
    lo = np.clip(m - 100 * np.asarray(ci_low, float), 0, None)
    hi = np.clip(100 * np.asarray(ci_high, float) - m, 0, None)
    err = np.nan_to_num(np.vstack([lo, hi]))
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(methods)), 4))
    ax.bar(range(len(methods)), m, color=[_color(x) for x in methods], yerr=err, capsize=4)
    ax.set_xticks(range(len(methods)), methods, rotation=30, ha="right")
    ax.set_ylabel("mIoU (%)")
    ax.set_title(title)
    for i, v in enumerate(m):
        top = v + (hi[i] if np.isfinite(hi[i]) else 0)  # label above the error bar
        ax.text(i, top + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_diff_bars(
    methods: Sequence[str],
    diff: Sequence[float],
    ci_low: Sequence[float],
    ci_high: Sequence[float],
    title: str,
    path_without_ext: str | Path,
) -> None:
    """Change in mIoU vs `none` (percentage points) with 95% CI; zero line marked."""
    plt = _plt()
    d = 100 * np.asarray(diff, float)
    lo = np.clip(d - 100 * np.asarray(ci_low, float), 0, None)
    hi = np.clip(100 * np.asarray(ci_high, float) - d, 0, None)
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(methods)), 4))
    ax.bar(range(len(methods)), d, color=[_color(x) for x in methods])
    ax.errorbar(
        range(len(methods)),
        d,
        yerr=np.nan_to_num(np.vstack([lo, hi])),
        fmt="none",
        ecolor="k",
        capsize=4,
    )
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(range(len(methods)), methods, rotation=30, ha="right")
    ax.set_ylabel("change in mIoU vs none (points)")
    ax.set_title(title)
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_darkness_lines(
    levels: Sequence[str],
    series: dict[str, Sequence[float]],
    title: str,
    path_without_ext: str | Path,
) -> None:
    """mIoU (%) vs darkness level, one line per method (E2)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, values in series.items():
        ax.plot(
            levels,
            100 * np.asarray(values, float),
            marker="o",
            label=method,
            color=_color(method),
            linewidth=2.5 if method == "none" else 1.6,
            linestyle="--" if method == "none" else "-",
        )
    ax.set_xlabel("darkness level (L0 = original daylight, L4 = very dark)")
    ax.set_ylabel("mIoU (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_grouped_bars(
    groups: Sequence[str],
    series: dict[str, Sequence[float]],
    ylabel: str,
    title: str,
    path_without_ext: str | Path,
) -> None:
    """Grouped bars, e.g. methods (groups) x {with noise, without noise} (series)."""
    plt = _plt()
    n = len(series)
    width = 0.8 / max(n, 1)
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(groups)), 4))
    hatches = ["", "//", "..", "xx"]
    for j, (name, values) in enumerate(series.items()):
        xs = np.arange(len(groups)) + (j - (n - 1) / 2) * width
        ax.bar(
            xs,
            100 * np.asarray(values, float),
            width,
            label=name,
            color=[_color(g) for g in groups],
            hatch=hatches[j % 4],
            edgecolor="k",
        )
    ax.set_xticks(range(len(groups)), groups, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_line(
    x: Sequence[float],
    y: Sequence[float],
    xlabel: str,
    title: str,
    path_without_ext: str | Path,
    method: str = "gamma",
) -> None:
    """Simple mIoU (%) vs one parameter line chart (E3 gamma and target_mean sweeps)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, 100 * np.asarray(y, float), marker="o", color=_color(method))
    best = int(np.nanargmax(y)) if len(y) else 0
    if len(y):
        ax.scatter([x[best]], [100 * y[best]], s=120, facecolors="none", edgecolors="k", zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mIoU (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_heatmap(
    values: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    path_without_ext: str | Path,
    cbar_label: str,
    diverging: bool = False,
    fmt: str = "{:.1f}",
) -> None:
    """Heatmap with the number written in each cell (E3 CLAHE sweep, E4 class-wise changes).

    diverging=True uses a red-white-blue scale centred on zero (blue = better, red = worse).
    """
    plt = _plt()
    v = np.asarray(values, float)
    fig, ax = plt.subplots(
        figsize=(max(5, 0.55 * len(col_labels) + 2), max(3, 0.45 * len(row_labels) + 1.5))
    )
    if diverging:
        lim = np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1.0
        im = ax.imshow(v, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    else:
        im = ax.imshow(v, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=60, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label=cbar_label)
    ax.set_title(title)
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_speed_scatter(
    points: Sequence[tuple[str, float, float]], title: str, path_without_ext: str | Path
) -> None:
    """Total time per image (ms) vs mIoU (%) for each method (E5). points = (method, ms, miou)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for method, ms, miou in points:
        ax.scatter(ms, 100 * miou, s=70, color=_color(method), label=method, edgecolors="k")
        ax.annotate(method, (ms, 100 * miou), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("total time per image: enhancement + segmentation (ms)")
    ax.set_ylabel("mIoU (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    save_figure(fig, path_without_ext)
    plt.close(fig)


def plot_selector_bars(
    names: Sequence[str],
    miou: Sequence[float],
    ci_low: Sequence[float],
    ci_high: Sequence[float],
    title: str,
    path_without_ext: str | Path,
) -> None:
    """Selector comparison (E6): none / best fixed / rule / learned / oracle."""
    palette = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#999999"]
    plt = _plt()
    m = 100 * np.asarray(miou, float)
    lo = np.clip(m - 100 * np.asarray(ci_low, float), 0, None)
    hi = np.clip(100 * np.asarray(ci_high, float) - m, 0, None)
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(names)), 4))
    colors = [palette[i % len(palette)] for i in range(len(names))]
    ax.bar(range(len(names)), m, color=colors, yerr=np.nan_to_num(np.vstack([lo, hi])), capsize=4)
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax.set_ylabel("mIoU (%)")
    ax.set_title(title)
    for i, v in enumerate(m):
        top = v + (hi[i] if np.isfinite(hi[i]) else 0)  # label above the error bar
        ax.text(i, top + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    save_figure(fig, path_without_ext)
    plt.close(fig)
