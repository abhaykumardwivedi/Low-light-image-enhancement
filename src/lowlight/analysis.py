"""Analysis: charts and tables made ONLY from saved result files (PID 9.7 and 9.9).

Nothing here runs a model. Every chart reads `results/<experiment>/*.csv`, so the analysis can be
repeated at any time (`python -m lowlight.cli analyse --exp e1`) and every number in a chart can
be traced back to a file.

E4 (class-wise analysis) is also here, because it only re-uses the outputs of E1 and E2.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from lowlight.config import CONFIG_DIR, DARKNESS_LEVEL_NAMES, load_config
from lowlight.labels import CLASSES
from lowlight.runner import (
    METHOD_ORDER,
    experiment_dir,
    now,
    read_csv,
    run_log,
    write_csv,
    write_meta,
)

logger = logging.getLogger(__name__)

EXPERIMENT_DIR = CONFIG_DIR / "experiments"


def find_config(exp: str) -> Path:
    """Config file for a short or full experiment name: 'e1' -> configs/experiments/e1_*.yaml."""
    exact = EXPERIMENT_DIR / f"{exp}.yaml"
    if exact.is_file():
        return exact
    matches = sorted(EXPERIMENT_DIR.glob(f"{exp}_*.yaml"))
    if len(matches) != 1:
        known = sorted(p.stem for p in EXPERIMENT_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"No single experiment config for {exp!r}. Known: {known}")
    return matches[0]


def num(x: Any) -> float:
    """CSV text -> float ('' or 'None' -> NaN)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def is_true(x: Any) -> bool:
    return x is True or str(x) == "True"


def _order(method: str) -> int:
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else 99


def load_summary(exp_dir: Path) -> list[dict[str, str]]:
    path = exp_dir / "summary.csv"
    return read_csv(path) if path.is_file() else []


# --------------------------------------------------------------------------------------------
# Per-experiment charts
# --------------------------------------------------------------------------------------------


def chart_real(exp_dir: Path, rows: list[dict[str, str]], title_prefix: str) -> list[Path]:
    """E1 / E7: bar charts of mIoU (with CI) and of the change vs none, one pair per model."""
    from lowlight.viz import plot_diff_bars, plot_miou_bars

    out = []
    for model in sorted({r["model"] for r in rows}):
        sub = sorted(
            [r for r in rows if r["model"] == model and r["level"] == "real"],
            key=lambda r: _order(r["method"]),
        )
        if not sub:
            continue
        methods = [r["method"] for r in sub]
        p = exp_dir / "figures" / f"miou_{model}"
        plot_miou_bars(
            methods,
            [num(r["miou"]) for r in sub],
            [num(r["miou_ci_low"]) for r in sub],
            [num(r["miou_ci_high"]) for r in sub],
            f"{title_prefix}: mIoU per method ({model}), 95% CI",
            p,
        )
        out.append(p)
        rest = [r for r in sub if r["method"] != "none"]
        if rest:
            p = exp_dir / "figures" / f"diff_{model}"
            plot_diff_bars(
                [r["method"] for r in rest],
                [num(r["diff_vs_none"]) for r in rest],
                [num(r["diff_ci_low"]) for r in rest],
                [num(r["diff_ci_high"]) for r in rest],
                f"{title_prefix}: change vs none ({model}), 95% CI",
                p,
            )
            out.append(p)
    return out


def chart_darkness(exp_dir: Path, rows: list[dict[str, str]]) -> list[Path]:
    """E2: mIoU vs darkness level per method, and the noise ablation at the extra level."""
    from lowlight.viz import plot_darkness_lines, plot_grouped_bars

    out = []
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model and is_true(r["noise"])]
        levels = [lv for lv in DARKNESS_LEVEL_NAMES if any(r["level"] == lv for r in sub)]
        if not levels:
            continue
        series: dict[str, list[float]] = {}
        for method in sorted({r["method"] for r in sub}, key=_order):
            vals = []
            for lv in levels:
                match = [num(r["miou"]) for r in sub if r["method"] == method and r["level"] == lv]
                vals.append(match[0] if match else math.nan)
            series[method] = vals
        p = exp_dir / "figures" / f"darkness_{model}"
        plot_darkness_lines(levels, series, f"mIoU vs darkness ({model})", p)
        out.append(p)

        ablation = [r for r in rows if r["model"] == model and not is_true(r["noise"])]
        for lv in sorted({r["level"] for r in ablation}):
            methods = sorted({r["method"] for r in ablation if r["level"] == lv}, key=_order)
            with_noise = [_pick(sub, m, lv) for m in methods]
            without = [_pick(ablation, m, lv) for m in methods]
            p = exp_dir / "figures" / f"noise_ablation_{model}_{lv}"
            plot_grouped_bars(
                methods,
                {"with noise": with_noise, "brightness only (no noise)": without},
                "mIoU (%)",
                f"Effect of noise at {lv} ({model})",
                p,
            )
            out.append(p)
    return out


def _pick(rows: list[dict[str, str]], method: str, level: str) -> float:
    match = [num(r["miou"]) for r in rows if r["method"] == method and r["level"] == level]
    return match[0] if match else math.nan


def chart_sweep(exp_dir: Path, rows: list[dict[str, str]]) -> list[Path]:
    """E3: gamma line, adaptive target line, CLAHE clip x tile heatmap, gamma_clahe table."""
    from lowlight.viz import plot_heatmap, plot_line

    out = []
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        for method, key, label in (
            ("gamma", "gamma", "gamma value (smaller = stronger brightening)"),
            ("adaptive_gamma", "target_mean", "target mean lightness"),
        ):
            pts = sorted(
                (json.loads(r["params"])[key], num(r["miou"]))
                for r in sub
                if r["method"] == method and key in json.loads(r["params"])
            )
            if len(pts) > 1:
                p = exp_dir / "figures" / f"sweep_{method}_{model}"
                plot_line(
                    [x for x, _ in pts],
                    [y for _, y in pts],
                    label,
                    f"E3: {method} sweep on the tuning split ({model})",
                    p,
                    method,
                )
                out.append(p)
        clahe = [r for r in sub if r["method"] == "clahe"]
        if len(clahe) > 1:
            clips = sorted({json.loads(r["params"])["clip_limit"] for r in clahe})
            tiles = sorted({json.loads(r["params"])["tile_grid"] for r in clahe})
            grid = np.full((len(clips), len(tiles)), np.nan)
            for r in clahe:
                prm = json.loads(r["params"])
                grid[clips.index(prm["clip_limit"]), tiles.index(prm["tile_grid"])] = 100 * num(
                    r["miou"]
                )
            p = exp_dir / "figures" / f"sweep_clahe_{model}"
            plot_heatmap(
                grid,
                [f"clip {c:g}" for c in clips],
                [f"tile {t}" for t in tiles],
                f"E3: CLAHE mIoU (%) ({model})",
                p,
                "mIoU (%)",
            )
            out.append(p)
    return out


def chart_speed(exp_dir: Path, cfg: dict[str, Any]) -> list[Path]:
    """E5: scatter of total time per image vs mIoU, using the accuracy of `accuracy_from`."""
    from lowlight.viz import plot_speed_scatter

    speed_path = exp_dir / "speed.csv"
    acc_name = cfg.get("accuracy_from")
    if not speed_path.is_file() or not acc_name:
        return []
    speed = read_csv(speed_path)
    acc = load_summary(experiment_dir(cfg, acc_name))
    model = cfg.get("accuracy_model", "segformer_b0")
    infer = [num(s["median_ms"]) for s in speed if s["kind"] == "model" and s["name"] == model]
    if not acc or not infer:
        return []
    points = []
    for s in speed:
        if s["kind"] != "method":
            continue
        miou = [
            num(r["miou"])
            for r in acc
            if r["model"] == model and r["method"] == s["name"] and r["level"] == "real"
        ]
        if miou:
            points.append((s["name"], num(s["median_ms"]) + infer[0], miou[0]))
    if not points:
        return []
    p = exp_dir / "figures" / f"time_vs_miou_{model}"
    plot_speed_scatter(points, f"Speed vs accuracy ({model})", p)
    return [p]


def chart_selector(exp_dir: Path) -> list[Path]:
    """E6: bar chart comparing the selection strategies on the evaluation split."""
    from lowlight.viz import plot_selector_bars

    rows = load_summary(exp_dir)
    if not rows:
        return []
    p = exp_dir / "figures" / "selector_comparison"
    plot_selector_bars(
        [r["strategy"] for r in rows],
        [num(r["miou"]) for r in rows],
        [num(r["miou_ci_low"]) for r in rows],
        [num(r["miou_ci_high"]) for r in rows],
        "E6: adaptive selector vs fixed methods (evaluation split)",
        p,
    )
    return [p]


def analyse(cfg: dict[str, Any]) -> list[Path]:
    """Rebuild every chart of one experiment from its saved files. Returns the chart paths
    (without extension; each exists as .png and .pdf)."""
    exp_dir = experiment_dir(cfg)
    kind = cfg.get("type", "conditions")
    out: list[Path] = []
    if kind == "conditions":
        rows = load_summary(exp_dir)
        if not rows:
            logger.warning("%s has no summary.csv yet (not yet run)", exp_dir)
            return []
        if cfg.get("write_best_params"):
            out += chart_sweep(exp_dir, rows)
        if any(r["level"] == "real" for r in rows) and not cfg.get("write_best_params"):
            out += chart_real(exp_dir, rows, cfg["experiment"].split("_")[0].upper())
        if any(r["level"] in DARKNESS_LEVEL_NAMES for r in rows):
            out += chart_darkness(exp_dir, rows)
    elif kind == "speed":
        out += chart_speed(exp_dir, cfg)
    elif kind == "classwise":
        out += chart_classwise(exp_dir)
    elif kind == "selector":
        out += chart_selector(exp_dir)
    return out


# --------------------------------------------------------------------------------------------
# E4: class-wise analysis
# --------------------------------------------------------------------------------------------


def classwise_deltas(per_class: list[dict[str, str]], source: str, level: str) -> list[dict]:
    """IoU(method) - IoU(none) for every class, per model, at one level (noise on)."""
    rows = [r for r in per_class if r["level"] == level and is_true(r["noise"])]
    out = []
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        base = [r for r in sub if r["method"] == "none"]
        if not base:
            continue
        b = base[0]
        for r in sorted(sub, key=lambda r: _order(r["method"])):
            if r["method"] == "none":
                continue
            deltas = {c: num(r[c]) - num(b[c]) for c in CLASSES}
            finite = [v for v in deltas.values() if np.isfinite(v)]
            out.append(
                {
                    "source": source,
                    "model": model,
                    "level": level,
                    "method": r["method"],
                    "params": r["params"],
                    **deltas,
                    "mean_delta": float(np.mean(finite)) if finite else math.nan,
                }
            )
    return out


def run_classwise(cfg: dict[str, Any]) -> Path:
    """E4: compute per-class IoU changes from the saved E1/E2 per_class.csv files."""
    exp_dir = experiment_dir(cfg)
    with run_log(exp_dir):
        rows: list[dict[str, Any]] = []
        missing = []
        for src in cfg.get("sources", []):
            path = experiment_dir(cfg, src["experiment"]) / "per_class.csv"
            if not path.is_file():
                missing.append(src["experiment"])
                logger.warning("%s not found (run %s first)", path, src["experiment"])
                continue
            rows += classwise_deltas(read_csv(path), src["experiment"], src.get("level", "real"))
        fields = ["source", "model", "level", "method", "params", *CLASSES, "mean_delta"]
        write_csv(exp_dir / "delta_iou.csv", rows, fields)

        # Which classes gain or lose most on average over all methods and sources.
        ranking = []
        for c in CLASSES:
            vals = [r[c] for r in rows if np.isfinite(r[c])]
            ranking.append(
                {
                    "class": c,
                    "mean_delta": float(np.mean(vals)) if vals else math.nan,
                    "n": len(vals),
                }
            )
        ranking.sort(key=lambda r: -r["mean_delta"] if np.isfinite(r["mean_delta"]) else math.inf)
        write_csv(exp_dir / "class_ranking.csv", ranking)
        chart_classwise(exp_dir)
        write_meta(exp_dir, cfg, {"missing_sources": missing, "end": now()})
    return exp_dir


def chart_classwise(exp_dir: Path) -> list[Path]:
    """E4 heatmaps: rows = methods, columns = classes, cells = change in IoU (points)."""
    from lowlight.viz import plot_heatmap

    path = exp_dir / "delta_iou.csv"
    if not path.is_file():
        return []
    rows = read_csv(path)
    out = []
    for key in sorted({(r["source"], r["model"], r["level"]) for r in rows}):
        sub = [r for r in rows if (r["source"], r["model"], r["level"]) == key]
        if not sub:
            continue
        values = np.array([[100 * num(r[c]) for c in CLASSES] for r in sub])
        source, model, level = key
        p = exp_dir / "figures" / f"delta_iou_{source.split('_')[0]}_{model}_{level}"
        plot_heatmap(
            values,
            [r["method"] for r in sub],
            list(CLASSES),
            f"Change in IoU vs none, per class ({source.split('_')[0].upper()}, {model}, {level})",
            p,
            "change in IoU (points)",
            diverging=True,
        )
        out.append(p)
    return out


def analyse_by_name(exp: str, overrides: dict[str, Any] | None = None) -> list[Path]:
    """Load the config of 'e1' (or a full name) and rebuild its charts."""
    return analyse(load_config(find_config(exp), overrides))
