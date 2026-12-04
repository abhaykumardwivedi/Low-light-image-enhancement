"""Helpers for the web app: scene breakdown of a mask, batch rows and the published findings.

Nothing here needs PyTorch or Streamlit, so it is easy to test. The findings are read from the
CSV files in `results/` at run time, so the web app never shows a number that our code did not
produce (rule 2).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from lowlight.features import lightness
from lowlight.labels import CLASSES, IGNORE_INDEX, NUM_CLASSES, PALETTE

# Classes grouped into the few things a road user or a city planner cares about.
GROUPS: dict[str, tuple[str, ...]] = {
    "Road and sidewalk": ("road", "sidewalk"),
    "Vehicles": ("car", "truck", "bus", "train", "motorcycle", "bicycle"),
    "People": ("person", "rider"),
    "Traffic lights and signs": ("traffic light", "traffic sign"),
    "Buildings and structures": ("building", "wall", "fence", "pole"),
    "Vegetation and terrain": ("vegetation", "terrain"),
    "Sky": ("sky",),
}

MODEL_LABELS = {
    "segformer_b0": "SegFormer-B0",
    "segformer_b2": "SegFormer-B2",
    "mask2former_swin_t": "Mask2Former Swin-T",
}


def mean_lightness(img: np.ndarray) -> float:
    """Average lightness of an RGB image, 0 (black) to 1 (white)."""
    return float(lightness(img).mean())


def class_coverage(mask: np.ndarray) -> list[dict[str, Any]]:
    """Share of the labelled pixels for every class present, largest first.

    Pixels with the ignore value (255) are left out of the total.
    """
    counts = np.bincount(mask[mask != IGNORE_INDEX].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    total = counts.sum()
    if total == 0:
        return []
    rows = [
        {
            "class": CLASSES[i],
            "share": float(counts[i] / total),
            "color": "#{:02x}{:02x}{:02x}".format(*PALETTE[i]),
        }
        for i in range(NUM_CLASSES)
        if counts[i] > 0
    ]
    return sorted(rows, key=lambda r: r["share"], reverse=True)


def group_coverage(mask: np.ndarray) -> dict[str, float]:
    """Share of the labelled pixels per group in GROUPS (every group listed, 0 if absent)."""
    shares = {r["class"]: r["share"] for r in class_coverage(mask)}
    return {g: sum(shares.get(c, 0.0) for c in classes) for g, classes in GROUPS.items()}


def present_objects(mask: np.ndarray, min_share: float = 0.002) -> list[str]:
    """Road-user classes that cover at least `min_share` of the image (for a short summary)."""
    watch = ("person", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light")
    return [
        r["class"] for r in class_coverage(mask) if r["class"] in watch and r["share"] >= min_share
    ]


def batch_row(
    name: str,
    original: np.ndarray,
    enhanced: np.ndarray,
    mask: np.ndarray,
    method: str,
    params: dict[str, Any],
    total_ms: float,
) -> dict[str, Any]:
    """One row of the batch report (percentages rounded for reading)."""
    groups = group_coverage(mask)
    return {
        "file": name,
        "lightness before": round(mean_lightness(original), 3),
        "lightness after": round(mean_lightness(enhanced), 3),
        "method": method,
        "parameters": json.dumps(params) if params else "",
        **{f"{g} (%)": round(100 * s, 1) for g, s in groups.items()},
        "road users seen": ", ".join(present_objects(mask)) or "none",
        "time (ms)": round(total_ms, 1),
    }


# ------------------------------------------------------------------ published findings
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _num(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _setting(params: str) -> str:
    """'{"gamma": 0.8}' -> 'gamma=0.8' (empty for no parameters)."""
    try:
        p = json.loads(params) if params else {}
    except json.JSONDecodeError:
        return params
    return ", ".join(
        f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in p.items()
    )


def headline_table(results_root: Path, experiment: str = "e1_real_night") -> list[dict[str, Any]]:
    """mIoU per model and method, and the change against `none` (E1 by default; also E7)."""
    rows = []
    for r in _read_csv(results_root / experiment / "summary.csv"):
        miou, diff = _num(r.get("miou")), _num(r.get("diff_vs_none"))
        lo, hi = _num(r.get("diff_ci_low")), _num(r.get("diff_ci_high"))
        rows.append(
            {
                "model": MODEL_LABELS.get(r["model"], r["model"]),
                "method": r["method"],
                "images": int(float(r["n_images"])) if r.get("n_images") else None,
                "mIoU (%)": None if miou is None else round(100 * miou, 1),
                "change (points)": None if diff is None else round(100 * diff, 1),
                "CI low": None if lo is None else round(100 * lo, 1),
                "CI high": None if hi is None else round(100 * hi, 1),
                "95% CI (points)": ""
                if lo is None or hi is None
                else f"{100 * lo:+.1f} to {100 * hi:+.1f}",
                "significant": r.get("significant") == "True",
            }
        )
    return rows


def best_per_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each model: the baseline mIoU and the method with the largest significant gain."""
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        base = next((r for r in mine if r["method"] == "none"), None)
        gains = [r for r in mine if r["significant"] and (r["change (points)"] or 0) > 0]
        best = max(gains, key=lambda r: r["change (points)"]) if gains else None
        out.append(
            {
                "model": model,
                "baseline mIoU (%)": None if base is None else base["mIoU (%)"],
                "best method": best["method"] if best else "none (no significant gain)",
                "gain (points)": best["change (points)"] if best else 0.0,
            }
        )
    return out


def speed_table(results_root: Path) -> list[dict[str, Any]]:
    """E5: median time per enhancement method and per model, from speed.csv."""
    return [
        {
            "what": r["kind"],
            "name": MODEL_LABELS.get(r["name"], r["name"]),
            "device": r["device"],
            "image size": r["image_size"],
            "median (ms)": round(float(r["median_ms"]), 1),
        }
        for r in _read_csv(results_root / "e5_speed" / "speed.csv")
    ]


def class_changes(results_root: Path) -> list[dict[str, Any]]:
    """E4: mean change in IoU per class (points), best first."""
    return [
        {"class": r["class"], "mean change (points)": round(100 * float(r["mean_delta"]), 2)}
        for r in _read_csv(results_root / "e4_classwise" / "class_ranking.csv")
    ]


def darkness_table(results_root: Path) -> list[dict[str, Any]]:
    """E2: mIoU (%) per model, darkness level and method (noise on; L3 without noise is marked)."""
    rows = []
    for r in _read_csv(results_root / "e2_controlled_darkness" / "summary.csv"):
        level = r["level"] if r.get("noise", "True") == "True" else f"{r['level']} (no noise)"
        rows.append(
            {
                "model": MODEL_LABELS.get(r["model"], r["model"]),
                "level": level,
                "method": r["method"],
                "mIoU (%)": round(100 * float(r["miou"]), 1),
                "significant": r.get("significant") == "True",
            }
        )
    return rows


def sweep_table(results_root: Path) -> list[dict[str, Any]]:
    """E3: mIoU (%) of every tried setting on the night TRAIN split, best setting marked."""
    best_path = results_root / "e3_param_sweep" / "best_params.json"
    best = (
        json.loads(best_path.read_text(encoding="utf-8"))["params"] if best_path.is_file() else {}
    )
    rows = []
    for r in _read_csv(results_root / "e3_param_sweep" / "summary.csv"):
        params = json.loads(r["params"]) if r.get("params") else {}
        rows.append(
            {
                "method": r["method"],
                "setting": _setting(r.get("params", "")) or "(no parameters)",
                "mIoU (%)": round(100 * float(r["miou"]), 2),
                "best": r["method"] != "none" and params == best.get(r["method"]),
            }
        )
    return rows


def selector_table(results_root: Path) -> list[dict[str, Any]]:
    """E6: each strategy (none, best fixed, rule, tree, forest, oracle) with its choices."""
    rows = []
    for r in _read_csv(results_root / "e6_selector" / "summary.csv"):
        diff = _num(r.get("diff_vs_none"))
        rows.append(
            {
                "strategy": r["strategy"],
                "mIoU (%)": round(100 * float(r["miou"]), 1),
                "change (points)": None if diff is None else round(100 * diff, 1),
                "significant": r.get("significant") == "True",
                "choices": json.loads(r["choices"]) if r.get("choices") else {},
            }
        )
    return rows


def selector_accuracy(results_root: Path) -> list[dict[str, Any]]:
    """E6: 5-fold cross-validation accuracy (%) of the learned selectors."""
    return [
        {"model": r["model"], "accuracy (%)": round(100 * float(r["cv_accuracy"]), 1)}
        for r in _read_csv(results_root / "e6_selector" / "cv_accuracy.csv")
    ]


def day_night_table(results_root: Path) -> list[dict[str, Any]]:
    """Model check without enhancement: mIoU (%) on daytime and night datasets."""
    names = {
        "kitti": "Day (KITTI)",
        "cityscapes": "Day (Cityscapes)",
        "nightcity": "Night (NightCity)",
        "acdc_night": "Night (ACDC)",
    }
    return [
        {
            "model": MODEL_LABELS.get(r["model"], r["model"]),
            "dataset": names.get(r["dataset"], r["dataset"]),
            "images": int(r["n_images"]),
            "mIoU (%)": round(100 * float(r["miou"]), 1),
        }
        for r in _read_csv(results_root / "m3_check" / "summary.csv")
    ]


def calibration_levels(results_root: Path) -> dict[str, Any]:
    """Mean lightness of each darkness level after calibration, and of real night images."""
    path = results_root / "calibration" / "calibration.json"
    if not path.is_file():
        return {}
    c = json.loads(path.read_text(encoding="utf-8"))
    return {
        "night": round(c["night_mean_l"], 3),
        "levels": {lv: round(v["mean_l"], 3) for lv, v in c.get("after", {}).items()},
    }


def class_delta_long(results_root: Path) -> list[dict[str, Any]]:
    """E4 in long form for a heatmap: one row per (comparison, class) with the IoU change."""
    rows = []
    for r in _read_csv(results_root / "e4_classwise" / "delta_iou.csv"):
        where = "real night" if r["level"] == "real" else f"darkness {r['level']}"
        label = f"{MODEL_LABELS.get(r['model'], r['model'])} | {where} | {r['method']}"
        for c in CLASSES:
            if r.get(c) not in (None, ""):
                rows.append(
                    {
                        "comparison": label,
                        "class": c,
                        "change (points)": round(100 * float(r[c]), 2),
                    }
                )
    return rows
