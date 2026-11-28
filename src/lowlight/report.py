"""Report assets (PID Section 12): every final table and figure, rebuilt from `results/` files.

`python -m lowlight.cli report-assets` (or `scripts/make_report_assets.py`):
1. rebuilds the charts of every experiment from its saved CSV files (analysis.py);
2. writes each results table as CSV and as a Markdown table (easy to paste into Word);
3. copies every chart (PNG and PDF) and the sample grids into `results/report_assets/`;
4. writes `results/report_assets/RESULTS.md` and refreshes the results section of README.md.

No number is typed by hand anywhere: an experiment that has no result files yet is shown as
"not yet run".
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from pathlib import Path
from typing import Any

from lowlight.analysis import analyse, find_config, is_true, num
from lowlight.config import DARKNESS_LEVEL_NAMES, REPO_ROOT, load_config, resolve_path
from lowlight.runner import METHOD_ORDER, read_csv, write_csv

logger = logging.getLogger(__name__)

EXPERIMENTS = [
    ("e3_param_sweep", "E3 Parameter sweep (tuning split)"),
    ("e1_real_night", "E1 Real-night baseline"),
    ("e2_controlled_darkness", "E2 Controlled darkness"),
    ("e4_classwise", "E4 Class-wise analysis"),
    ("e5_speed", "E5 Speed"),
    ("e6_selector", "E6 Adaptive selector"),
    ("e7_cross_dataset", "E7 Cross-dataset (stretch)"),
]

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


def pct(x: Any, digits: int = 1) -> str:
    """0.4567 -> '45.7' (mIoU fractions shown as percentages); NaN -> '-'."""
    v = num(x)
    return "-" if not math.isfinite(v) else f"{100 * v:.{digits}f}"


def ci(lo: Any, hi: Any) -> str:
    a, b = pct(lo), pct(hi)
    return "-" if "-" in (a, b) else f"[{a}, {b}]"


def signed(x: Any) -> str:
    v = num(x)
    return "-" if not math.isfinite(v) else f"{100 * v:+.1f}"


def params_text(p: str) -> str:
    d = json.loads(p) if p else {}
    return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


def markdown_table(rows: list[dict[str, Any]]) -> str:
    """Rows (dicts with the same keys) -> a Markdown table."""
    if not rows:
        return "_no rows_\n"
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_table(out_dir: Path, name: str, rows: list[dict[str, Any]]) -> str:
    """Save a table as CSV and Markdown; return the Markdown text."""
    write_csv(out_dir / "tables" / f"{name}.csv", rows)
    md = markdown_table(rows)
    (out_dir / "tables" / f"{name}.md").write_text(md, encoding="utf-8")
    return md


def _order(method: str) -> int:
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else 99


# --------------------------------------------------------------------------------------------
# Tables per experiment
# --------------------------------------------------------------------------------------------


def tables_real(summary: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    """E1 / E7: one table per model."""
    out = {}
    for model in sorted({r["model"] for r in summary}):
        rows = sorted(
            [r for r in summary if r["model"] == model and r["level"] == "real"],
            key=lambda r: _order(r["method"]),
        )
        out[model] = [
            {
                "Method": r["method"],
                "Parameters": params_text(r["params"]) or "-",
                "Images": r["n_images"],
                "mIoU (%)": pct(r["miou"]),
                "95% CI": ci(r["miou_ci_low"], r["miou_ci_high"]),
                "Change vs none (points)": signed(r["diff_vs_none"]),
                "95% CI of change": ci(r["diff_ci_low"], r["diff_ci_high"]),
                "Significant": "yes"
                if is_true(r.get("significant"))
                else "no"
                if r["method"] != "none"
                else "-",
                "Wilcoxon p": "-"
                if not math.isfinite(num(r["wilcoxon_p"]))
                else f"{num(r['wilcoxon_p']):.3g}",
            }
            for r in rows
        ]
    return out


def tables_darkness(summary: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    """E2: methods x levels (mIoU %), one table per model, plus the noise ablation."""
    out = {}
    for model in sorted({r["model"] for r in summary}):
        sub = [r for r in summary if r["model"] == model and is_true(r["noise"])]
        levels = [lv for lv in DARKNESS_LEVEL_NAMES if any(r["level"] == lv for r in sub)]
        rows = []
        for method in sorted({r["method"] for r in sub}, key=_order):
            row: dict[str, Any] = {"Method": method}
            for lv in levels:
                m = [r for r in sub if r["method"] == method and r["level"] == lv]
                row[lv] = pct(m[0]["miou"]) if m else "-"
            rows.append(row)
        if rows:
            out[model] = rows
        abl = [r for r in summary if r["model"] == model and not is_true(r["noise"])]
        if abl:
            rows = []
            for r in sorted(abl, key=lambda r: _order(r["method"])):
                with_noise = [
                    s for s in sub if s["method"] == r["method"] and s["level"] == r["level"]
                ]
                rows.append(
                    {
                        "Method": r["method"],
                        "Level": r["level"],
                        "mIoU with noise (%)": pct(with_noise[0]["miou"]) if with_noise else "-",
                        "mIoU brightness only (%)": pct(r["miou"]),
                    }
                )
            out[f"{model}_noise_ablation"] = rows
    return out


def table_sweep(exp_dir: Path, summary: list[dict[str, str]]) -> list[dict[str, Any]]:
    """E3: the chosen parameters of each method and their mIoU on the tuning split."""
    path = exp_dir / "best_params.json"
    if not path.is_file():
        return []
    best = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for method, params in sorted(best["params"].items(), key=lambda kv: _order(kv[0])):
        match = [r for r in summary if r["method"] == method and json.loads(r["params"]) == params]
        rows.append(
            {
                "Method": method,
                "Chosen parameters": params_text(json.dumps(params)) or "-",
                "mIoU on tuning split (%)": pct(match[0]["miou"]) if match else "(derived)",
            }
        )
    base = [r for r in summary if r["method"] == "none"]
    if base:
        rows.insert(
            0,
            {
                "Method": "none",
                "Chosen parameters": "-",
                "mIoU on tuning split (%)": pct(base[0]["miou"]),
            },
        )
    return rows


def table_speed(exp_dir: Path) -> list[dict[str, Any]]:
    path = exp_dir / "speed.csv"
    if not path.is_file():
        return []
    return [
        {
            "Kind": r["kind"],
            "Name": r["name"],
            "Device": r["device"],
            "Image size": r["image_size"],
            "Images": r["n_images"],
            "Median ms": f"{num(r['median_ms']):.2f}",
            "90th percentile ms": f"{num(r['p90_ms']):.2f}",
        }
        for r in read_csv(path)
    ]


def table_classwise(exp_dir: Path) -> list[dict[str, Any]]:
    path = exp_dir / "class_ranking.csv"
    if not path.is_file():
        return []
    return [
        {
            "Class": r["class"],
            "Mean change in IoU (points)": signed(r["mean_delta"]),
            "Comparisons": r["n"],
        }
        for r in read_csv(path)
    ]


def table_selector(summary: list[dict[str, str]]) -> list[dict[str, Any]]:
    return [
        {
            "Strategy": r["strategy"],
            "mIoU (%)": pct(r["miou"]),
            "95% CI": ci(r["miou_ci_low"], r["miou_ci_high"]),
            "Change vs none (points)": signed(r.get("diff_vs_none")),
            "95% CI of change": ci(r.get("diff_ci_low"), r.get("diff_ci_high")),
            "Methods chosen": ", ".join(f"{k}: {v}" for k, v in json.loads(r["choices"]).items()),
        }
        for r in summary
    ]


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def _copy_figures(src_dir: Path, out_dir: Path, exp: str) -> list[str]:
    names = []
    for folder, prefix in ((src_dir / "figures", ""), (src_dir / "samples", "sample__")):
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.p*")):
            if f.suffix.lower() not in (".png", ".pdf"):
                continue
            target = out_dir / "figures" / f"{exp.split('_')[0]}__{prefix}{f.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            if f.suffix.lower() == ".png":
                names.append(target.name)
    return names


def make_report_assets(
    cfg: dict[str, Any] | None = None, update_readme: bool = True, readme: Path | None = None
) -> Path:
    """Build results/report_assets/ from whatever results exist. Returns that folder."""
    cfg = cfg or load_config()
    results_root = resolve_path(cfg["paths"]["results_root"])
    out_dir = results_root / "report_assets"
    if out_dir.exists():
        shutil.rmtree(out_dir)  # rebuilt from scratch every time, so nothing stale survives
    out_dir.mkdir(parents=True)

    sections = [
        "# Results\n",
        "Generated by `python -m lowlight.cli report-assets` from the files in `results/`. "
        "Do not edit by hand.\n",
    ]
    status_rows = []
    for exp, title in EXPERIMENTS:
        exp_dir = results_root / exp
        exp_cfg = load_config(find_config(exp), {"paths": cfg["paths"]})
        has_results = any(
            (exp_dir / f).is_file() for f in ("summary.csv", "speed.csv", "delta_iou.csv")
        )
        if not has_results:
            status_rows.append({"Experiment": title, "Status": "not yet run"})
            sections.append(f"## {title}\n\nnot yet run\n")
            continue
        meta_path = exp_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        status_rows.append(
            {"Experiment": title, "Status": f"done ({meta.get('end', 'date unknown')})"}
        )
        try:
            analyse(exp_cfg)
        except Exception as e:  # a chart problem must not stop the tables
            logger.warning("Charts for %s failed: %s", exp, e)
        summary = read_csv(exp_dir / "summary.csv") if (exp_dir / "summary.csv").is_file() else []
        info = meta.get("dataset", {})
        lines = [f"## {title}\n"]
        if info:
            lines.append(
                f"Data: {info.get('name')}/{info.get('split')}, {info.get('n_images')} images. "
                f"Device: {meta.get('device')}. "
                f"Inference short side: {meta.get('inference_short_side')}. "
                f"Code version: {str(meta.get('git_commit', 'unknown'))[:12]}.\n"
            )
        tables: dict[str, list[dict[str, Any]]] = {}
        if exp == "e3_param_sweep":
            tables["e3_best_params"] = table_sweep(exp_dir, summary)
        elif exp in ("e1_real_night", "e7_cross_dataset"):
            tables.update({f"{exp.split('_')[0]}_{k}": v for k, v in tables_real(summary).items()})
        elif exp == "e2_controlled_darkness":
            tables.update({f"e2_{k}": v for k, v in tables_darkness(summary).items()})
        elif exp == "e4_classwise":
            tables["e4_class_ranking"] = table_classwise(exp_dir)
        elif exp == "e5_speed":
            tables["e5_speed"] = table_speed(exp_dir)
        elif exp == "e6_selector":
            tables["e6_selector"] = table_selector(summary)
        for name, rows in tables.items():
            if rows:
                lines.append(f"**{name}**\n\n" + save_table(out_dir, name, rows))
        figs = _copy_figures(exp_dir, out_dir, exp)
        if figs:
            lines.append(
                "Figures: "
                + ", ".join(f"`figures/{f}`" for f in figs[:12])
                + ("" if len(figs) <= 12 else f" and {len(figs) - 12} more")
                + "\n"
            )
        sections.append("\n".join(lines))

    status = markdown_table(status_rows)
    save_table(out_dir, "status", status_rows)
    text = sections[0] + sections[1] + "\n" + status + "\n" + "\n".join(sections[2:])
    (out_dir / "RESULTS.md").write_text(text, encoding="utf-8")
    if update_readme:
        update_readme_results(readme or REPO_ROOT / "README.md", status, out_dir)
    return out_dir


def update_readme_results(readme: Path, status_md: str, out_dir: Path) -> bool:
    """Replace the text between the RESULTS markers in README.md (the README results section is
    generated from results files, never typed by hand: PID Section 15)."""
    if not readme.is_file():
        return False
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    body = [
        "",
        "_This section is generated by `python -m lowlight.cli report-assets`._",
        "",
        status_md,
    ]
    for name in ("e1_segformer_b0", "e2_segformer_b0", "e6_selector", "e5_speed"):
        md = out_dir / "tables" / f"{name}.md"
        if md.is_file():
            body += [f"**{name}**", "", md.read_text(encoding="utf-8")]
    body.append("All tables and figures: `results/report_assets/` (see `RESULTS.md` there).")
    readme.write_text(
        head + README_START + "\n".join(body) + "\n" + README_END + tail, encoding="utf-8"
    )
    return True
