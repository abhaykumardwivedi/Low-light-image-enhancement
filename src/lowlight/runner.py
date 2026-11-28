"""Generic, resumable experiment runner (PID Section 9.7).

An experiment YAML lists models, darkness levels and enhancement methods. The runner turns that
into a list of CONDITIONS (one model + one level + one method with its parameters), evaluates each
condition on every image, and saves the results.

Saving works in two layers:
1. Per condition (written as soon as that condition finishes):
   - `cm/<condition>.npz`: the per-image confusion matrices (so any metric can be recomputed later)
   - `conditions/<condition>.csv`: one row per image
   - `conditions/<condition>.json`: the dataset-level summary. Written LAST, so it also works as a
     "done" marker. If the run stops halfway (e.g. Colab disconnects), the next run skips every
     condition whose .json exists and continues with the rest. This is what "resumable" means.
2. Per experiment (rebuilt at the end of every run from all finished conditions):
   - `per_image.csv`, `summary.csv` (with 95% bootstrap CIs vs `none`), `per_class.csv`, `meta.json`
   - `samples/*.png`: comparison grids for a few fixed images

Experiment types (the `type:` key): `conditions` (E1, E2, E3, E7), `speed` (E5), `classwise` (E4,
analysis only) and `selector` (E6, in selector.py).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import itertools
import json
import logging
import platform
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lowlight.config import REPO_ROOT, resolve_path
from lowlight.datasets import (
    SegDataset,
    build_dataset,
    read_image,
    read_label,
    write_image,
    write_label,
)
from lowlight.evaluate import evaluate
from lowlight.labels import CLASSES
from lowlight.metrics import metrics_from_cm
from lowlight.stats import bootstrap_ci, compare_to_baseline

logger = logging.getLogger(__name__)

SegmenterFactory = Callable[[str], Any]

# Which `enhance_defaults` groups hold the parameters of each method.
METHOD_PARAM_GROUPS: dict[str, tuple[str, ...]] = {
    "none": (),
    "he": (),
    "gamma": ("gamma",),
    "clahe": ("clahe",),
    "gamma_clahe": ("gamma", "clahe"),
    "adaptive_gamma": ("adaptive_gamma",),
    "adaptive_gamma_clahe": ("adaptive_gamma", "clahe"),
    "agcwd": ("agcwd",),
}

COND_FIELDS = ["condition", "model", "level", "noise", "method", "params"]

# Short parameter names used in condition names (the full names are kept in the `params` column).
PARAM_SHORT = {
    "gamma": "g",
    "clip_limit": "clip",
    "tile_grid": "tile",
    "target_mean": "target",
    "min_gamma": "gmin",
    "max_gamma": "gmax",
    "alpha": "a",
}


# --------------------------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    """Short, stable text for a parameter value: 0.5 -> '0.5', 8 -> '8', 8.0 -> '8'."""
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


@dataclass(frozen=True)
class Condition:
    """One thing to evaluate: a model, a darkness level (or real images), a method and params."""

    model: str
    method: str
    params: tuple[tuple[str, Any], ...] = ()
    level: str | None = None  # None = real images, no darkening
    noise: bool = True
    limit: int | None = None  # use only this many images (e.g. B2 on a 100-image subset)

    @property
    def params_dict(self) -> dict[str, Any]:
        return dict(self.params)

    @property
    def level_name(self) -> str:
        name = self.level or "real"
        return name if self.noise else f"{name}-nonoise"

    @property
    def key(self) -> str:
        """Short, file-safe unique name, e.g. 'segformer_b0__L3__gamma_clahe__clip2_g0.5_tile8'.

        Parameter names are abbreviated (PARAM_SHORT) and a long parameter part is cut and given
        a short checksum, because Windows refuses file paths longer than 260 characters.
        """
        p = "_".join(f"{PARAM_SHORT.get(k, k)}{_fmt(v)}" for k, v in self.params) or "default"
        if len(p) > 32:
            p = p[:23] + "~" + hashlib.sha1(p.encode()).hexdigest()[:8]
        return f"{self.model}__{self.level_name}__{self.method}__{p}"

    def row(self) -> dict[str, Any]:
        """The columns that identify this condition in every CSV."""
        return {
            "condition": self.key,
            "model": self.model,
            "level": self.level or "real",
            "noise": self.noise,
            "method": self.method,
            "params": json.dumps(self.params_dict, sort_keys=True),
        }


def make_condition(
    model: str,
    method: str,
    params: dict[str, Any],
    level: str | None = None,
    noise: bool = True,
    limit: int | None = None,
) -> Condition:
    """Build a Condition with its params sorted by name (so equal settings get equal keys)."""
    return Condition(model, method, tuple(sorted(params.items())), level, noise, limit)


def default_params(cfg: dict[str, Any], method: str) -> dict[str, Any]:
    """Default parameters of a method from `enhance_defaults` in the config."""
    params: dict[str, Any] = {}
    for group in METHOD_PARAM_GROUPS.get(method, ()):
        params.update(cfg.get("enhance_defaults", {}).get(group, {}))
    return params


def load_best_params(cfg: dict[str, Any], exp_name: str | None) -> dict[str, Any] | None:
    """Read `results/<exp_name>/best_params.json` (written by E3), or None if it does not exist."""
    if not exp_name:
        return None
    path = resolve_path(cfg["paths"]["results_root"]) / exp_name / "best_params.json"
    if not path.is_file():
        logger.warning("%s not found: using default parameters", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_params(
    cfg: dict[str, Any], method: str, best: dict[str, Any] | None
) -> tuple[dict[str, Any], str]:
    """Parameters for a method: the tuned ones from E3 if available, else the defaults.

    Returns (params, source) where source is "tuned" or "default" (saved in meta.json).
    """
    if best and method in best.get("params", {}):
        return dict(best["params"][method]), "tuned"
    return default_params(cfg, method), "default"


def _model_specs(cfg: dict[str, Any]) -> list[tuple[str, int | None]]:
    """`models:` entries are names or {name, limit}; return (name, limit) pairs."""
    specs = []
    for m in cfg.get("models", ["segformer_b0"]):
        if isinstance(m, dict):
            specs.append((m["name"], m.get("limit")))
        else:
            specs.append((str(m), None))
    return specs


def _entries(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Condition entries: `conditions:` as written, plus one entry per name in `methods:`."""
    entries = [{"method": m} for m in cfg.get("methods", [])]
    entries += list(cfg.get("conditions", []))
    return entries


def expand_entry(
    entry: dict[str, Any],
    cfg: dict[str, Any],
    best: dict[str, Any] | None,
    finished: list[dict[str, Any]] | None = None,
) -> list[tuple[str, dict[str, Any], str]]:
    """Turn one entry into a list of (method, params, params_source).

    Entry forms:
        {method: gamma}                                    -> tuned or default params
        {method: gamma, params: {gamma: 0.4}}              -> fixed params
        {method: clahe, grid: {clip_limit: [1, 2], tile_grid: [4, 8]}}   -> every combination
        {method: gamma_clahe, from_best: {gamma: 3, clahe: 3}}
            -> every combination of the top-3 gamma settings and the top-3 clahe settings among
               the conditions already `finished` (same model and level). Used by E3.
    """
    method = entry["method"]
    if "grid" in entry:
        keys = sorted(entry["grid"])
        out = []
        for values in itertools.product(*(entry["grid"][k] for k in keys)):
            params = {**default_params(cfg, method), **dict(zip(keys, values, strict=True))}
            out.append((method, params, "grid"))
        return out
    if "params" in entry:
        return [(method, {**default_params(cfg, method), **entry["params"]}, "fixed")]
    if "from_best" in entry:
        lists = []
        for source, k in entry["from_best"].items():
            ranked = top_params(finished or [], source, int(k))
            if not ranked:
                raise ValueError(f"from_best needs finished '{source}' conditions first")
            lists.append(ranked)
        out = []
        for combo in itertools.product(*lists):
            params: dict[str, Any] = {}
            for p in combo:
                params.update(p)
            out.append((method, params, "from_best"))
        return out
    params, source = resolve_params(cfg, method, best)
    return [(method, params, source)]


def top_params(records: list[dict[str, Any]], method: str, k: int) -> list[dict[str, Any]]:
    """Params of the k best finished conditions of `method` (highest dataset mIoU first)."""
    rows = [r for r in records if r["method"] == method and not _isnan(r["miou"])]
    rows.sort(key=lambda r: -r["miou"])
    return [json.loads(r["params"]) for r in rows[:k]]


def _isnan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))


# --------------------------------------------------------------------------------------------
# Saving and loading one condition
# --------------------------------------------------------------------------------------------


def experiment_dir(cfg: dict[str, Any], name: str | None = None) -> Path:
    """results/<experiment name> (results_root comes from the config)."""
    return resolve_path(cfg["paths"]["results_root"]) / (name or cfg["experiment"])


def is_done(exp_dir: Path, cond: Condition) -> bool:
    return (exp_dir / "conditions" / f"{cond.key}.json").is_file()


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    """Write rows (dicts) to a CSV file with a header line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV written by write_csv (values come back as text)."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_condition(exp_dir: Path, cond: Condition, ids: list[str], cms: np.ndarray, rows, summary):
    """Save one finished condition (the .json is written last: it is the 'done' marker)."""
    cm_path = exp_dir / "cm" / f"{cond.key}.npz"
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cm_path, ids=np.array(ids), cms=cms.astype(np.int64))
    write_csv(exp_dir / "conditions" / f"{cond.key}.csv", rows)
    record = {**cond.row(), **summary}
    (exp_dir / "conditions" / f"{cond.key}.json").write_text(
        json.dumps(record, indent=1), encoding="utf-8"
    )


def load_records(exp_dir: Path) -> list[dict[str, Any]]:
    """All finished condition summaries of an experiment, in a stable order."""
    folder = exp_dir / "conditions"
    if not folder.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def load_cms(exp_dir: Path, key: str) -> tuple[list[str], np.ndarray] | None:
    """(image ids, per-image confusion matrices) of a condition, or None if not saved."""
    path = exp_dir / "cm" / f"{key}.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        return [str(i) for i in data["ids"]], data["cms"]


# --------------------------------------------------------------------------------------------
# Sample pictures
# --------------------------------------------------------------------------------------------

SAMPLE_WIDTH = 480  # sample pictures are shrunk to this width to keep them small


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _shrink(img: np.ndarray, nearest: bool) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= SAMPLE_WIDTH:
        return img
    size = (SAMPLE_WIDTH, max(1, round(h * SAMPLE_WIDTH / w)))
    return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def part_dir(condition_key: str) -> str:
    """Short folder name for a condition's sample pictures (keeps Windows paths short)."""
    return hashlib.sha1(condition_key.encode()).hexdigest()[:12]


def _sample_saver(exp_dir: Path, cond: Condition, sample_ids: set[str]):
    """Callback for evaluate(): keeps the enhanced image, prediction and label of sample images."""

    def save(image_id: str, enhanced: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> None:
        if image_id not in sample_ids:
            return
        base = exp_dir / "samples" / "parts" / part_dir(cond.key) / _safe(image_id)
        write_image(f"{base}_enh.png", _shrink(enhanced, nearest=False))
        write_label(f"{base}_pred.png", _shrink(pred, nearest=True))
        write_label(f"{base}_gt.png", _shrink(gt, nearest=True))

    return save


def build_sample_grids(exp_dir: Path, records: list[dict[str, Any]]) -> list[Path]:
    """One comparison grid per (model, level, sample image): rows = methods (PID 9.9)."""
    from lowlight.metrics import image_scores
    from lowlight.viz import comparison_grid

    parts = exp_dir / "samples" / "parts"
    if not parts.is_dir():
        return []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["model"], _level_name(r)), []).append(r)
    written = []
    for (model, level), recs in groups.items():
        image_names = sorted(
            {
                p.name[: -len("_enh.png")]
                for r in recs
                for p in (parts / part_dir(r["condition"])).glob("*_enh.png")
            }
        )
        for name in image_names:
            rows = []
            for r in sorted(recs, key=_method_order):
                base = parts / part_dir(r["condition"]) / name
                if not Path(f"{base}_enh.png").is_file():
                    continue
                pred = read_label(f"{base}_pred.png")
                gt = read_label(f"{base}_gt.png")
                miou = image_scores(pred, gt)[1]["miou"]
                rows.append((_label(r), read_image(f"{base}_enh.png"), pred, gt, miou))
            if rows:
                out = exp_dir / "samples" / f"{model}__{level}__{name}.png"
                write_image(out, comparison_grid(rows))
                written.append(out)
    return written


def _level_name(r: dict[str, Any]) -> str:
    noise = r["noise"] if isinstance(r["noise"], bool) else str(r["noise"]) == "True"
    return r["level"] if noise else f"{r['level']}-nonoise"


METHOD_ORDER = [
    "none",
    "gamma",
    "he",
    "clahe",
    "gamma_clahe",
    "adaptive_gamma",
    "adaptive_gamma_clahe",
    "agcwd",
]


def _method_order(r: dict[str, Any]) -> tuple[int, str]:
    m = r["method"]
    return (METHOD_ORDER.index(m) if m in METHOD_ORDER else 99, r["params"])


def _label(r: dict[str, Any]) -> str:
    params = json.loads(r["params"]) if isinstance(r["params"], str) else r["params"]
    if not params:
        return r["method"]
    return r["method"] + " (" + ", ".join(f"{k}={_fmt(v)}" for k, v in params.items()) + ")"


# --------------------------------------------------------------------------------------------
# Aggregation: experiment-level CSV files
# --------------------------------------------------------------------------------------------

SUMMARY_FIELDS = COND_FIELDS + [
    "n_images",
    "miou",
    "miou_ci_low",
    "miou_ci_high",
    "mean_dice",
    "pixel_acc",
    "mean_class_acc",
    "median_enhance_ms",
    "median_infer_ms",
    "diff_vs_none",
    "diff_ci_low",
    "diff_ci_high",
    "mean_image_diff",
    "wilcoxon_p",
    "significant",
]


def _per_image_miou(cms: np.ndarray) -> np.ndarray:
    return np.array([metrics_from_cm(cm)["miou"] for cm in cms], dtype=float)


def aggregate(exp_dir: Path, n_boot: int = 1000, seed: int = 42) -> list[dict[str, Any]]:
    """Rebuild per_image.csv, summary.csv and per_class.csv from every finished condition.

    Each method is compared with `none` for the SAME model, level and noise setting, on the same
    images (paired), with a 95% bootstrap CI (PID 9.6).
    """
    records = load_records(exp_dir)
    if not records:
        return []

    per_image = []
    for r in records:
        cond = {k: r[k] for k in COND_FIELDS}
        part = exp_dir / "conditions" / f"{r['condition']}.csv"
        if part.is_file():
            per_image += [{**cond, **row} for row in read_csv(part)]
    if per_image:
        write_csv(exp_dir / "per_image.csv", per_image)

    baselines = {(r["model"], r["level"], r["noise"]): r for r in records if r["method"] == "none"}
    summary = []
    for r in records:
        row = {k: r.get(k) for k in SUMMARY_FIELDS if k in r}
        loaded = load_cms(exp_dir, r["condition"])
        if loaded is not None:
            row["miou_ci_low"], row["miou_ci_high"] = bootstrap_ci(loaded[1], n_boot, seed)
        base = baselines.get((r["model"], r["level"], r["noise"]))
        if base is not None and r["method"] != "none":
            row["diff_vs_none"] = r["miou"] - base["miou"]
            base_loaded = load_cms(exp_dir, base["condition"])
            if loaded is not None and base_loaded is not None:
                ids, cms = loaded
                bids, bcms = base_loaded
                common = [i for i in ids if i in set(bids)]
                if common:
                    ia = [ids.index(i) for i in common]
                    ib = [bids.index(i) for i in common]
                    comp = compare_to_baseline(
                        cms[ia],
                        bcms[ib],
                        _per_image_miou(cms[ia]),
                        _per_image_miou(bcms[ib]),
                        n_boot,
                        seed,
                    )
                    row.update(
                        diff_vs_none=comp.dataset_diff,
                        diff_ci_low=comp.ci_low,
                        diff_ci_high=comp.ci_high,
                        mean_image_diff=comp.mean_image_diff,
                        wilcoxon_p=comp.wilcoxon_p,
                        significant=comp.significant,
                    )
        summary.append(row)
    summary.sort(key=lambda s: (s["model"], s["level"], str(s["noise"]), *_method_order(s)))
    write_csv(exp_dir / "summary.csv", summary, SUMMARY_FIELDS)

    per_class = []
    for r in records:
        ious = r.get("per_class_iou") or [float("nan")] * len(CLASSES)
        per_class.append(
            {**{k: r[k] for k in COND_FIELDS}, **dict(zip(CLASSES, ious, strict=True))}
        )
    write_csv(exp_dir / "per_class.csv", per_class, COND_FIELDS + list(CLASSES))
    return summary


# --------------------------------------------------------------------------------------------
# Metadata and logging
# --------------------------------------------------------------------------------------------


def git_commit() -> str:
    """Current Git commit id (plus '-dirty' if there are unsaved changes), or 'unknown'."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return (commit + ("-dirty" if dirty else "")) if commit else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def library_versions() -> dict[str, str]:
    """Versions of the main libraries (missing ones are left out)."""
    out = {"python": platform.python_version()}
    for pkg in (
        "numpy",
        "opencv-python-headless",
        "torch",
        "transformers",
        "scipy",
        "scikit-learn",
    ):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def resolved_device(cfg: dict[str, Any]) -> str:
    """The device the models run on ('cuda' or 'cpu')."""
    try:
        from lowlight.models import select_device

        return select_device(cfg.get("device", "auto"))
    except ImportError:  # no torch on this machine
        return "cpu"


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


@contextmanager
def run_log(exp_dir: Path) -> Iterator[None]:
    """Copy every log message of the package into results/<exp>/run.log while the run lasts."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(exp_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    pkg_logger = logging.getLogger("lowlight")
    old_level = pkg_logger.level
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        pkg_logger.removeHandler(handler)
        pkg_logger.setLevel(old_level)
        handler.close()


def write_meta(exp_dir: Path, cfg: dict[str, Any], extra: dict[str, Any]) -> None:
    meta = {
        "experiment": cfg.get("experiment"),
        "git_commit": git_commit(),
        "versions": library_versions(),
        "device": resolved_device(cfg),
        "inference_short_side": cfg.get("inference_short_side"),
        "sliding_window": cfg.get("sliding_window"),
        "seed": cfg.get("seed"),
        "limit": cfg.get("limit"),
        "config": cfg,
        **extra,
    }
    (exp_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def _progress(items: list, desc: str, enabled: bool):
    if not enabled:
        return items
    try:
        from tqdm import tqdm
    except ImportError:
        return items
    return tqdm(items, desc=desc)


# --------------------------------------------------------------------------------------------
# Running a "conditions" experiment
# --------------------------------------------------------------------------------------------


def default_factory(cfg: dict[str, Any]) -> SegmenterFactory:
    from lowlight.models import segmenter_from_config

    return lambda name: segmenter_from_config(cfg, name)


def subset(dataset: SegDataset, limit: int | None, seed: int) -> SegDataset:
    """The same fixed subset rule as the loaders (select_subset), e.g. B2 on 100 images."""
    from lowlight.datasets import select_subset

    if limit is None or limit >= len(dataset):
        return dataset
    return SegDataset(dataset.name, dataset.split, select_subset(dataset.samples, limit, seed))


def check_same_protocol(exp_dir: Path, cfg: dict[str, Any]) -> None:
    """Refuse to resume a folder made with a different inference size, seed or image limit.

    Resuming skips finished conditions by name, so mixing settings in one folder would silently
    compare numbers that were measured differently (PID 9.4: one protocol per comparison).
    """
    meta_path = exp_dir / "meta.json"
    if not meta_path.is_file() or not load_records(exp_dir):
        return
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("inference_short_side", "seed", "limit"):
        if old.get(key) != cfg.get(key):
            raise ValueError(
                f"{exp_dir} was made with {key}={old.get(key)!r}, but this run uses "
                f"{cfg.get(key)!r}. Use another results folder (--experiment <new name>) or "
                f"delete the old one."
            )


def run_conditions(
    cfg: dict[str, Any],
    factory: SegmenterFactory | None = None,
    exp_dir: Path | None = None,
    dataset: SegDataset | None = None,
    progress: bool = True,
) -> Path:
    """Evaluate every condition of the experiment (skipping finished ones) and aggregate.

    Args:
        factory: function model name -> segmenter (tests pass a dummy; default loads real models).
        exp_dir: output folder (default results/<experiment>).
        dataset: dataset to use (default: built from `dataset: {name, split}` in the config).

    Returns:
        The experiment folder.
    """
    exp_dir = exp_dir or experiment_dir(cfg)
    factory = factory or default_factory(cfg)
    seed = cfg["seed"]
    start = now()
    check_same_protocol(exp_dir, cfg)
    with run_log(exp_dir):
        if dataset is None:
            ds = cfg["dataset"]
            dataset = build_dataset(cfg, ds["name"], ds["split"])
        logger.info("Experiment %s: %d images", cfg.get("experiment"), len(dataset))
        best = load_best_params(cfg, cfg.get("params_from"))
        sample_ids = set(cfg.get("viz_sample_ids") or dataset.image_ids[: cfg.get("viz_count", 2)])
        levels = cfg.get("levels") or [None]
        extra = cfg.get("extra", [])
        segmenters: dict[str, Any] = {}
        params_sources: dict[str, str] = {}
        n_run = n_skipped = 0

        plan: list[tuple[str, int | None, str | None, bool, list[dict]]] = []
        for model, limit in _model_specs(cfg):
            for level in levels:
                plan.append((model, limit, level, cfg.get("noise", True), _entries(cfg)))
            for e in extra:
                entries = [{"method": m} for m in e.get("methods", cfg.get("methods", []))]
                plan.append((model, limit, e.get("level"), e.get("noise", True), entries))

        for model, limit, level, noise, entries in plan:
            data = subset(dataset, limit, seed)
            for entry in entries:
                finished = [
                    r
                    for r in load_records(exp_dir)
                    if r["model"] == model and r["level"] == (level or "real")
                ]
                for method, params, source in expand_entry(entry, cfg, best, finished):
                    params_sources[method] = source
                    cond = make_condition(model, method, params, level, noise, limit)
                    if is_done(exp_dir, cond):
                        n_skipped += 1
                        continue
                    if model not in segmenters:
                        logger.info("Loading model %s", model)
                        segmenters[model] = factory(model)
                    logger.info("Running %s on %d images", cond.key, len(data))
                    res = evaluate(
                        segmenters[model],
                        data,
                        method,
                        cond.params_dict,
                        level,
                        noise,
                        seed,
                        on_image=_sample_saver(exp_dir, cond, sample_ids),
                    )
                    save_condition(
                        exp_dir, cond, res.image_ids, res.cms, res.per_image, res.summary
                    )
                    n_run += 1
                    if progress:
                        print(f"  done {cond.key}: mIoU {100 * res.summary['miou']:.2f}%")

        logger.info("Conditions run: %d, skipped (already done): %d", n_run, n_skipped)
        records = load_records(exp_dir)
        aggregate(exp_dir, cfg.get("n_boot", 1000), seed)
        build_sample_grids(exp_dir, records)
        if cfg.get("write_best_params"):
            write_best_params(exp_dir, cfg, records)
        write_meta(
            exp_dir,
            cfg,
            {
                "dataset": {"name": dataset.name, "split": dataset.split, "n_images": len(dataset)},
                "params_source": params_sources,
                "conditions_run": n_run,
                "conditions_skipped": n_skipped,
                "start": start,
                "end": now(),
            },
        )
    return exp_dir


def write_best_params(exp_dir: Path, cfg: dict[str, Any], records: list[dict[str, Any]]) -> dict:
    """Pick the best parameters of every swept method (E3) and save best_params.json.

    "Best" = highest dataset mIoU on the TUNING split (ACDC night train). E1, E2 and E6 read this
    file through `params_from: e3_param_sweep`, so the evaluation split never influences tuning.
    """
    params: dict[str, Any] = {}
    top: dict[str, Any] = {}
    for method in sorted({r["method"] for r in records}):
        ranked = top_params(records, method, 3)
        if ranked and method != "none":
            params[method] = ranked[0]
            top[method] = ranked
    # The selector's combined method uses the tuned adaptive target and the tuned CLAHE.
    if "adaptive_gamma" in params and "adaptive_gamma_clahe" not in params:
        params["adaptive_gamma_clahe"] = {**params["adaptive_gamma"], **params.get("clahe", {})}
    ds = cfg.get("dataset", {})
    out = {
        "params": params,
        "top3": top,
        "tuned_on": f"{ds.get('name')}/{ds.get('split')}",
        "model": sorted({r["model"] for r in records}),
        "written": now(),
    }
    (exp_dir / "best_params.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# --------------------------------------------------------------------------------------------
# Speed experiment (E5)
# --------------------------------------------------------------------------------------------


def run_speed(cfg: dict[str, Any], factory: SegmenterFactory | None = None) -> Path:
    """Median time per image of every method and every model (PID E5).

    Each measurement: `warmup` untimed runs, then `runs` timed runs on the same image; the median
    is taken per image and then the median over images is reported.
    """
    from lowlight.enhance import enhance
    from lowlight.timing import cuda_sync_or_none, time_call

    exp_dir = experiment_dir(cfg)
    factory = factory or default_factory(cfg)
    best = load_best_params(cfg, cfg.get("params_from"))
    warmup, runs = cfg.get("warmup", 5), cfg.get("runs", 20)
    start = now()
    with run_log(exp_dir):
        ds = cfg["dataset"]
        dataset = build_dataset(cfg, ds["name"], ds["split"])
        images = [img for img, _, _ in dataset]
        if not images:
            raise ValueError("The speed experiment needs at least one image")
        rows, per_image = [], []

        for method in cfg.get("methods", METHOD_ORDER[:6]):
            params, _ = resolve_params(cfg, method, best)
            medians = []
            for sample, img in zip(dataset.samples, images, strict=True):
                # Default arguments freeze the current values inside the lambda.
                t = time_call(
                    lambda img=img, m=method, p=params: enhance(img, m, **p), warmup, runs
                )
                medians.append(t.median_ms)
                per_image.append(
                    {
                        "kind": "method",
                        "name": method,
                        "image_id": sample.image_id,
                        "median_ms": t.median_ms,
                    }
                )
            rows.append(_speed_row("method", method, params, medians, images, "cpu"))
            logger.info("%s: median %.2f ms", method, rows[-1]["median_ms"])

        device = resolved_device(cfg)
        n_model = cfg.get("model_images", 10)
        for model in cfg.get("models", []):
            seg = factory(model)
            sync = cuda_sync_or_none() if device == "cuda" else None
            medians = []
            for img in images[:n_model]:
                t = time_call(
                    lambda img=img, seg=seg: seg.predict(img),
                    cfg.get("model_warmup", warmup),
                    cfg.get("model_runs", runs),
                    sync,
                )
                medians.append(t.median_ms)
            rows.append(_speed_row("model", model, {}, medians, images[:n_model], device))
            logger.info("%s: median %.1f ms", model, rows[-1]["median_ms"])

        write_csv(exp_dir / "speed.csv", rows)
        write_csv(exp_dir / "per_image_speed.csv", per_image)
        write_meta(
            exp_dir,
            cfg,
            {
                "dataset": {"name": ds["name"], "split": ds["split"], "n_images": len(images)},
                "warmup": warmup,
                "runs": runs,
                "start": start,
                "end": now(),
            },
        )
    return exp_dir


def _speed_row(kind, name, params, medians, images, device) -> dict[str, Any]:
    arr = np.asarray(medians)
    sizes = [f"{im.shape[1]}x{im.shape[0]}" for im in images]
    return {
        "kind": kind,
        "name": name,
        "params": json.dumps(params, sort_keys=True),
        "device": device,
        "n_images": len(arr),
        "image_size": max(set(sizes), key=sizes.count),  # the most common size
        "median_ms": float(np.median(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "mean_ms": float(arr.mean()),
    }


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


def run_experiment(cfg: dict[str, Any], factory: SegmenterFactory | None = None) -> Path:
    """Run any experiment config, choosing the right routine from its `type:`."""
    kind = cfg.get("type", "conditions")
    if "experiment" not in cfg:
        raise ValueError("The config needs an 'experiment' name (the results folder name)")
    if kind == "conditions":
        return run_conditions(cfg, factory)
    if kind == "speed":
        return run_speed(cfg, factory)
    if kind == "classwise":
        from lowlight.analysis import run_classwise

        return run_classwise(cfg)
    if kind == "selector":
        from lowlight.selector import run_selector_experiment

        return run_selector_experiment(cfg, factory)
    raise ValueError(f"Unknown experiment type {kind!r}")
