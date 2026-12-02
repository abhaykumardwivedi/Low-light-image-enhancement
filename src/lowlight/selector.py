"""Adaptive enhancement selector (PID Section 9.8, experiment E6).

Instead of using ONE enhancement method for every image, the selector looks at cheap statistics of
each input image (features.py) and picks the method that suits that image, including "none" when
enhancement would not help.

Two versions:
- v1, RULE-BASED (no training): bright image -> none; dark and noisy -> adaptive gamma only
  (CLAHE would boost the noise); dark and clean -> adaptive gamma + CLAHE. The two thresholds are
  chosen on the tuning split (ACDC night train) only.
- v2, LEARNED: a small decision tree (and a random forest for comparison) trained to predict each
  training image's best method (its "oracle label") from its features. The segmentation model is
  never trained; only this small classifier is.

Evaluation (E6) on the held-out split compares: none for all images, the best single fixed method
(chosen on train), the rule, the learned selectors, and the oracle (best method per image using
the ground truth; an upper bound that is impossible in practice).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lowlight.config import resolve_path
from lowlight.datasets import SegDataset, build_dataset
from lowlight.features import FEATURE_NAMES, compute_features
from lowlight.metrics import metrics_from_cm
from lowlight.runner import (
    default_params,
    experiment_dir,
    load_best_params,
    load_cms,
    make_condition,
    now,
    read_csv,
    resolve_params,
    run_conditions,
    run_log,
    write_csv,
    write_meta,
)
from lowlight.stats import bootstrap_ci, compare_to_baseline, dataset_miou

logger = logging.getLogger(__name__)

# Decision D5: an image is labelled "none" when its best method beats none by less than
# 0.5 mIoU points (mIoU is stored as a fraction, so 0.5 points = 0.005).
NONE_MARGIN = 0.005

DEFAULT_CANDIDATES = (
    "none",
    "gamma",
    "clahe",
    "gamma_clahe",
    "adaptive_gamma",
    "adaptive_gamma_clahe",
)
RULE_METHODS = ("none", "adaptive_gamma", "adaptive_gamma_clahe")


# --------------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------------


def oracle_labels(miou: np.ndarray, methods: list[str], margin: float = NONE_MARGIN) -> list[str]:
    """Best method per image (rows = images, columns = methods).

    If the best method beats `none` by less than `margin`, the label is `none` (prefer doing
    nothing when the gain is negligible). Images where every score is NaN get `none`.
    """
    n0 = methods.index("none") if "none" in methods else None
    labels = []
    for row in miou:
        if np.all(np.isnan(row)):
            labels.append("none")
            continue
        j = int(np.nanargmax(row))
        if n0 is not None and not np.isnan(row[n0]) and row[j] - row[n0] < margin:
            j = n0
        labels.append(methods[j])
    return labels


# --------------------------------------------------------------------------------------------
# v1: rule-based selector
# --------------------------------------------------------------------------------------------


@dataclass
class RuleSelector:
    """Rule-based selector. Thresholds are on the 0-1 lightness scale and the 0-1 noise scale."""

    bright_threshold: float = 0.40
    noise_threshold: float = 0.03

    def choose(self, feats: dict[str, float]) -> tuple[str, str]:
        """Return (method, plain-English reason)."""
        m, s = feats["mean_l"], feats["noise_sigma"]
        if m >= self.bright_threshold:
            return "none", (
                f"The image is already bright enough (mean lightness {m:.2f} is at least "
                f"{self.bright_threshold:.2f}), so it is left unchanged."
            )
        if s > self.noise_threshold:
            return "adaptive_gamma", (
                f"The image is dark (mean lightness {m:.2f}) and noisy (noise {s:.3f} is above "
                f"{self.noise_threshold:.3f}), so it is only brightened: CLAHE would make the "
                f"noise stronger."
            )
        return "adaptive_gamma_clahe", (
            f"The image is dark (mean lightness {m:.2f}) with little noise (noise {s:.3f}), so it "
            f"is brightened and its local contrast is boosted."
        )


def _selection_miou(choices: list[str], cms_by_method: dict[str, np.ndarray]) -> float:
    """Dataset mIoU when image i uses method choices[i]."""
    stacked = np.stack([cms_by_method[m][i] for i, m in enumerate(choices)])
    return dataset_miou(stacked)


def tune_rule(
    feats: list[dict[str, float]],
    cms_by_method: dict[str, np.ndarray],
    bright_grid: list[float] | None = None,
    noise_quantiles: list[float] | None = None,
) -> tuple[RuleSelector, list[dict[str, Any]]]:
    """Try every threshold pair on the TUNING split; keep the pair with the best dataset mIoU.

    Noise thresholds are taken from the training images' own noise values (their 50th, 75th and
    90th percentiles), plus infinity (= never treat an image as noisy).
    """
    bright_grid = bright_grid or [0.30, 0.35, 0.40, 0.45, 0.50]
    noise = np.array([f["noise_sigma"] for f in feats])
    qs = noise_quantiles or [50, 75, 90]
    noise_grid = sorted({float(np.percentile(noise, q)) for q in qs}) + [math.inf]
    trials, best, best_score = [], None, -math.inf
    for b in bright_grid:
        for n in noise_grid:
            rule = RuleSelector(b, n)
            score = _selection_miou([rule.choose(f)[0] for f in feats], cms_by_method)
            trials.append({"bright_threshold": b, "noise_threshold": n, "train_miou": score})
            if score > best_score + 1e-12:
                best, best_score = rule, score
    return best, trials


# --------------------------------------------------------------------------------------------
# v2: learned selector
# --------------------------------------------------------------------------------------------


def feature_matrix(feats: list[dict[str, float]]) -> np.ndarray:
    return np.array([[f[k] for k in FEATURE_NAMES] for f in feats], dtype=np.float64)


def train_classifiers(
    X: np.ndarray, y: list[str], seed: int = 42, max_depth: int = 3, n_folds: int = 5
) -> dict[str, Any]:
    """Fit a decision tree and a random forest; 5-fold cross-validated accuracy on train.

    Stratified folds keep the share of each label the same in every fold; if a label has fewer
    images than folds, plain folds are used instead.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    models = {
        "tree": DecisionTreeClassifier(max_depth=max_depth, random_state=seed),
        "forest": RandomForestClassifier(
            n_estimators=200, max_depth=max_depth + 2, random_state=seed
        ),
    }
    y_arr = np.asarray(y)
    counts = np.unique(y_arr, return_counts=True)[1]
    folds = min(n_folds, len(y_arr))
    cv_scores: dict[str, float] = {}
    for name, model in models.items():
        if folds >= 2 and len(counts) >= 2:
            if counts.min() >= folds:
                splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
            else:
                splitter = KFold(folds, shuffle=True, random_state=seed)
            cv_scores[name] = float(cross_val_score(model, X, y_arr, cv=splitter).mean())
        else:
            cv_scores[name] = math.nan  # one label only: nothing to cross-validate
        model.fit(X, y_arr)
    return {"models": models, "cv_accuracy": cv_scores}


def explain_tree_path(tree, x: np.ndarray) -> str:
    """The tree's questions for one image, e.g. 'mean_l <= 0.21 and noise_sigma > 0.030'."""
    t = tree.tree_
    node, steps = 0, []
    while t.children_left[node] != t.children_right[node]:  # until a leaf
        f, thr = t.feature[node], t.threshold[node]
        name = FEATURE_NAMES[f]
        if x[f] <= thr:
            steps.append(f"{name} = {x[f]:.3f} <= {thr:.3f}")
            node = t.children_left[node]
        else:
            steps.append(f"{name} = {x[f]:.3f} > {thr:.3f}")
            node = t.children_right[node]
    return " and ".join(steps) if steps else "the tree has a single leaf"


@dataclass
class Selector:
    """What the demo uses: the saved learned selector, or the rule as a fallback."""

    rule: RuleSelector = field(default_factory=RuleSelector)
    candidates: dict[str, dict[str, Any]] = field(default_factory=dict)
    model: Any = None  # trained sklearn classifier, or None
    kind: str = "rule"  # "rule", "tree" or "forest"

    def choose(self, img: np.ndarray) -> tuple[str, dict[str, Any], str, dict[str, float]]:
        """Return (method, params, reason in plain words, features) for one RGB image."""
        feats = compute_features(img)
        if self.model is None:
            method, reason = self.rule.choose(feats)
        else:
            x = feature_matrix([feats])
            method = str(self.model.predict(x)[0])
            if self.kind == "tree":
                reason = f"The decision tree chose {method} because " + explain_tree_path(
                    self.model, x[0]
                )
            else:
                prob = float(self.model.predict_proba(x).max())
                reason = f"The random forest voted for {method} ({100 * prob:.0f}% of the trees)."
        return method, dict(self.candidates.get(method, {})), reason, feats

    @classmethod
    def load(cls, path: str | Path | None) -> Selector:
        """Load weights/selector.joblib; fall back to the rule with default settings."""
        if path is not None and Path(path).is_file():
            import joblib

            bundle = joblib.load(path)
            return cls(
                RuleSelector(**bundle["rule"]),
                bundle["candidates"],
                bundle["model"],
                bundle["kind"],
            )
        return cls()


def default_selector_path(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg["paths"]["weights_root"]) / "selector.joblib"


# --------------------------------------------------------------------------------------------
# E6 experiment
# --------------------------------------------------------------------------------------------


def _features_for(dataset: SegDataset, path: Path) -> list[dict[str, float]]:
    """Features of every input image (cached in features.csv, so re-runs are quick)."""
    if path.is_file():
        rows = read_csv(path)
        if [r["image_id"] for r in rows] == dataset.image_ids:
            return [{k: float(r[k]) for k in FEATURE_NAMES} for r in rows]
    feats, rows = [], []
    for img, _, sample in dataset:
        f = compute_features(img)
        feats.append(f)
        rows.append({"image_id": sample.image_id, **f})
    write_csv(path, rows, ["image_id", *FEATURE_NAMES])
    return feats


def _cms_by_method(folder: Path, model: str, cands: dict[str, dict], ids: list[str]):
    out = {}
    for method, params in cands.items():
        loaded = load_cms(folder, make_condition(model, method, params).key)
        if loaded is None:
            raise FileNotFoundError(f"Missing results for {method} in {folder}")
        got_ids, cms = loaded
        order = [got_ids.index(i) for i in ids]
        out[method] = cms[order]
    return out


def _per_image_miou(cms: np.ndarray) -> np.ndarray:
    return np.array([metrics_from_cm(cm)["miou"] for cm in cms], dtype=float)


def run_selector_experiment(cfg: dict[str, Any], factory=None) -> Path:
    """E6: run every candidate on train and val, train the selectors on train, compare on val."""
    exp_dir = experiment_dir(cfg)
    seed = cfg["seed"]
    model = cfg.get("model", "segformer_b0")
    best = load_best_params(cfg, cfg.get("params_from"))
    names = list(cfg.get("candidates", DEFAULT_CANDIDATES))
    for m in RULE_METHODS:
        if m not in names:
            raise ValueError(f"The candidates must include {m} (used by the rule-based selector)")
    # Defaults first, then tuned values: the same merge the runner does, so file names match.
    cands = {m: {**default_params(cfg, m), **resolve_params(cfg, m, best)[0]} for m in names}
    ds_name = cfg["dataset"]["name"]
    splits = {"train": cfg.get("train_split", "train"), "eval": cfg.get("eval_split", "val")}

    sub_cfg = {
        **cfg,
        "type": "conditions",
        "models": [model],
        "levels": [None],
        "methods": [],
        "conditions": [{"method": m, "params": p} for m, p in cands.items()],
        "extra": [],
        "write_best_params": False,
    }
    data, feats, cms = {}, {}, {}
    for role, split in splits.items():
        folder = exp_dir / role
        data[role] = build_dataset(cfg, ds_name, split)
        run_conditions(
            {**sub_cfg, "experiment": f"{cfg['experiment']}/{role}"},
            factory,
            folder,
            data[role],
            progress=False,
        )
        feats[role] = _features_for(data[role], folder / "features.csv")
        cms[role] = _cms_by_method(folder, model, cands, data[role].image_ids)

    with run_log(exp_dir):
        methods = list(cands)
        # ---- training (tuning split only) ----
        train_miou = np.stack([_per_image_miou(cms["train"][m]) for m in methods], axis=1)
        y = oracle_labels(train_miou, methods)
        X_train = feature_matrix(feats["train"])
        rule, trials = tune_rule(
            feats["train"], cms["train"], cfg.get("bright_grid"), cfg.get("noise_quantiles")
        )
        trained = train_classifiers(X_train, y, seed, cfg.get("max_depth", 3))
        fixed_scores = {m: dataset_miou(cms["train"][m]) for m in methods}
        best_fixed = max(fixed_scores, key=fixed_scores.get)
        logger.info("Rule thresholds: %s; best fixed method on train: %s", asdict(rule), best_fixed)

        # ---- evaluation (held-out split) ----
        X_eval = feature_matrix(feats["eval"])
        n_eval = len(data["eval"])
        eval_miou = np.stack([_per_image_miou(cms["eval"][m]) for m in methods], axis=1)
        strategies = {
            "none (no enhancement)": ["none"] * n_eval,
            f"best fixed ({best_fixed})": [best_fixed] * n_eval,
            "rule-based selector": [rule.choose(f)[0] for f in feats["eval"]],
            "learned: decision tree": [str(v) for v in trained["models"]["tree"].predict(X_eval)],
            "learned: random forest": [str(v) for v in trained["models"]["forest"].predict(X_eval)],
            "oracle (upper bound)": oracle_labels(eval_miou, methods, margin=0.0),
        }
        base = cms["eval"]["none"]
        n_boot = cfg.get("n_boot", 1000)
        summary = []
        for name, choices in strategies.items():
            chosen = np.stack([cms["eval"][m][i] for i, m in enumerate(choices)])
            lo, hi = bootstrap_ci(chosen, n_boot, seed)
            row = {
                "strategy": name,
                "miou": dataset_miou(chosen),
                "miou_ci_low": lo,
                "miou_ci_high": hi,
                "choices": json.dumps({m: choices.count(m) for m in methods if m in choices}),
            }
            if name != "none (no enhancement)":
                comp = compare_to_baseline(
                    chosen, base, _per_image_miou(chosen), _per_image_miou(base), n_boot, seed
                )
                row.update(
                    diff_vs_none=comp.dataset_diff,
                    diff_ci_low=comp.ci_low,
                    diff_ci_high=comp.ci_high,
                    wilcoxon_p=comp.wilcoxon_p,
                    significant=comp.significant,
                )
            summary.append(row)
        fields = [
            "strategy",
            "miou",
            "miou_ci_low",
            "miou_ci_high",
            "diff_vs_none",
            "diff_ci_low",
            "diff_ci_high",
            "wilcoxon_p",
            "significant",
            "choices",
        ]
        write_csv(exp_dir / "summary.csv", summary, fields)
        write_csv(
            exp_dir / "choices_eval.csv",
            [
                {"image_id": i, **{k: v[j] for k, v in strategies.items()}}
                for j, i in enumerate(data["eval"].image_ids)
            ],
        )
        write_csv(
            exp_dir / "train_labels.csv",
            [{"image_id": i, "oracle_label": y[j]} for j, i in enumerate(data["train"].image_ids)],
        )
        write_csv(exp_dir / "rule_search.csv", trials)
        write_csv(
            exp_dir / "cv_accuracy.csv",
            [{"model": k, "cv_accuracy": v} for k, v in trained["cv_accuracy"].items()],
        )
        (exp_dir / "rule.json").write_text(json.dumps(asdict(rule), indent=2), encoding="utf-8")

        # Save the learned selector the demo will use: the tree unless the forest is clearly
        # better in cross-validation (the tree can be drawn and explained in the viva).
        cv = trained["cv_accuracy"]
        kind = "forest" if (cv["forest"] or 0) > (cv["tree"] or 0) + 0.05 else "tree"
        bundle = {
            "kind": kind,
            "model": trained["models"][kind],
            "features": list(FEATURE_NAMES),
            "candidates": cands,
            "rule": asdict(rule),
            "trained_on": f"{ds_name}/{splits['train']}",
            "segmentation_model": model,
        }
        sel_path = default_selector_path(cfg)
        sel_path.parent.mkdir(parents=True, exist_ok=True)
        import joblib

        joblib.dump(bundle, sel_path)
        plot_tree_figure(trained["models"]["tree"], exp_dir / "figures" / "decision_tree")

        from lowlight.analysis import chart_selector

        chart_selector(exp_dir)
        write_meta(
            exp_dir,
            cfg,
            {
                "candidates": cands,
                "best_fixed_on_train": best_fixed,
                "rule": asdict(rule),
                "saved_selector": str(sel_path),
                "saved_kind": kind,
                "n_train": len(data["train"]),
                "n_eval": n_eval,
                "dataset": {"name": ds_name, "split": splits["eval"], "n_images": n_eval},
                "end": now(),
            },
        )
    return exp_dir


def plot_tree_figure(tree, path_without_ext: Path) -> None:
    """Picture of the decision tree for the report (PID 9.8 step 6)."""
    from sklearn.tree import plot_tree

    from lowlight.viz import _plt, save_figure

    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(
        tree,
        feature_names=list(FEATURE_NAMES),
        class_names=[str(c) for c in tree.classes_],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Learned selector: decision tree trained on the tuning split")
    save_figure(fig, path_without_ext)
    plt.close(fig)
