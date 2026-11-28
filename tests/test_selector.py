"""Selector tests (PID 11.3): rule choices, learned selector on a tiny table, full E6 run."""

import json

import numpy as np
import pytest

from lowlight.config import load_config
from lowlight.models import BrightnessSegmenter
from lowlight.runner import read_csv
from lowlight.selector import (
    RuleSelector,
    Selector,
    explain_tree_path,
    feature_matrix,
    oracle_labels,
    run_selector_experiment,
    train_classifiers,
)

pytest.importorskip("sklearn")


def feats(mean_l, noise):
    return {
        "mean_l": mean_l,
        "median_l": mean_l,
        "std_l": 0.1,
        "frac_dark": 0.5,
        "frac_bright": 0.0,
        "rms_contrast": 0.1,
        "entropy": 5.0,
        "noise_sigma": noise,
        "light_source_ratio": 0.0,
    }


def test_oracle_prefers_none_when_gain_is_tiny():
    methods = ["none", "gamma", "clahe"]
    miou = np.array(
        [
            [0.50, 0.503, 0.40],  # gamma wins by 0.3 points -> none
            [0.50, 0.60, 0.55],  # gamma clearly better
            [np.nan, np.nan, np.nan],
        ]
    )
    assert oracle_labels(miou, methods) == ["none", "gamma", "none"]
    assert oracle_labels(miou, methods, margin=0.0)[0] == "gamma"


def test_rule_choices():
    rule = RuleSelector(bright_threshold=0.4, noise_threshold=0.03)
    assert rule.choose(feats(0.6, 0.01))[0] == "none"
    assert rule.choose(feats(0.1, 0.10))[0] == "adaptive_gamma"
    assert rule.choose(feats(0.1, 0.01))[0] == "adaptive_gamma_clahe"


def test_default_selector_none_for_bright_and_gamma_method_for_dark():
    sel = Selector()
    bright = np.full((40, 60, 3), 200, np.uint8)
    dark = np.random.default_rng(0).integers(0, 30, (40, 60, 3), dtype=np.uint8)
    assert sel.choose(bright)[0] == "none"
    method, _, reason, _ = sel.choose(dark)
    assert "gamma" in method and reason


def test_learned_selector_on_tiny_table():
    rng = np.random.default_rng(0)
    means, noises = rng.uniform(0, 1, 40), rng.uniform(0, 0.1, 40)
    table = [feats(m, n) for m, n in zip(means, noises, strict=True)]
    y = ["none" if f["mean_l"] > 0.5 else "gamma" for f in table]
    X = feature_matrix(table)
    out = train_classifiers(X, y, seed=0, max_depth=2)
    tree = out["models"]["tree"]
    assert (tree.predict(X) == np.array(y)).mean() > 0.9
    assert out["cv_accuracy"]["tree"] > 0.8
    assert "_l = " in explain_tree_path(tree, X[0])  # mean_l or median_l (equal in this table)


def test_e6_end_to_end(fake_cfg_path, tmp_path):
    cfg = load_config(
        fake_cfg_path,
        {
            "paths": {
                "results_root": str(tmp_path / "results"),
                "weights_root": str(tmp_path / "weights"),
            },
            "n_boot": 30,
        },
    )
    cfg.update(
        experiment="t_e6",
        type="selector",
        dataset={"name": "acdc_night"},
        model="dummy",
        candidates=["none", "gamma", "adaptive_gamma", "adaptive_gamma_clahe"],
    )
    out = run_selector_experiment(cfg, lambda name: BrightnessSegmenter())
    rows = read_csv(out / "summary.csv")
    assert [r["strategy"] for r in rows][0] == "none (no enhancement)"
    assert rows[-1]["strategy"] == "oracle (upper bound)"
    oracle = float(rows[-1]["miou"])
    assert all(float(r["miou"]) <= oracle + 1e-9 for r in rows)  # nothing beats the oracle
    assert (tmp_path / "weights" / "selector.joblib").is_file()
    assert (out / "figures" / "decision_tree.png").is_file()
    assert json.loads((out / "rule.json").read_text())["bright_threshold"] > 0

    sel = Selector.load(tmp_path / "weights" / "selector.joblib")
    method, params, reason, f = sel.choose(np.full((20, 30, 3), 40, np.uint8))
    assert method in cfg["candidates"] and reason and "mean_l" in f


def test_e6_needs_rule_methods(fake_cfg):
    cfg = {**fake_cfg, "experiment": "x", "dataset": {"name": "acdc_night"}, "candidates": ["none"]}
    with pytest.raises(ValueError):
        run_selector_experiment(cfg, lambda name: BrightnessSegmenter())
