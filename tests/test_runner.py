"""Runner tests: smoke run, resumability, darkness levels, parameter sweep, speed (PID 11.3)."""

import json

import pytest

from lowlight.config import load_config
from lowlight.models import BrightnessSegmenter
from lowlight.runner import (
    expand_entry,
    make_condition,
    read_csv,
    run_conditions,
    run_experiment,
    run_speed,
)


class CountingFactory:
    """Model factory that counts how often a model is loaded."""

    def __init__(self):
        self.calls = 0

    def __call__(self, name):
        self.calls += 1
        return BrightnessSegmenter()


def make_cfg(fake_cfg_path, tmp_path, **extra):
    cfg = load_config(
        fake_cfg_path,
        {
            "paths": {
                "results_root": str(tmp_path / "results"),
                "weights_root": str(tmp_path / "weights"),
            },
            "n_boot": 50,
        },
    )
    cfg.update(extra)
    return cfg


def e1_like(fake_cfg_path, tmp_path, name="t_real"):
    return make_cfg(
        fake_cfg_path,
        tmp_path,
        experiment=name,
        type="conditions",
        dataset={"name": "acdc_night", "split": "val"},
        models=["dummy"],
        levels=[None],
        methods=["none", "gamma", "clahe"],
    )


def test_condition_keys_are_stable():
    a = make_condition("m", "clahe", {"tile_grid": 8, "clip_limit": 2.0})
    b = make_condition("m", "clahe", {"clip_limit": 2, "tile_grid": 8.0})
    assert a.key == b.key == "m__real__clahe__clip2_tile8"
    assert make_condition("m", "none", {}, "L3", noise=False).key == "m__L3-nonoise__none__default"
    long = make_condition(
        "m",
        "adaptive_gamma_clahe",
        {"target_mean": 0.45, "min_gamma": 0.25, "max_gamma": 1.0, "clip_limit": 2, "tile_grid": 8},
    )
    other = make_condition(
        "m",
        "adaptive_gamma_clahe",
        {"target_mean": 0.45, "min_gamma": 0.25, "max_gamma": 1.0, "clip_limit": 3, "tile_grid": 8},
    )
    assert len(long.key.split("__")[-1]) <= 32  # short enough for Windows paths
    assert long.key != other.key  # but still unique


def test_smoke_run_writes_every_output(fake_cfg_path, tmp_path):
    cfg = e1_like(fake_cfg_path, tmp_path)
    out = run_conditions(cfg, CountingFactory(), progress=False)
    for name in ("per_image.csv", "summary.csv", "per_class.csv", "meta.json", "run.log"):
        assert (out / name).is_file(), name
    summary = read_csv(out / "summary.csv")
    assert [r["method"] for r in summary] == ["none", "gamma", "clahe"]
    assert len(read_csv(out / "per_image.csv")) == 3 * 2  # 3 methods x 2 val images
    assert list((out / "samples").glob("*.png")), "sample grids missing"
    gamma = next(r for r in summary if r["method"] == "gamma")
    assert gamma["diff_ci_low"] != "" and gamma["miou_ci_low"] != ""
    meta = json.loads((out / "meta.json").read_text())
    assert meta["conditions_run"] == 3 and meta["dataset"]["n_images"] == 2
    assert meta["params_source"]["gamma"] == "default"


def test_second_run_does_no_work_and_gives_identical_csvs(fake_cfg_path, tmp_path):
    cfg = e1_like(fake_cfg_path, tmp_path)
    factory = CountingFactory()
    out = run_conditions(cfg, factory, progress=False)
    first = {n: (out / n).read_text() for n in ("summary.csv", "per_image.csv", "per_class.csv")}
    run_conditions(cfg, factory, progress=False)
    assert factory.calls == 1  # the model was not even loaded the second time
    meta = json.loads((out / "meta.json").read_text())
    assert meta["conditions_run"] == 0 and meta["conditions_skipped"] == 3
    for n, text in first.items():
        assert (out / n).read_text() == text


def test_resume_refuses_a_different_protocol(fake_cfg_path, tmp_path):
    cfg = e1_like(fake_cfg_path, tmp_path)
    run_conditions(cfg, CountingFactory(), progress=False)
    with pytest.raises(ValueError, match="inference_short_side"):
        run_conditions({**cfg, "inference_short_side": 1024}, CountingFactory(), progress=False)
    with pytest.raises(ValueError, match="limit"):
        run_conditions({**cfg, "limit": 1}, CountingFactory(), progress=False)


def test_darkness_levels_and_noise_ablation(fake_cfg_path, tmp_path):
    cfg = make_cfg(
        fake_cfg_path,
        tmp_path,
        experiment="t_dark",
        dataset={"name": "cityscapes", "split": "val"},
        models=["dummy", {"name": "dummy2", "limit": 1}],
        levels=["L0", "L3"],
        methods=["none", "gamma"],
        extra=[{"level": "L3", "noise": False}],
    )
    out = run_conditions(cfg, CountingFactory(), progress=False)
    summary = read_csv(out / "summary.csv")
    assert len(summary) == 2 * (2 * 2 + 2)  # models x (levels x methods + ablation)
    assert {r["level"] for r in summary} == {"L0", "L3"}
    assert any(r["noise"] == "False" for r in summary)
    small = [r for r in summary if r["model"] == "dummy2"]
    assert all(r["n_images"] == "1" for r in small)  # the per-model limit was applied
    l0 = next(
        r for r in summary if r["model"] == "dummy" and r["level"] == "L0" and r["method"] == "none"
    )
    l3 = next(
        r for r in summary if r["model"] == "dummy" and r["level"] == "L3" and r["method"] == "none"
    )
    assert l0["miou"] != l3["miou"]  # darkening changed what the model sees


def test_param_sweep_and_best_params(fake_cfg_path, tmp_path):
    cfg = make_cfg(
        fake_cfg_path,
        tmp_path,
        experiment="t_sweep",
        dataset={"name": "acdc_night", "split": "train"},
        models=["dummy"],
        write_best_params=True,
        conditions=[
            {"method": "none"},
            {"method": "gamma", "grid": {"gamma": [0.4, 0.6]}},
            {"method": "clahe", "grid": {"clip_limit": [1.0, 2.0], "tile_grid": [4]}},
            {"method": "gamma_clahe", "from_best": {"gamma": 1, "clahe": 1}},
        ],
    )
    out = run_conditions(cfg, CountingFactory(), progress=False)
    assert len(read_csv(out / "summary.csv")) == 1 + 2 + 2 + 1
    best = json.loads((out / "best_params.json").read_text())
    assert set(best["params"]) >= {"gamma", "clahe", "gamma_clahe"}
    assert best["params"]["gamma"]["gamma"] in (0.4, 0.6)
    assert best["tuned_on"] == "acdc_night/train"

    # A later experiment reads the tuned values through params_from.
    cfg2 = e1_like(fake_cfg_path, tmp_path, "t_after")
    cfg2["params_from"] = "t_sweep"
    out2 = run_conditions(cfg2, CountingFactory(), progress=False)
    meta = json.loads((out2 / "meta.json").read_text())
    assert meta["params_source"]["gamma"] == "tuned"
    gamma_row = next(r for r in read_csv(out2 / "summary.csv") if r["method"] == "gamma")
    assert json.loads(gamma_row["params"]) == best["params"]["gamma"]


def test_from_best_needs_finished_rows(fake_cfg):
    with pytest.raises(ValueError):
        expand_entry({"method": "gamma_clahe", "from_best": {"gamma": 3}}, fake_cfg, None, [])


def test_speed_experiment(fake_cfg_path, tmp_path):
    cfg = make_cfg(
        fake_cfg_path,
        tmp_path,
        experiment="t_speed",
        type="speed",
        dataset={"name": "acdc_night", "split": "val"},
        methods=["none", "gamma"],
        warmup=1,
        runs=2,
        models=["dummy"],
        model_runs=2,
        model_warmup=1,
    )
    out = run_speed(cfg, CountingFactory())
    rows = read_csv(out / "speed.csv")
    assert [(r["kind"], r["name"]) for r in rows] == [
        ("method", "none"),
        ("method", "gamma"),
        ("model", "dummy"),
    ]
    assert all(float(r["median_ms"]) >= 0 for r in rows)


def test_unknown_experiment_type(fake_cfg):
    with pytest.raises(ValueError):
        run_experiment({**fake_cfg, "experiment": "x", "type": "nonsense"})
