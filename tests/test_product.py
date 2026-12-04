"""Scene breakdown, batch rows and reading the published results (lowlight.product)."""

import csv

import numpy as np

from lowlight import product
from lowlight.labels import CLASSES, IGNORE_INDEX


def _mask():
    m = np.full((10, 10), IGNORE_INDEX, dtype=np.uint8)
    m[:5] = CLASSES.index("road")  # 50 pixels
    m[5:8] = CLASSES.index("car")  # 30 pixels
    m[8, :] = CLASSES.index("person")  # 10 pixels, last row stays ignored
    return m


def test_class_coverage_ignores_255_and_sorts():
    rows = product.class_coverage(_mask())
    assert [r["class"] for r in rows] == ["road", "car", "person"]
    assert abs(rows[0]["share"] - 50 / 90) < 1e-9
    assert abs(sum(r["share"] for r in rows) - 1) < 1e-9
    assert rows[0]["color"] == "#804080"
    assert product.class_coverage(np.full((3, 3), IGNORE_INDEX, np.uint8)) == []


def test_group_coverage_and_objects():
    g = product.group_coverage(_mask())
    assert set(g) == set(product.GROUPS)
    assert abs(g["Vehicles"] - 30 / 90) < 1e-9 and g["Sky"] == 0
    assert product.present_objects(_mask()) == ["car", "person"]


def test_batch_row():
    img = np.full((10, 10, 3), 40, np.uint8)
    row = product.batch_row("a.png", img, img * 2, _mask(), "gamma", {"gamma": 0.8}, 12.345)
    assert row["file"] == "a.png" and row["method"] == "gamma"
    assert row["lightness after"] > row["lightness before"]
    assert row["Road and sidewalk (%)"] == 55.6 and row["road users seen"] == "car, person"
    assert row["time (ms)"] == 12.3


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_headline_and_best(tmp_path):
    base = {"model": "segformer_b0", "n_images": "300", "diff_ci_low": "", "diff_ci_high": ""}
    _write(
        tmp_path / "e1_real_night" / "summary.csv",
        [
            {**base, "method": "none", "miou": "0.25", "diff_vs_none": "", "significant": ""},
            {
                **base,
                "method": "he",
                "miou": "0.22",
                "diff_vs_none": "-0.03",
                "significant": "True",
                "diff_ci_low": "-0.04",
                "diff_ci_high": "-0.02",
            },
            {
                **base,
                "method": "gamma",
                "miou": "0.26",
                "diff_vs_none": "0.01",
                "significant": "True",
            },
        ],
    )
    rows = product.headline_table(tmp_path)
    assert rows[0]["model"] == "SegFormer-B0" and rows[0]["mIoU (%)"] == 25.0
    assert rows[1]["95% CI (points)"] == "-4.0 to -2.0"
    best = product.best_per_model(rows)
    assert best == [
        {
            "model": "SegFormer-B0",
            "baseline mIoU (%)": 25.0,
            "best method": "gamma",
            "gain (points)": 1.0,
        }
    ]
    assert product.headline_table(tmp_path / "missing") == []


def test_speed_and_class_tables(tmp_path):
    _write(
        tmp_path / "e5_speed" / "speed.csv",
        [
            {
                "kind": "model",
                "name": "segformer_b2",
                "device": "cuda",
                "image_size": "2048x1024",
                "median_ms": "119.06",
            }
        ],
    )
    _write(
        tmp_path / "e4_classwise" / "class_ranking.csv", [{"class": "sky", "mean_delta": "0.0217"}]
    )
    assert product.speed_table(tmp_path)[0]["name"] == "SegFormer-B2"
    assert product.speed_table(tmp_path)[0]["median (ms)"] == 119.1
    assert product.class_changes(tmp_path) == [{"class": "sky", "mean change (points)": 2.17}]


def test_darkness_table(tmp_path):
    _write(
        tmp_path / "e2_controlled_darkness" / "summary.csv",
        [
            {
                "model": "segformer_b0",
                "level": "L3",
                "noise": "True",
                "method": "none",
                "miou": "0.404",
                "significant": "",
            },
            {
                "model": "segformer_b0",
                "level": "L3",
                "noise": "False",
                "method": "gamma",
                "miou": "0.598",
                "significant": "True",
            },
        ],
    )
    rows = product.darkness_table(tmp_path)
    assert rows[0] == {
        "model": "SegFormer-B0",
        "level": "L3",
        "method": "none",
        "mIoU (%)": 40.4,
        "significant": False,
    }
    assert rows[1]["level"] == "L3 (no noise)" and rows[1]["significant"] is True


def test_research_readers_on_published_results():
    """The Research page readers work on the real result files in results/."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results"
    sweep = product.sweep_table(root)
    assert sweep and any(r.get("best") for r in sweep)
    assert product.selector_table(root)
    assert product.selector_accuracy(root)
    days = product.day_night_table(root)
    assert days
    levels = product.calibration_levels(root)
    assert levels
    heat = product.class_delta_long(root)
    assert heat and all("class" in r for r in heat)


def test_research_readers_handle_missing_files(tmp_path):
    assert product.sweep_table(tmp_path) == []
    assert product.selector_table(tmp_path) == []
    assert product.day_night_table(tmp_path) == []
    assert product.class_delta_long(tmp_path) == []
    assert not product.calibration_levels(tmp_path)
