"""Charts, class-wise analysis (E4), report assets and the new CLI commands."""

import json

import pytest
import yaml

from lowlight.analysis import analyse, find_config, run_classwise
from lowlight.cli import main
from lowlight.config import load_config
from lowlight.models import BrightnessSegmenter
from lowlight.report import README_END, README_START, make_report_assets, markdown_table
from lowlight.runner import read_csv, run_conditions

pytest.importorskip("matplotlib")

FACTORY = lambda name: BrightnessSegmenter()  # noqa: E731


def base_cfg(fake_cfg_path, tmp_path):
    return load_config(
        fake_cfg_path,
        {
            "paths": {
                "results_root": str(tmp_path / "results"),
                "weights_root": str(tmp_path / "weights"),
            },
            "n_boot": 30,
        },
    )


def run_e1_e2(fake_cfg_path, tmp_path):
    """Tiny E1 and E2 runs under their real experiment names, with the dummy model."""
    cfg = base_cfg(fake_cfg_path, tmp_path)
    e1 = {
        **cfg,
        "experiment": "e1_real_night",
        "type": "conditions",
        "dataset": {"name": "acdc_night", "split": "val"},
        "models": ["segformer_b0"],
        "levels": [None],
        "methods": ["none", "gamma", "clahe"],
    }
    e2 = {
        **e1,
        "experiment": "e2_controlled_darkness",
        "dataset": {"name": "cityscapes", "split": "val"},
        "levels": ["L0", "L2", "L3"],
        "extra": [{"level": "L3", "noise": False}],
    }
    run_conditions(e1, FACTORY, progress=False)
    run_conditions(e2, FACTORY, progress=False)
    return cfg, e1, e2


def test_find_config():
    assert find_config("e1").name == "e1_real_night.yaml"
    with pytest.raises(FileNotFoundError):
        find_config("e99")


def test_charts_from_saved_files(fake_cfg_path, tmp_path):
    _, e1, e2 = run_e1_e2(fake_cfg_path, tmp_path)
    charts = analyse(e1)
    assert any("miou_segformer_b0" in str(p) for p in charts)
    charts2 = analyse(e2)
    names = [p.name for p in charts2]
    assert "darkness_segformer_b0" in names and "noise_ablation_segformer_b0_L3" in names
    for p in charts + charts2:
        assert p.with_suffix(".png").is_file() and p.with_suffix(".pdf").is_file()


def test_classwise_and_report(fake_cfg_path, tmp_path):
    cfg, _, _ = run_e1_e2(fake_cfg_path, tmp_path)
    e4 = {
        **cfg,
        "experiment": "e4_classwise",
        "type": "classwise",
        "sources": [
            {"experiment": "e1_real_night", "level": "real"},
            {"experiment": "e2_controlled_darkness", "level": "L3"},
        ],
    }
    out = run_classwise(e4)
    rows = read_csv(out / "delta_iou.csv")
    assert len(rows) == 2 + 2  # (gamma, clahe) x 2 sources
    assert (out / "class_ranking.csv").is_file()
    assert list((out / "figures").glob("*.png"))

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nold\n{README_END}\nend\n", encoding="utf-8")
    assets = make_report_assets(cfg, readme=readme)
    text = (assets / "RESULTS.md").read_text(encoding="utf-8")
    assert "not yet run" in text  # E3, E5, E6 have no results here
    assert (assets / "tables" / "e1_segformer_b0.md").is_file()
    assert (assets / "tables" / "e2_segformer_b0.csv").is_file()
    assert list((assets / "figures").glob("e1__*.png"))
    new = readme.read_text(encoding="utf-8")
    assert "old" not in new and "intro" in new and "end" in new and "e1_segformer_b0" in new


def test_report_with_no_results(tmp_path, fake_cfg_path):
    cfg = base_cfg(fake_cfg_path, tmp_path)
    assets = make_report_assets(cfg, update_readme=False)
    assert (assets / "RESULTS.md").read_text().count("not yet run") >= 7


def test_markdown_table():
    md = markdown_table([{"a": 1, "b": "x"}])
    assert md.splitlines() == ["| a | b |", "|---|---|", "| 1 | x |"]


def test_cli_prints_clear_errors(tmp_path, capsys, scene):
    from lowlight.datasets import write_image

    write_image(tmp_path / "in.png", scene)
    code = main(["enhance", "--input", str(tmp_path / "in.png"), "--method", "magic",
                 "--out", str(tmp_path / "o.png")])  # fmt: skip
    assert code == 2
    assert capsys.readouterr().err.startswith("Error: Unknown enhancement method 'magic'")
    assert main(["run", "--config", str(tmp_path / "missing.yaml")]) == 2


def test_cli_run_analyse_and_report(fake_cfg_path, tmp_path):
    roots = yaml.safe_load(fake_cfg_path.read_text())["datasets"]
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "experiment": "e7_cross_dataset",
                "type": "conditions",
                "datasets": roots,
                "dataset": {"name": "darkzurich", "split": "val"},
                "models": ["dummy"],
                "methods": ["none", "gamma"],
                "n_boot": 20,
            }
        ),
        encoding="utf-8",
    )
    results = tmp_path / "res"
    assert (
        main(["run", "--config", str(cfg_path), "--results-root", str(results), "--analyse"]) == 0
    )
    summary = read_csv(results / "e7_cross_dataset" / "summary.csv")
    assert len(summary) == 2
    assert main(["analyse", "--exp", "e1", "--results-root", str(results)]) == 0  # not yet run
    assert main(["report-assets", "--results-root", str(results), "--no-readme"]) == 0
    assert (results / "report_assets" / "tables" / "e7_dummy.md").is_file()
    meta = json.loads((results / "e7_cross_dataset" / "meta.json").read_text())
    assert meta["config"]["models"] == ["dummy"]
