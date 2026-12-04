"""Guardrails: fail loudly if the core of the project changes by accident.

If one of these tests fails after a change you MEANT to make (new results, a fixed method),
run `python scripts/update_guardrails.py` and commit tests/guard/ with the change.
If you did not mean to change anything, undo your change instead.
"""

import json
import shutil

import pytest

from lowlight import guardrails as g

FIX = "If this change is intended, run: python scripts/update_guardrails.py"

# The files the project cannot work without. Deleting or renaming one of them fails here.
CORE_FILES = [
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "app/requirements.txt",
    "app/streamlit_app.py",
    "app/ui.py",
    "app/research.py",
    "app/views/home.py",
    "app/views/analyse.py",
    "app/views/batch.py",
    "app/views/results.py",
    "app/views/about.py",
    "configs/default.yaml",
    "configs/darkness_levels.yaml",
    "src/lowlight/enhance.py",
    "src/lowlight/darken.py",
    "src/lowlight/models.py",
    "src/lowlight/metrics.py",
    "src/lowlight/stats.py",
    "src/lowlight/selector.py",
    "src/lowlight/runner.py",
    "src/lowlight/demo.py",
    "src/lowlight/product.py",
    "results/e1_real_night/summary.csv",
    "results/e3_param_sweep/best_params.json",
    "docs/PROJECT_GUIDE.md",
    "docs/PROGRESS.md",
]

ENHANCEMENT_METHODS = [
    "none",
    "gamma",
    "he",
    "clahe",
    "gamma_clahe",
    "adaptive_gamma",
    "adaptive_gamma_clahe",
    "agcwd",
]


@pytest.mark.parametrize("path", CORE_FILES)
def test_core_file_exists(path):
    assert (g.REPO / path).is_file(), f"Core file missing: {path}"


def test_all_enhancement_methods_are_still_available():
    from lowlight.enhance import available_methods

    missing = set(ENHANCEMENT_METHODS) - set(available_methods())
    assert not missing, f"Enhancement methods removed: {sorted(missing)}"


def test_results_and_configs_are_unchanged():
    """Our real results and the settings behind them must not change without a deliberate update."""
    if shutil.which("git") is None:
        pytest.skip("git is needed to list the committed files")
    stored = json.loads(g.MANIFEST.read_text(encoding="utf-8"))
    diff = g.compare_fingerprints(stored, g.current_fingerprints())
    assert not any(diff.values()), f"Protected files differ: {diff}. {FIX}"


def test_core_methods_give_the_same_outputs():
    """Enhancement, darkening and mIoU give the same outputs as when the results were made."""
    diff = g.compare_golden(g.load_golden(), g.golden_outputs())
    assert not any(diff.values()), f"Core outputs differ: {diff}. {FIX}"


def test_guard_detects_changes():
    """The checks themselves work: a changed, removed or added file / output is reported."""
    old = {"a.csv": "1", "b.csv": "2"}
    new = {"a.csv": "9", "c.csv": "3"}
    assert g.compare_fingerprints(old, new) == {
        "changed": ["a.csv"],
        "removed": ["b.csv"],
        "added": ["c.csv"],
    }
    img = g.guard_image()
    moved = img.copy()
    moved[0, 0, 0] = (int(moved[0, 0, 0]) + 5) % 256
    assert g.compare_golden({"x": img}, {"x": moved})["changed"] == ["x"]
    assert not any(g.compare_golden({"x": img}, {"x": img.copy()}).values())


def test_line_endings_do_not_change_fingerprints(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x,y\n1,2\n")
    b.write_bytes(b"x,y\r\n1,2\r\n")
    assert g.file_digest(a) == g.file_digest(b)
