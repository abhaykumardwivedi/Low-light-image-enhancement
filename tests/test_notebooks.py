"""The generated Colab notebooks are valid JSON and every code cell is valid Python."""

import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("colab_*.ipynb"))


def test_all_notebooks_exist():
    names = {p.name for p in NOTEBOOKS}
    assert {
        "colab_data_setup.ipynb",
        "colab_model_check.ipynb",
        "colab_run.ipynb",
        "colab_demo.ipynb",
        "colab_everything.ipynb",
        "colab_finish.ipynb",
    } <= names


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_parse(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, "notebook has no code"
    for i, cell in enumerate(code):
        ast.parse("".join(cell["source"]), filename=f"{path.name} cell {i}")
