"""The code cells of the Kaggle notebook are copies of the functions of ``src/``."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _functions(code: str) -> dict[str, str]:
    nodes = ast.parse(code).body
    return {n.name: ast.dump(n) for n in nodes if isinstance(n, ast.FunctionDef | ast.ClassDef)}


def test_notebook_code_is_the_code_of_src():
    notebook = json.loads((ROOT / "kaggle/vlm_counting_bias.ipynb").read_text())
    cells = ["".join(cell["source"]) for cell in notebook["cells"]]
    modules = dict(
        c.removeprefix("%%writefile ").split("\n", 1) for c in cells if c.startswith("%%writefile")
    )
    assert modules
    for path, code in modules.items():
        source = _functions((ROOT / "src" / path).read_text())
        for name, body in _functions(code).items():
            assert body == source[name], f"{path}: {name}"
