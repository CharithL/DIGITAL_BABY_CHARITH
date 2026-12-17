import ast
from pathlib import Path

import pytest

from charith.baby.nursery.config import REPO_ROOT


@pytest.mark.parametrize("package", ["nursery", "language"])
def test_face_is_opt_in(package):
    for path in (Path(REPO_ROOT) / "src/charith/baby" / package).rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                names = [n.name for n in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                assert all("face" not in n.split(".") for n in names), path
