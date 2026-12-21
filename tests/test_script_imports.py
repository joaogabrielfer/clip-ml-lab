"""Every `from <local module> import <name>` must resolve, including lazy imports inside functions.

GPU scripts cannot be imported in CI (no torch), so a bad name in one of them used to go unnoticed until the
script ran: a missing `storage_guard` name once stopped the warm GPU worker from starting at all.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
PACKAGE = ROOT / "lume_core"


def _module_path(module: str) -> Path | None:
    if module == "lume_core":
        return PACKAGE / "__init__.py"
    if module.startswith("lume_core."):
        return PACKAGE / f"{module.split('.', 1)[1]}.py"
    path = SCRIPTS / f"{module}.py"
    return path if path.exists() else None


def _defined_names(path: Path) -> set[str]:
    """Names bound at module level, including inside top-level if/try/with/for blocks."""
    names: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update((a.asname or a.name).split(".")[0] for a in node.names)
                continue
            for field in ("body", "orelse", "finalbody"):
                visit(getattr(node, field, []))
            for handler in getattr(node, "handlers", []):
                visit(handler.body)
            names.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))

    visit(ast.parse(path.read_text(encoding="utf-8")).body)
    return names


def test_local_imports_resolve() -> None:
    broken: list[str] = []
    checked = 0
    for path in sorted([*SCRIPTS.glob("*.py"), *PACKAGE.glob("*.py")]):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            target = _module_path(node.module)
            if target is None:
                continue
            defined = _defined_names(target) if target.exists() else set()
            for alias in node.names:
                checked += 1
                is_submodule = node.module == "lume_core" and (PACKAGE / f"{alias.name}.py").exists()
                if alias.name != "*" and alias.name not in defined and not is_submodule:
                    broken.append(f"{path.name}:{node.lineno} imports {node.module}.{alias.name}")
    assert checked > 100
    assert not broken, "\n".join(broken)
