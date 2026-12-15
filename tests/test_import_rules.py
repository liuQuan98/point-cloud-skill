"""Import hygiene: every ``point_cloud_skill`` import in the package and the tests names a module that exists.

AST scan (absolute and relative imports, ``importlib.import_module`` / ``__import__`` with a literal name), so a
module that imports something removed from the package fails here even when the import sits inside a function.
"""

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PKG_NAME = "point_cloud_skill"
PKG = REPO / PKG_NAME


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative(module: str | None, level: int, current: str, is_package: bool) -> str:
    base = current.split(".")
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join(base + ([module] if module else []))


def package_imports(source: str, current: str, is_package: bool = False) -> list[tuple[str, str | None]]:
    """``(module, name)`` pairs imported from the package in ``source``: ``name`` is the imported attribute of a
    ``from module import name`` (a submodule or an attribute), None for a plain module import."""
    out: list[tuple[str, str | None]] = []

    def ours(name: str) -> bool:
        return name == PKG_NAME or name.startswith(PKG_NAME + ".")

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out += [(a.name, None) for a in node.names if ours(a.name)]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module if node.level == 0 else _resolve_relative(node.module, node.level, current, is_package)
            if mod and ours(mod):
                out += [(mod, a.name) for a in node.names if a.name != "*"] or [(mod, None)]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in (
                "import_module", "__import__"):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                if ours(node.args[0].value):
                    out.append((node.args[0].value, None))
    return out


def _module_exists(name: str) -> bool:
    p = REPO.joinpath(*name.split("."))
    return p.with_suffix(".py").is_file() or (p / "__init__.py").is_file()


def _binds(node: ast.AST, name: str) -> bool:
    """Whether ``node`` (a top-level statement, searched through) binds ``name``."""
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            return True
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name:
            return True
        if isinstance(n, ast.alias) and (n.asname or n.name.split(".")[0]) == name:
            return True
    return False


def _defines(module: str, name: str) -> bool:
    """Whether ``module`` binds ``name`` in a top-level statement (or ``module.name`` is a submodule). Function
    bodies are not searched."""
    if _module_exists(f"{module}.{name}"):
        return True
    p = REPO.joinpath(*module.split("."))
    src = p / "__init__.py" if (p / "__init__.py").is_file() else p.with_suffix(".py")
    for node in ast.parse(src.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
        elif _binds(node, name):
            return True
    return False


def _sources() -> list[Path]:
    return sorted(PKG.rglob("*.py")) + sorted((REPO / "tests").rglob("*.py"))


def test_every_package_import_resolves():
    missing: dict[str, list[str]] = {}
    for path in _sources():
        is_pkg = path.name == "__init__.py"
        current = _module_name(path) if PKG in path.parents else PKG_NAME + "._tests_"
        for mod, name in package_imports(path.read_text(encoding="utf-8"), current, is_pkg):
            if not _module_exists(mod):
                missing.setdefault(str(path.relative_to(REPO)), []).append(mod)
            elif name is not None and not _defines(mod, name):
                missing.setdefault(str(path.relative_to(REPO)), []).append(f"{mod}.{name}")
    assert not missing, f"imports of modules or names that do not exist: {missing}"


@pytest.mark.parametrize("src, current, is_pkg, expected", [
    ("import point_cloud_skill.tools", "point_cloud_skill.runtime.engine", False,
     [("point_cloud_skill.tools", None)]),
    ("from point_cloud_skill.gif import narrate", "point_cloud_skill.gif.make_gif", False,
     [("point_cloud_skill.gif", "narrate")]),
    ("from ..render import cameras", "point_cloud_skill.gif.make_gif", False,
     [("point_cloud_skill.render", "cameras")]),
    ("from . import ids", "point_cloud_skill.contracts", True, [("point_cloud_skill.contracts", "ids")]),
    ("def f():\n    from point_cloud_skill.llm import x\n", "point_cloud_skill.tools.x", False,
     [("point_cloud_skill.llm", "x")]),
    ("import importlib\nimportlib.import_module('point_cloud_skill.gui.app')", "point_cloud_skill.x", False,
     [("point_cloud_skill.gui.app", None)]),
    ("import numpy\nfrom pathlib import Path\nx = 'point_cloud_skill.eval'", "point_cloud_skill.x", False, []),
])
def test_scanner(src, current, is_pkg, expected):
    assert package_imports(src, current, is_pkg) == expected


def test_resolver_rejects_missing_modules_and_names():
    assert _module_exists("point_cloud_skill.runtime.engine")
    assert not _module_exists("point_cloud_skill.eval")
    assert not _module_exists("point_cloud_skill.gui.viewmodel")
    assert _defines("point_cloud_skill.gif.viewmodel", "ascii_text")
    assert not _defines("point_cloud_skill.gif.viewmodel", "ReplayModel")
