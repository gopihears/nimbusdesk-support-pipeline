"""Static guards: no secret ever reaches a shared cache, a URL or the environment."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts and "tests" not in p.parts]
SECRETISH = ("key", "secret", "token", "password", "ctx", "context")


def _is_cache(dec) -> bool:
    node = dec.func if isinstance(dec, ast.Call) else dec
    return isinstance(node, ast.Attribute) and node.attr in ("cache_data", "cache_resource", "cache")


def test_no_cached_function_takes_secret_like_params():
    bad = []
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and any(map(_is_cache, node.decorator_list)):
                for arg in node.args.args + node.args.kwonlyargs:
                    if any(s in arg.arg.lower() for s in SECRETISH) and not arg.arg.startswith("_"):
                        bad.append(f"{path.name}:{node.name}({arg.arg})")
    assert not bad, bad


def test_no_query_params_or_env_writes_with_secrets():
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        assert "st.query_params[" not in text, path
        assert "os.environ[" not in text or path.name == "config.py", path
        # Raw keys are read only where a key is checked (setup) or a provider client is built (cloud glue).
        assert "reveal(" not in text or path.name in ("session.py", "session_setup.py", "cloud.py"), path
