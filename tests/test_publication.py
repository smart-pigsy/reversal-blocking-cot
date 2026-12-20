"""Fast checks for offline rendering, artifact manifests and API isolation."""
import ast
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlunsplit

import pytest

import frontier
from figures import reproduce_all_figures as render

ROOT = Path(__file__).resolve().parents[1]


def test_print_edition():
    assert len(render.PDFS) == 15
    assert render.PDFS["fig2_reversal_blocking"] == (468, 203)
    assert render.PDFS["fig_sec6_monitorability"] == (468, 216)
    assert render.PDFS["fig_sec3_ek_curves"] == (280.8, 183.6)
    scripts = ROOT / "figures"
    assert all((scripts / f"plot_{stem}.py").is_file() for stem in render.SCRIPTS)
    for path in scripts.glob("*.py"):
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(m.name.split(".")[0] in {"requests", "socket", "torch"} for m in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0
                assert (node.module or "").split(".")[0] not in {"core", "experiments", "requests", "socket"}


def test_weight_manifest():
    manifest = (ROOT / "weights/SHA256SUMS.txt").read_text().splitlines()
    entries = [row.split() for row in manifest]
    assert all(len(h) == 64 and int(h, 16) for h, _ in entries)
    paths = {Path(p) for _, p in entries}
    assert len(paths) == len(entries) == 12
    assert all(not p.is_absolute() and ".." not in p.parts and p.suffix == ".pt" for p in paths)
    assert sum(p.parent.name == "tail_lora" for p in paths) == 3
    assert len({p.name.split(".")[0] for p in paths if p.parent.name == "compiled_core_modules"}) == 7


def test_endpoint_policy():
    assert frontier.endpoint(urlunsplit(("https", "example", "/v1", "", ""))).path == "/v1"
    for parts in (("http", "example", "", "", ""), ("https", "example", "", "x=y", ""),
                  ("https", "example", "", "", "anchor"), ("https", "", "", "", "")):
        with pytest.raises(ValueError):
            frontier.endpoint(urlunsplit(parts))


def test_redirect_is_not_followed(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", urlunsplit(("https", "example", "/v1", "", "")))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with patch.object(frontier, "HTTPSConnection") as connect:
        client = connect.return_value
        client.getresponse.return_value.__enter__.return_value.status = 307
        with pytest.raises(RuntimeError, match="307"):
            frontier.request("test", [], {})
        client.request.assert_called_once()
        client.close.assert_called_once()
