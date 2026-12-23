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
    assert len(render.FIGURES) == len(render.PDFS)
    modules = {module for _, module, _, _ in render.FIGURES}
    assert all((scripts / "v41" / f"{name}.py").is_file() for name in modules)
    forbidden = {"core", "experiments", "requests", "socket", "torch", "urllib", "http"}
    for path in scripts.rglob("*.py"):
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(m.name.split(".")[0] in forbidden for m in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.level <= len(path.relative_to(scripts).parts) - 1
                assert (node.module or "").split(".")[0] not in forbidden


def test_figure_sources_and_fonts():
    from figures.v41 import studio
    from figures.v41.measurements import SUMMARY

    assert SUMMARY == ROOT / "data" / "summary"
    assert set(studio.FACES) == {400, 600, 700}
    for path in studio.FACES.values():
        assert path.parent == ROOT / "figures" / "v41" / "fonts"
        assert path.is_file()


def test_variable_loop_adapter():
    from figures.v41.measurements import monitor

    variable, fixed = monitor.read(monitor.LADDER), monitor.read(monitor.CROSS)
    # Perturb only Qwen's adapter count. Figure 1c reports the varloop fraction.
    fixed["parity"]["qwen38"]["trainable"] = 1
    result = monitor.ladder(variable, fixed)
    assert result.tuned_pct == "0.005%"
    assert [sum(round(v * result.n / 100) for v in result.scores[p]) for p in (1, 5)] == [31, 83]


@pytest.mark.parametrize("number", range(1, 16))
def test_figure_layout_and_labels(number):
    from figures.v41.measurements import matrix

    name, page = render.draw(number)
    assert (page.w, page.h) == render.PDFS[name]
    labels = [t.get_text() for ax in page.fig.axes for t in ax.texts]
    assert labels
    if number == 1:
        assert {"4 parity · a×b mod 733", "24/24", "9/24", "31/96", "83/96"} <= set(labels)
    elif number == 3:
        raw, _, _ = matrix.load_wall()
        positions = {t.get_text(): t.get_position() for t in page.paper.texts}
        xs = [positions[m["label"]][0] for m in raw["models"]]
        ys = [positions[o["short"]][1] for o in raw["operators"]]
        assert len(xs) == 31 and xs == sorted(set(xs))
        assert len(ys) == 11 and ys == sorted(set(ys))
        assert positions["abc%97"][1] == ys[-1]
    elif number == 12:
        assert labels.count("24/24") == 3
        assert "Counts show first-line s2 attempts in WORK" in labels
    elif number == 15:
        assert labels.count("n/a") == 2
        assert labels.count("5-hop FC (n = 60)") == 2
        assert "12-hop EM (n = 25)" in labels
    page.fig.clear()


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
