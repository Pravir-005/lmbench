from lmbench.render import context_rows, ranking_rows, to_html, to_markdown
from lmbench.scoring import PROFILES, rank
from tests.helpers import HARDWARE, entry

CTX = [{"ctx": 1024, "gen_tps": 12.0, "offload_pct": 0.0, "error": None},
       {"ctx": 4096, "gen_tps": 6.5, "offload_pct": 25.0, "error": None},
       {"ctx": 8192, "gen_tps": None, "offload_pct": None, "error": "CUDA out of memory"}]


def make():
    entries = {"a&b": entry("a&b", ctx=CTX), "z": entry("z", tps=5, quality=0.5)}
    return entries, rank(entries, PROFILES["balanced"], budget_gb=4)


def test_ranking_rows_shape_and_order():
    entries, ranked = make()
    headers, rows = ranking_rows(ranked)
    assert headers[:3] == ["#", "Model", "Score"] and len(rows) == 2
    assert [r[0] for r in rows] == ["1", "2"] and rows[0][1] == "a&b"


def test_context_rows_show_offload_and_failures():
    entries, _ = make()
    headers, rows = context_rows(entries)
    assert headers == ["Model", "1024 ctx", "4096 ctx", "8192 ctx"]
    assert rows[0] == ["a&b", "12.0", "6.5 (25% off)", "failed"]
    assert context_rows({"m": entry("m")}) is None


def test_markdown_and_html_outputs():
    entries, ranked = make()
    md = to_markdown(ranked, PROFILES["balanced"], HARDWARE, entries)
    assert md.startswith("# lmbench results (balanced profile)") and "| # | Model |" in md
    assert "TestCPU" in md and "Generation speed by context size" in md
    html = to_html(ranked, PROFILES["balanced"], HARDWARE, entries)
    assert "<table>" in html and "a&amp;b" in html and "a&b" not in html     # escaped
