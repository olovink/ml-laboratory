from __future__ import annotations

from ml_lab.site import build_site


def test_build_site_creates_pages_and_copies_figures(tmp_path) -> None:
    reports = tmp_path / "reports"
    figures = reports / "figures"
    figures.mkdir(parents=True)
    (figures / "x.png").write_bytes(b"fake-png")
    (reports / "report.md").write_text(
        "# Report\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![x](figures/x.png)\n",
        encoding="utf-8",
    )
    (reports / "benchmark.md").write_text("## Benchmark\n", encoding="utf-8")

    output = build_site(reports)

    assert (output / "index.html").exists()
    assert (output / "report.html").exists()
    assert (output / "benchmark.html").exists()
    assert (output / "figures" / "x.png").exists()
    html = (output / "report.html").read_text(encoding="utf-8")
    assert "<table>" in html
    assert "figures/x.png" in html
    index = (output / "index.html").read_text(encoding="utf-8")
    assert "report.html" in index
    assert "benchmark.html" in index
