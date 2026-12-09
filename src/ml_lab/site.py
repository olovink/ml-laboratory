from __future__ import annotations

import shutil
from pathlib import Path

import markdown

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  color: #1f2328;
  background: #ffffff;
  line-height: 1.55;
}
header {
  padding: 12px 24px;
  border-bottom: 1px solid #d0d7de;
  background: #f6f8fa;
}
header a { color: #0969da; text-decoration: none; font-weight: 600; }
main { max-width: 1100px; margin: 0 auto; padding: 24px; }
h1, h2, h3 { line-height: 1.25; }
h1 { border-bottom: 1px solid #d0d7de; padding-bottom: 8px; }
table { border-collapse: collapse; margin: 16px 0; width: 100%; display: block; overflow-x: auto; }
th, td { border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; }
th { background: #f6f8fa; }
tr:nth-child(even) td { background: #fafbfc; }
img { max-width: 100%; height: auto; border: 1px solid #d0d7de; border-radius: 6px; margin: 8px 0; }
code { background: #f6f8fa; padding: 2px 5px; border-radius: 4px; font-size: 0.92em; }
pre { background: #f6f8fa; padding: 14px; border-radius: 6px; overflow-x: auto; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #d0d7de; margin: 0; padding-left: 16px; color: #57606a; }
ul { padding-left: 22px; }
"""

PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
<header><a href="index.html">ML Laboratory</a></header>
<main>
{body}
</main>
</body>
</html>
"""


def _convert(markdown_text: str) -> str:
    return markdown.markdown(markdown_text, extensions=["tables", "fenced_code"])


def build_site(
    reports_dir: Path,
    output_dir: Path | None = None,
    title: str = "ML Laboratory reports",
) -> Path:
    """Render every Markdown report in ``reports_dir`` to a static HTML site."""
    reports_dir = Path(reports_dir)
    output = Path(output_dir) if output_dir is not None else reports_dir / "site"
    output.mkdir(parents=True, exist_ok=True)

    figures_dir = reports_dir / "figures"
    if figures_dir.exists():
        shutil.copytree(figures_dir, output / "figures", dirs_exist_ok=True)

    markdown_files = sorted(reports_dir.glob("*.md"))
    if not markdown_files:
        raise FileNotFoundError(f"No Markdown reports found in {reports_dir}")

    links: list[tuple[str, str]] = []
    for markdown_path in markdown_files:
        html_name = f"{markdown_path.stem}.html"
        body = _convert(markdown_path.read_text(encoding="utf-8"))
        (output / html_name).write_text(
            PAGE_TEMPLATE.format(title=f"{title}: {markdown_path.stem}", css=CSS, body=body),
            encoding="utf-8",
        )
        links.append((markdown_path.stem, html_name))

    index_body = ["<h1>ML Laboratory</h1>", "<p>Generated experiment reports:</p>", "<ul>"]
    index_body.extend(f'<li><a href="{href}">{name}</a></li>' for name, href in links)
    index_body.append("</ul>")
    (output / "index.html").write_text(
        PAGE_TEMPLATE.format(title=title, css=CSS, body="\n".join(index_body)),
        encoding="utf-8",
    )
    return output
