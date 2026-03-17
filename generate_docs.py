#!/usr/bin/env python3
"""Generate HTML and PDF documentation from the NDP whitepaper."""

import os
import markdown
from pathlib import Path

WHITEPAPER = Path(__file__).parent / "NDP_WHITEPAPER.md"
DOCS_DIR = Path(__file__).parent / "docs"

CSS = """
:root {
    --bg: #0d1117;
    --surface: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --text-muted: #8b949e;
    --accent: #58a6ff;
    --accent2: #7ee787;
    --accent3: #d2a8ff;
    --code-bg: #0d1117;
    --table-alt: #1c2129;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

@page {
    size: A4;
    margin: 2cm;
    @bottom-center {
        content: "Neural Datagram Protocol — Page " counter(page);
        font-size: 9px;
        color: #8b949e;
    }
}

body {
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.7;
    max-width: 900px;
    margin: 0 auto;
    padding: 40px 30px;
    font-size: 15px;
}

/* Cover */
.cover {
    text-align: center;
    padding: 60px 0 40px;
    border-bottom: 2px solid var(--accent);
    margin-bottom: 40px;
}
.cover h1 {
    font-size: 2.8em;
    background: linear-gradient(135deg, var(--accent), var(--accent3));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 15px;
    letter-spacing: -0.5px;
}
.cover .subtitle {
    font-size: 1.3em;
    color: var(--text-muted);
    margin-bottom: 20px;
}
.cover .meta {
    font-size: 0.9em;
    color: var(--text-muted);
}
.cover .badge {
    display: inline-block;
    background: rgba(88, 166, 255, 0.15);
    color: var(--accent);
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.85em;
    border: 1px solid rgba(88, 166, 255, 0.3);
    margin-top: 15px;
}

h1 {
    font-size: 2em;
    color: var(--accent);
    margin: 50px 0 20px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
}
h2 {
    font-size: 1.5em;
    color: var(--accent2);
    margin: 35px 0 15px;
}
h3 {
    font-size: 1.2em;
    color: var(--accent3);
    margin: 25px 0 10px;
}

p { margin: 12px 0; }

a {
    color: var(--accent);
    text-decoration: none;
}
a:hover { text-decoration: underline; }

code {
    background: var(--code-bg);
    border: 1px solid var(--border);
    padding: 2px 7px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace;
    font-size: 0.9em;
    color: var(--accent3);
}

pre {
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px;
    overflow-x: auto;
    margin: 15px 0;
    line-height: 1.5;
}
pre code {
    background: none;
    border: none;
    padding: 0;
    color: var(--text);
    font-size: 0.85em;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 15px 0;
    font-size: 0.92em;
}
th {
    background: var(--surface);
    color: var(--accent);
    padding: 10px 14px;
    text-align: left;
    border: 1px solid var(--border);
    font-weight: 600;
}
td {
    padding: 8px 14px;
    border: 1px solid var(--border);
}
tr:nth-child(even) { background: var(--table-alt); }
tr:hover { background: rgba(88, 166, 255, 0.05); }

blockquote {
    border-left: 3px solid var(--accent);
    padding: 10px 20px;
    margin: 15px 0;
    background: var(--surface);
    border-radius: 0 8px 8px 0;
    color: var(--text-muted);
}

hr {
    border: none;
    border-top: 1px solid var(--border);
    margin: 30px 0;
}

strong { color: var(--accent2); }
em { color: var(--text-muted); font-style: italic; }

ul, ol {
    margin: 10px 0;
    padding-left: 25px;
}
li { margin: 5px 0; }

/* Protocol packet diagram highlight */
.packet-field {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-family: monospace;
    font-size: 0.85em;
    font-weight: bold;
}

/* TOC */
.toc {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px 30px;
    margin: 20px 0 40px;
}
.toc h2 {
    margin-top: 0;
    color: var(--accent);
    font-size: 1.2em;
}
.toc ul { list-style: none; padding-left: 0; }
.toc li { margin: 6px 0; }
.toc a { color: var(--text); }
.toc a:hover { color: var(--accent); }
.toc .section-num { color: var(--accent); margin-right: 8px; }

/* Footer */
.doc-footer {
    margin-top: 60px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
    text-align: center;
    color: var(--text-muted);
    font-size: 0.85em;
}

/* Print tweaks */
@media print {
    body { background: white; color: #1a1a1a; max-width: 100%; }
    code { background: #f4f4f4; color: #333; border-color: #ddd; }
    pre { background: #f8f8f8; border-color: #ddd; }
    pre code { color: #333; }
    th { background: #f0f0f0; color: #333; }
    tr:nth-child(even) { background: #f8f8f8; }
    h1 { color: #0366d6; }
    h2 { color: #22863a; }
    h3 { color: #6f42c1; }
    strong { color: #22863a; }
}
"""


def build_toc(md_text):
    """Extract table of contents from markdown headings."""
    lines = md_text.split("\\n")
    toc_items = []
    for line in lines:
        if line.startswith("## ") and not line.startswith("###"):
            title = line[3:].strip()
            anchor = title.lower().replace(" ", "-").replace(".", "").replace(":", "").replace("(", "").replace(")", "").replace("/", "")
            # Remove special chars
            anchor = ''.join(c for c in anchor if c.isalnum() or c == '-')
            toc_items.append(("section", title, anchor))
    return toc_items


def generate():
    DOCS_DIR.mkdir(exist_ok=True)

    md_text = WHITEPAPER.read_text(encoding="utf-8")

    # Separate the cover (title + subtitle) from body
    lines = md_text.split("\\n")

    # Convert markdown to HTML
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "codehilite", "toc"],
        extension_configs={
            "codehilite": {"css_class": "highlight", "guess_lang": False},
            "toc": {"permalink": True},
        },
    )
    body_html = md.convert(md_text)

    cover_html = """
    <div class="cover">
        <h1>Neural Datagram Protocol</h1>
        <div class="subtitle">A Binary Packet Format for GPU-Accelerated Neural Network Training</div>
        <div class="meta">
            <strong>Version 1.0</strong> — March 2026<br>
            QubitPage Research Division
        </div>
        <div class="badge">CONFIDENTIAL — Pre-Publication Draft</div>
    </div>
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Neural Datagram Protocol (NDP) — Whitepaper v1.0</title>
    <style>{CSS}</style>
</head>
<body>
    {cover_html}
    <div class="content">
        {body_html}
    </div>
    <div class="doc-footer">
        <p>&copy; 2026 QubitPage Research Division. All rights reserved.</p>
        <p>Generated from NDP Whitepaper v1.0 — Protocol implementation: <a href="https://qubitpage.com">qubitpage.com</a></p>
    </div>
</body>
</html>"""

    html_path = DOCS_DIR / "ndp-whitepaper.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"HTML: {html_path} ({html_path.stat().st_size:,} bytes)")

    # Generate PDF
    try:
        from weasyprint import HTML as WeasyHTML
        pdf_path = DOCS_DIR / "ndp-whitepaper.pdf"
        WeasyHTML(string=html, base_url=str(DOCS_DIR)).write_pdf(str(pdf_path))
        print(f"PDF:  {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    except Exception as e:
        print(f"PDF generation failed: {e}")
        print("Trying pandoc fallback...")
        os.system(f'pandoc "{WHITEPAPER}" -o "{DOCS_DIR}/ndp-whitepaper.pdf" --pdf-engine=xelatex 2>/dev/null || echo "Pandoc PDF also failed"')

    return html_path, DOCS_DIR / "ndp-whitepaper.pdf"


if __name__ == "__main__":
    generate()
