#!/usr/bin/env python3
"""Build publication-grade PDF preprint from Markdown via Chrome Headless,
and render every page at 150 DPI into .cache/pdf_pages/ for visual QA.

Zero hardcoded user paths: discovers Chrome dynamically across macOS/Linux.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.md"
HTML_PATH = ROOT / ".cache" / "preprint_render.html"
PDF_PATH = ROOT / "JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.pdf"
PAGES_DIR = ROOT / ".cache" / "pdf_pages"

ACADEMIC_CSS = """
@page {
  size: letter;
  margin: 0.72in 0.68in 0.74in 0.68in;
  @top-left {
    content: "JAK1–TYK2 Allosteric Selectivity Atlas";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.4pt;
    color: #64748b;
  }
  @top-right {
    content: "Bailey (2026) | Preprint";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.4pt;
    color: #64748b;
  }
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.2pt;
    color: #555;
  }
}
@page :first {
  @top-left { content: none; }
  @top-right { content: none; }
}
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 9.4pt;
  line-height: 1.42;
  color: #1a1a1a;
  max-width: 100%;
  margin: 0;
  padding: 0;
}
h1 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 14.5pt;
  line-height: 1.25;
  color: #0f172a;
  margin: 0 0 8px 0;
  border-bottom: 1.5px solid #1e3a5f;
  padding-bottom: 6px;
}
h2 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 11.4pt;
  color: #1e3a5f;
  margin: 14px 0 6px 0;
  padding-bottom: 2px;
  border-bottom: 0.75px solid #cbd5e1;
  page-break-after: avoid;
  break-after: avoid;
}
h3 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.0pt;
  color: #1f2937;
  margin: 10px 0 4px 0;
  page-break-after: avoid;
  break-after: avoid;
}
h4 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.4pt;
  color: #1e3a5f;
  margin: 8px 0 3px 0;
  page-break-after: avoid;
  break-after: avoid;
}
p {
  margin: 0 0 7px 0;
  text-align: left;
  orphans: 3;
  widows: 3;
}
code, pre, a {
  hyphens: none;
  -webkit-hyphens: none;
}
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 8.0pt;
  background: #f3f4f6;
  padding: 0.5px 2.5px;
  border-radius: 2px;
  word-break: normal;
  overflow-wrap: normal;
}
a {
  color: #1d4ed8;
  text-decoration: none;
  overflow-wrap: anywhere;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.25pt;
  line-height: 1.21;
  margin: 4px 0 9px 0;
  page-break-inside: auto;
}
table code {
  font-size: 6.7pt;
  white-space: nowrap;
  padding: 0.5px 2px;
}
thead {
  display: table-header-group;
}
tr {
  page-break-inside: avoid;
  break-inside: avoid;
}
th, td {
  border: 1px solid #cbd5e1;
  padding: 2.2px 3.4px;
  vertical-align: top;
  text-align: left;
}
th {
  background: #eff4f9;
  color: #0f172a;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-weight: 600;
}
.table-caption {
  page-break-after: avoid;
  break-after: avoid;
  margin: 9px 0 3px 0;
  font-size: 8.5pt;
  line-height: 1.32;
}
blockquote {
  margin: 7px 0 10px 0;
  padding: 6px 10px;
  background: #f8fafc;
  border-left: 3px solid #1e3a5f;
  font-size: 8.9pt;
}
.fig-block {
  page-break-inside: avoid;
  break-inside: avoid;
  margin: 6px 0 9px 0;
  text-align: center;
}
img {
  max-width: 100%;
  max-height: 4.35in;
  width: auto;
  height: auto;
  display: block;
  margin: 3px auto 3px auto;
}
.fig-caption {
  font-size: 8.3pt;
  line-height: 1.33;
  color: #334155;
  text-align: left;
  margin: 4px 0 8px 0;
}
ul, ol {
  margin: 4px 0 8px 0;
  padding-left: 20px;
}
li {
  margin-bottom: 3px;
}
ol.references {
  font-size: 7.5pt;
  line-height: 1.22;
  padding-left: 20px;
}
ol.references li {
  page-break-inside: avoid;
  break-inside: avoid;
  margin-bottom: 2.0px;
}
.nowrap {
  white-space: nowrap;
}
hr {
  border: none;
  border-top: 0.75px solid #cbd5e1;
  margin: 9px 0;
}
"""


def find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No Chrome/Chromium executable found for PDF rendering.")


def embed_local_images(html: str) -> str:
    """Embed relative PNG images as base64 data URIs so headless Chrome never misses paths."""

    def _repl(match: re.Match[str]) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        img_path = (ROOT / src).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Referenced image not found: {img_path}")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{b64}"'

    return re.sub(r'src="([^"]+\.png)"', _repl, html)


def postprocess_html(html: str) -> str:
    # Tag the final References <ol> with class="references" so break-inside: avoid applies cleanly
    ref_hdr = re.search(r"(<h2[^>]*>.*?References.*?</h2>\s*)<ol>", html, flags=re.IGNORECASE | re.DOTALL)
    if ref_hdr:
        start, end = ref_hdr.span()
        html = html[:start] + ref_hdr.group(1) + '<ol class="references">' + html[end:]
    # Wrap figure image + bold Figure caption paragraph inside a single break-inside:avoid div
    html = re.sub(
        r"<p>(<img[^>]+>)</p>\s*<p>(<strong>Figure \d+[\.:].*?)</p>",
        r'<div class="fig-block">\1<p class="fig-caption">\2</p></div>',
        html,
        flags=re.DOTALL,
    )
    # Keep bold Table captions glued to the table directly beneath them
    html = re.sub(
        r"<p>(<strong>Table \d+[\.:].*?)</p>(\s*<table>)",
        r'<p class="table-caption">\1</p>\2',
        html,
        flags=re.DOTALL,
    )
    return html


def build_pdf() -> int:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    body_html = postprocess_html(embed_local_images(body_html))
    full_html = (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'/>\n"
        f"<title>{MD_PATH.stem}</title>\n<style>\n{ACADEMIC_CSS}\n</style>\n"
        f"</head>\n<body>\n{body_html}\n</body>\n</html>\n"
    )
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(full_html, encoding="utf-8")

    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Chrome headless PDF build failed (rc={res.returncode}): {res.stderr}")

    # Render every page at 150 DPI for mandatory visual QA
    if PAGES_DIR.exists():
        for old in PAGES_DIR.glob("page_*.png"):
            old.unlink()
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(PDF_PATH))
    n_pages = len(doc)
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150)
        pix.save(str(PAGES_DIR / f"page_{i:02d}.png"))
    doc.close()
    print(f"Built {PDF_PATH.name} ({n_pages} pages, {PDF_PATH.stat().st_size:,} bytes); rendered 150-DPI PNGs to .cache/pdf_pages/")
    return n_pages


if __name__ == "__main__":
    build_pdf()
