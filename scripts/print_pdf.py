# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Print one HTML page to PDF: print_pdf.py CHROME PAGE.html OUT.pdf

A reveal.js deck is printed through its print view, one page per slide. The
script waits for fonts, pictures and formulas, and stops with an error if a
file does not load or a formula does not render, so that a half-loaded page
never becomes a PDF. Called by generate-pdfs-v2.sh.
"""

import sys
from pathlib import Path

import pikepdf
from playwright.sync_api import sync_playwright

FAULTS = """() => {
  const all = s => [...document.querySelectorAll(s)];
  const bad = all('.katex-error').map(e => 'formula: ' + e.textContent);
  bad.push(...all('.math').filter(e => !e.querySelector('.katex'))
    .map(e => 'formula not rendered: ' + e.textContent));
  bad.push(...all('img').filter(i => !i.naturalWidth).map(i => 'picture: ' + i.src));
  bad.push(...all('.katex [style*="cc0000"]').map(e => 'unknown command: ' + e.textContent));
  const slides = all('.slides section').length, pages = all('.pdf-page').length;
  if (slides !== pages) bad.push(`${slides} slides on ${pages} pages`);
  return bad;
}"""

chrome, page_file, out = sys.argv[1:4]
url = Path(page_file).resolve().as_uri()
is_deck = Path(page_file).name == "deck.html"
faults: list[str] = []

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    page.on("requestfailed", lambda r: faults.append(f"not loaded: {r.url}"))
    page.on(
        "response",
        lambda r: r.status >= 400 and faults.append(f"{r.status}: {r.url}"),
    )
    page.goto(url + ("?print-pdf" if is_deck else ""), wait_until="networkidle")
    if is_deck:
        page.wait_for_function("document.querySelector('.pdf-page') !== null")
    # Nobody can open a closed box in a PDF.
    page.evaluate("() => document.querySelectorAll('details').forEach(d => { d.open = true; })")
    page.evaluate("() => document.fonts.ready.then(() => true)")
    page.wait_for_timeout(2000)  # last layout after fonts and formulas
    faults += page.evaluate(FAULTS)
    if not faults:
        page.pdf(
            path=out,
            prefer_css_page_size=True,
            print_background=True,
            outline=True,
            tagged=True,
        )
    browser.close()

if faults:
    sys.exit("\n".join(faults))

# Pack the objects: this halves the file without changing a page.
with pikepdf.open(out, allow_overwriting_input=True) as pdf:
    pdf.save(out, object_stream_mode=pikepdf.ObjectStreamMode.generate)
