#!/usr/bin/env bash
# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
#
# Build the learner PDFs in modules/mlfpNN/readings/ from their sources:
#   deck.pdf      from deck.html         (one page per slide)
#   textbook.pdf  from textbook.md
#   notes.pdf     from speaker-notes.md
#
# Usage:
#   scripts/generate-pdfs-v2.sh                       # all modules, all kinds
#   scripts/generate-pdfs-v2.sh mlfp01 mlfp04         # two modules, all kinds
#   scripts/generate-pdfs-v2.sh mlfp01 deck notes     # one module, two kinds
#   OUT=/tmp/new scripts/generate-pdfs-v2.sh deck     # write to /tmp/new/mlfpNN/ instead
#
# Needs pandoc, uv and Chrome, and the internet: the pages load their fonts,
# KaTeX and reveal.js from the web. Set CHROME to use another browser.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

modules=() kinds=()
for arg in "$@"; do
  case "$arg" in
    mlfp0[1-6]) modules+=("$arg") ;;
    deck|textbook|notes) kinds+=("$arg") ;;
    *) echo "Unknown argument: $arg (use mlfp01 to mlfp06, deck, textbook, notes)" >&2; exit 2 ;;
  esac
done
[ ${#modules[@]} -gt 0 ] || modules=(mlfp01 mlfp02 mlfp03 mlfp04 mlfp05 mlfp06)
[ ${#kinds[@]} -gt 0 ] || kinds=(deck textbook notes)

if [ -z "${CHROME:-}" ]; then
  for c in google-chrome chromium "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"; do
    if CHROME="$(command -v "$c")"; then break; fi
  done
fi
[ -n "${CHROME:-}" ] || { echo "Chrome not found. Set CHROME to its path." >&2; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# print_page PAGE OUT: PAGE is an HTML file; the PDF replaces OUT only on success.
print_page() {
  uv run --quiet --no-project --python 3.13 --with playwright==1.66.1 --with pikepdf==10.19.0 \
    "$ROOT/scripts/print_pdf.py" "$CHROME" "$1" "$TMP/out.pdf"
  mv "$TMP/out.pdf" "$2"
  echo "  $(du -h "$2" | cut -f1)  ${2#"$ROOT"/}"
}

# print_markdown SOURCE OUT TITLE TOC_DEPTH
# Superscripts, subscripts and citations are off: the texts use ^, ~ and @ as
# plain characters, and LaTeX for formulas.
print_markdown() {
  pandoc "$1" --output "$TMP/page.html" --standalone --toc --toc-depth="$4" \
    --from markdown-superscript-subscript-citations-example_lists \
    --lua-filter "$ROOT/scripts/pdf-style/print.lua" \
    --katex=https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/ \
    --css "file://$ROOT/scripts/pdf-style/print.css" \
    --metadata title="$3" --metadata lang=en-GB
  print_page "$TMP/page.html" "$2"
}

for m in "${modules[@]}"; do
  src="$ROOT/modules/$m"
  out="${OUT:+$OUT/$m}"
  out="${out:-$src/readings}"
  mkdir -p "$out"
  for kind in "${kinds[@]}"; do
    echo "$m $kind"
    case "$kind" in
      deck)     print_page "$src/deck.html" "$out/deck.pdf" ;;
      textbook) print_markdown "$src/textbook.md" "$out/textbook.pdf" "MLFP Module ${m#mlfp0}: Textbook" 3 ;;
      notes)    print_markdown "$src/speaker-notes.md" "$out/notes.pdf" "MLFP Module ${m#mlfp0}: Speaker Notes" 2 ;;
    esac
  done
done
