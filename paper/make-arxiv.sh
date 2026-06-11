#!/usr/bin/env bash
# Build the arXiv source-submission zip for the RIGEL paper.
# arXiv compiles from source (AutoTeX: pdflatex -> bibtex -> pdflatex x2), so the package contains the
# .tex source, the processed bibliography (.bbl, in case bibtex is not re-run), the .bib, and only the
# figures the .tex includes. No PDF, no .aux/.log/.blg. Uses only standard CTAN packages (no custom .sty).
set -euo pipefail
cd "$(dirname "$0")"

# refresh the .bbl from references.bib (tectonic runs bibtex internally and -k keeps intermediates)
tectonic -k main.tex >/dev/null 2>&1

OUT="rigel-arxiv.zip"
STAGE="$(mktemp -d)"
cp main.tex references.bib main.bbl "$STAGE"/
mkdir -p "$STAGE/figures"
grep -oE 'includegraphics\[[^]]*\]\{[^}]+\}' main.tex | sed -E 's/.*\{([^}]+)\}/\1/' | sort -u | while read -r f; do
  cp "figures/$f" "$STAGE/figures/$f"
done

rm -f "$OUT"
( cd "$STAGE" && zip -rq "$OLDPWD/$OUT" main.tex references.bib main.bbl figures )
rm -rf "$STAGE"
echo "built $OUT"
unzip -l "$OUT"
