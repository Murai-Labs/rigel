# RIGEL — paper

arXiv preprint of the RIGEL findings: the Metal 4.1 tensor-path characterization on Apple M4 Max and the
fused-kernel result. Single-column `article` format, by Murai Labs.

## Build
```bash
tectonic main.tex        # single binary; fetches packages on first run -> main.pdf
# or, with a full TeX Live:  pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Figures
Figures in `figures/` are copied from the committed `../runs/*/` run directories; each one regenerates
from its committed CSV via `make reproduce` at the repository root.

## References
All 13 references in `references.bib` are web-verified (title, authors, year, venue). Related work is
grouped by methodology: GPU microarchitecture reverse-engineering (Jia, Volta/Turing), tensor-core
characterization (Sun TPDS, Markidis), Apple-Silicon characterization (Feng, Hübner), low-precision
formats (OCP FP8/MX), and kernel generation/fusion (Triton, FlashAttention 1/2/3).

## arXiv source package
`./make-arxiv.sh` builds `rigel-arxiv.zip` — the arXiv source-submission package (`main.tex` +
`references.bib` + the frozen `main.bbl` + the referenced figures; no PDF or build artifacts, and only
standard CTAN packages so arXiv's AutoTeX compiles it as-is). `arxiv-abstract.txt` is the plain-ASCII
abstract for arXiv's metadata form field (the typeset abstract's `×`, `≥`, and en-dashes spelled out,
since the form rejects Unicode math).
