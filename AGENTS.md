# Notes for agents (and people) working on this repository

Start with [docs/ROADMAP.md](docs/ROADMAP.md): it lists what is missing, in priority order.
The explanation of the whole project is the site in `docs/` (open `docs/index.html`).

## Rules
- Core physics from scratch in numpy/scipy. HCIPy, AOtools and the like only inside tests.
- SI units, stated in docstrings. Arrays are `[row = y, column = x]`.
- Every physics claim is tested against theory. If they disagree, fix the code.
- Report what is measured, including where a method loses.
- Do not commit data (`data/`, `*.npz`, `*.fits`, `*.pt`).
- No force-push or rewriting of pushed history.

## Commands
    pip install -r requirements.txt -e .
    python -m pytest -q        # about 11 minutes
    ruff check .
    python tools/guide/build.py          # after changing any annotated source file
    python -m http.server -d docs 8000   # preview the site

## The site
`tools/guide/annotations/` holds one note file per source file. `tools/guide/build.py` turns them
into `docs/assets/source-data.js`; `--check` runs in CI and fails if it is out of date. When a
change alters behaviour, update the matching chapter page in `docs/` too.
