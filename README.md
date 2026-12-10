# Paper Notes

Walkthroughs of papers I've read, built as a Sphinx site (reStructuredText, Furo theme) and deployed to GitHub Pages.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```
uv sync
make live
```

`make live` serves the site at http://127.0.0.1:8000 and reloads on save.

## Add a paper

```
uv run scripts/new_paper.py transformers attention-is-all-you-need \
    --title "Attention Is All You Need" --authors "Vaswani et al." \
    --year 2017 --url https://arxiv.org/abs/1706.03762
```

This creates `source/papers/<topic>/<slug>/` with:

- `index.rst`: the walkthrough, with explanations placed at the step they belong to
- `figures/`: images for that paper

Topics and slugs are lowercase with hyphens. Indexes pick up new papers automatically.

## Commands

| Command | What it does |
| --- | --- |
| `make html` | Build to `build/html` |
| `make strict` | Build and fail on any warning |
| `make live` | Local preview with reload |
| `make clean` | Remove `build/` |

Run `make strict` before pushing.

## Deploy

Pushing to `main` builds the site and publishes it to GitHub Pages via `.github/workflows/pages.yml`.

## Notes

- Paper PDFs are not committed; link to the paper instead.
- Figures taken from a paper need attribution.
