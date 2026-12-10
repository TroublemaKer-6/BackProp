# Paper Notes

Sphinx site of paper walkthroughs. reStructuredText, Furo theme, uv, GitHub Pages.

## Layout

- `source/papers/<topic>/<slug>/index.rst`: the walkthrough of one paper. One page holds everything; there is no separate explanations page.
- `source/papers/<topic>/<slug>/figures/`: images for that paper
- `source/papers/<topic>/index.rst`: topic page, lists its papers by glob
- `scripts/new_paper.py`: scaffolds the files above
- `build/`: output, not committed

## Add a paper

```
uv run scripts/new_paper.py <topic> <slug> --title "..." --authors "..." --year YYYY --url <link>
```

Topics and slugs: lowercase with hyphens. Check `source/papers/` for an existing topic before making a new one. Topic and paper indexes use glob toctrees, so no index needs editing.

## Writing rules

- All content is reStructuredText, not Markdown. Convert agent output: `**bold**`, ``` ``code`` ```, `:math:` for inline math, `.. math::` for display math, `.. code-block:: python` for code.
- Heading underlines must be at least as long as the heading text. Page title `=`, sections `-`, subsections `~`.
- Put each explanation inside the walkthrough, at the step it belongs to. A question that a reader would ask can open its paragraph in bold (`**Why ...?**`). Check a claim against the paper before adding it.
- A new extra page in a paper folder must be added to the hidden toctree in that paper's `index.rst`.
- Do not commit paper PDFs (`*.pdf` is ignored). Link to the paper instead. Use figures from a paper only with attribution.
- Run `make strict` after edits. It must pass with no warnings.

## Commands

- `make html`: build to `build/html`
- `make strict`: build, fail on warnings
- `make live`: local preview with reload at http://127.0.0.1:8000
