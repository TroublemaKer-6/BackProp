project = "Paper Notes"
author = ""
copyright = "paper notes; each paper belongs to its authors"

extensions = [
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
    "sphinx_design",
]

exclude_patterns = ["**/*.pdf", "**/.DS_Store"]

numfig = True
math_numfig = True
math_eqref_format = "Eq. {number}"
nitpicky = True

html_theme = "furo"
html_title = "Paper Notes"
html_static_path = ["_static"]

html_css_files = ["custom.css"]
html_js_files = ["nav-toggle.js", "footnote-preview.js"]
