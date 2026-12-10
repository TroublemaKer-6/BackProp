project = "BackProp"
author = ""
copyright = "BackProp; each paper belongs to its authors"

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
html_title = "BackProp – Step-by-Step Notes on Whatever I'm Learning"
html_static_path = ["_static"]

html_css_files = ["custom.css"]
html_js_files = ["nav-toggle.js", "footnote-preview.js"]

html_logo = "_static/logo.png"
html_theme_options = {"sidebar_hide_name": True}
