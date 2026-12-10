#!/usr/bin/env python3
"""Scaffold a paper: source/papers/<topic>/<slug>/index.rst

Example:
    uv run scripts/new_paper.py transformers attention-is-all-you-need \
        --title "Attention Is All You Need" --authors "Vaswani et al." \
        --year 2017 --url https://arxiv.org/abs/1706.03762
"""
import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPERS = ROOT / "source" / "papers"
SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def heading(text: str, char: str = "=") -> str:
    return f"{text}\n{char * len(text)}\n"


TOPIC_INDEX = """{title}
.. toctree::
   :maxdepth: 1
   :glob:

   */index
"""

PAPER_INDEX = """{title}
:Authors: {authors}
:Year: {year}
:Link: {url}
:Read: {read}

TL;DR
-----

.. One paragraph: what the paper claims and why it matters.

Problem
-------

Key idea
--------

Method
------

Results
-------

Limitations and open questions
------------------------------
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("topic", help="topic folder, lowercase-with-hyphens")
    p.add_argument("slug", help="paper folder, lowercase-with-hyphens")
    p.add_argument("--title", required=True)
    p.add_argument("--authors", default="TODO")
    p.add_argument("--year", default="TODO")
    p.add_argument("--url", default="TODO")
    args = p.parse_args()

    for name in (args.topic, args.slug):
        if not SLUG.match(name):
            p.error(f"'{name}' must be lowercase letters, digits, and hyphens")

    topic_dir = PAPERS / args.topic
    paper_dir = topic_dir / args.slug
    if paper_dir.exists():
        print(f"error: {paper_dir.relative_to(ROOT)} already exists", file=sys.stderr)
        return 1

    paper_dir.mkdir(parents=True)
    topic_index = topic_dir / "index.rst"
    if not topic_index.exists():
        topic_title = args.topic.replace("-", " ").capitalize()
        topic_index.write_text(TOPIC_INDEX.format(title=heading(topic_title)))
        print(f"created {topic_index.relative_to(ROOT)}")

    (paper_dir / "index.rst").write_text(
        PAPER_INDEX.format(
            title=heading(args.title),
            authors=args.authors,
            year=args.year,
            url=args.url,
            read=date.today().isoformat(),
        )
    )
    (paper_dir / "figures").mkdir()
    print(f"created {paper_dir.relative_to(ROOT)}/index.rst, figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
