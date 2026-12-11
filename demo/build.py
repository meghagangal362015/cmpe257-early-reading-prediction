"""Build the single-file demo (reports/Demo.html) from the source in demo/.

demo/index.html runs as is in a browser. This script inlines its stylesheets
and scripts so the whole demo is one file that can be opened or shared alone.

    python demo/build.py            # writes reports/Demo.html
    python demo/build.py --check    # exits 1 if reports/Demo.html is out of date
"""
import re
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parent
OUT = DEMO.parent / "reports" / "Demo.html"

TAG = re.compile(r'<link rel="stylesheet" href="(css/[^"]+)">|<script src="(js/[^"]+)"></script>')


def inline(match):
    css, js = match.groups()
    if css:
        return "<style>" + (DEMO / css).read_text(encoding="utf-8") + "</style>"
    return "<script>" + (DEMO / js).read_text(encoding="utf-8") + "</script>"


def build():
    return TAG.sub(inline, (DEMO / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    html = build()
    if "--check" in sys.argv:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != html:
            sys.exit(f"{OUT} is out of date: run python demo/build.py")
        print(f"{OUT} is up to date")
    else:
        OUT.write_text(html, encoding="utf-8")
        print(f"wrote {OUT}")
