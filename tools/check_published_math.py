"""Compare TeX from local Markdown with the public GitHub rendering of a commit."""
import argparse
import html
import json
import re
import subprocess
from urllib.parse import quote
from urllib.request import urlopen

from check_math import ROOT, formulas


def rendered(page):
    # GitHub embeds the rendered Markdown as a JSON string in its file viewer.
    marker = '"richText":'
    if marker not in page:
        raise ValueError("GitHub did not supply rendered Markdown")
    text, _ = json.JSONDecoder().raw_decode(page.split(marker, 1)[1])
    if 'lang="math"' in text:
        raise ValueError("GitHub exposed an unrendered math code block")
    return [html.unescape(tex).strip("$").strip() for tex in
            re.findall(r"<math-renderer\b[^>]*>(.*?)</math-renderer>", text, re.S)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", nargs="+", type=str, help="Markdown paths relative to the repository")
    args = parser.parse_args()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for name in args.pages:
        path = (ROOT/name).resolve()
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix != ".md":
            parser.error("Only Markdown pages are supported")
        url = f"https://github.com/Dilawars9/molecular-properties/blob/{revision}/{quote(relative)}"
        expected = [tex.strip() for _,tex,_ in formulas(path.read_text(),relative)]
        with urlopen(url,timeout=30) as response:
            actual = rendered(response.read().decode())
        if actual != expected:
            raise SystemExit(f"Check {url} for missing or altered formulas "
                             f"({len(actual)} rendered, {len(expected)} expected)")
        print(relative, len(expected), "expressions matched")


if __name__ == "__main__":
    main()
