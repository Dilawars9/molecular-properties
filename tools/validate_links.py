"""Offline consistency checks for relative Markdown links and Molecular Properties URLs."""
import re
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
site = "https://github.com/Dilawars9/molecular-properties"
colab = "https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/"
problems = []
count = 0


def validate(source, text):
    global count
    text = re.sub(r"^```.*?^```[ \t]*$", "", text, flags=re.M | re.S)
    # Inline code can contain link-like SMILES branches, for example N[C@@H](C)C(=O)O.
    text = re.sub(r"`[^`\n]*`", "", text)
    for address in re.findall(r"\]\(([^)\s]+)\)", text):
        relative = address
        base = source.parent
        for prefix in (site+"/blob/main/",site+"/tree/main/",colab,
                       "https://raw.githubusercontent.com/Dilawars9/molecular-properties/main/"):
            if address.startswith(prefix):
                relative = address[len(prefix):]
                base = root
                break
        if relative.startswith(site+"#"):
            relative = "README.md"+relative[len(site):]
            base = root
        parsed = urlsplit(relative)
        if parsed.scheme:
            continue
        count += 1
        target = (base / unquote(parsed.path)).resolve() if parsed.path else source
        if not target.exists():
            problems.append((source.name,address))
        elif parsed.fragment and target.suffix == ".md":
            heads = re.findall(r"^#+ (.+)$",target.read_text(),re.M)
            ids = {re.sub(r"[^\w\- ]","",h.lower()).replace(" ","-") for h in heads}
            if unquote(parsed.fragment) not in ids:
                problems.append((source.name,address))


for group in ["", "chapters","notebooks","src","benchmarks","research","molecules","examples","data","environments"]:
    for file in (root/group).glob("**/*.md" if group else "*.md"):
        validate(file,file.read_text())
guide = (root/"LEARNING.md").read_text()
for book in (root/"notebooks").rglob("*.ipynb"):
    if ".ipynb_checkpoints" in book.parts:
        continue
    body = "\n".join("".join(c["source"]) for c in json.loads(book.read_text())["cells"]
                     if c["cell_type"] == "markdown")
    validate(book,body)
    link = colab+book.relative_to(root).as_posix()
    if link not in guide or link not in body:
        problems.append((book.name,"missing Colab self-link or learning guide entry"))
if problems:
    raise SystemExit("\n".join(map(str,problems)))
print(f"Checked {count} repository links including chapter, figure and Colab targets")
