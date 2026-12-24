"""Generate GitHub indexes or search lessons from a checkout, using the standard library."""
import argparse
import ast
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
COLAB = "https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/"
ALIASES = {
    "water":"h2o", "ammonia":"nh3", "nitrogen":"n2", "oxygen":"o2",
    "carbon dioxide":"co2", "carbon monoxide":"co", "methane":"ch4",
    "hydrogen fluoride":"hf", "propylene oxide":"methyloxirane",
    "ethene":"ethylene", "h2co":"formaldehyde", "fluoride":"f−",
}


def normalize(value):
    return unicodedata.normalize("NFKC",value).casefold().replace("−","-").strip()


THEORY = [
    "1-which-space-does-each-index-live-in", "4-from-a-field-to-an-interaction",
    "5-which-derivative-requires-orbital-response", "from-a-cartesian-force-constant-to-a-spectral-area",
    "which-two-magnetic-perturbations-are-being-differentiated",
    "how-does-an-oscillating-field-change-the-response", "what-makes-an-atomic-charge-well-defined",
    "electronic-transitions-and-vibronic-structure", "thermochemistry-and-environment",
    "which-derivative-does-the-density-represent",
]


def systems(row):
    for mol,states in zip(row["molecules"].split(", "),row["states"].split("; "),strict=True):
        for pair in states.split():
            q,mult = map(int,pair.split("/"))
            if mult<1:
                raise ValueError("Expected positive multiplicity")
            yield mol,q,mult


def matches(row,query="",molecule="",method="",level="",charge=None,multiplicity=None):
    name = normalize(molecule)
    name = normalize(ALIASES.get(name,name))
    return (any((not name or name==normalize(mol))
                and (charge is None or charge==q)
                and (multiplicity is None or multiplicity==mult) for mol,q,mult in systems(row))
            and (not method or normalize(method) in map(normalize,row["methods"].split(", ")))
            and (not level or normalize(level)==normalize(row["background"]))
            and normalize(query) in normalize(" ".join(row.values())))


def records():
    with (ROOT/"data/chapters.csv").open(encoding="utf-8") as f:
        tags = list(csv.DictReader(f))
    if [row["number"] for row in tags]!=[f"{i:02d}" for i in range(1,61)]:
        raise ValueError("Keep one ordered metadata record per chapter")
    chapters = {}
    for path in (ROOT/"chapters").glob("*/[0-9][0-9]-*.md"):
        key = path.name[:2]
        if key in chapters:
            raise ValueError(f"Ambiguous chapter {key}")
        chapters[key] = path
    for row in tags:
        path = chapters[row["number"]]
        row["title"] = path.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ")
        row["path"] = path.relative_to(ROOT).as_posix()
        row["book"] = f"notebooks/{path.stem}.ipynb"
        cells = json.loads((ROOT/row["book"]).read_text(encoding="utf-8"))["cells"]
        first = "".join(cells[0]["source"])
        prereq = re.findall(r"/chapters/[^/]+/(\d\d)-",first.split("**Background**")[-1].split("\n\n")[0])
        if any(n>=row["number"] for n in prereq):
            raise ValueError("Prerequisite order changed for "+row["number"])
        row["prerequisites"] = " ".join(prereq)
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"]=="code")
        row["functions"] = " ".join(n.name for n in ast.parse(code).body
                                     if isinstance(n,ast.FunctionDef))
    return tags


def links(rows,numbers,prefix=""):
    return " · ".join(f"[{i}]({prefix}{rows[int(i)-1]['path']})" for i in numbers) or "Start"


def index(rows):
    lines = ["""# Find a molecular property

[Home](README.md) · [Learning routes](LEARNING.md) · [Conventions](CONVENTIONS.md) · [Python functions](src/molprops/README.md) · [Evidence](VALIDATION.md)

Search this page for a property or jump to [molecules](#molecules) and [methods](#methods). Each title opens the full calculation. The last column opens a runnable copy. For exact filters use the [command-line search](data/README.md).

**Background** describes the main skill used in a lesson. Frames covers axes and units, Matrices covers array algebra, Response uses derivatives and Specialist adds methods such as coupled cluster. The linked prerequisite numbers come from the notebooks.

## Properties

| Read | Quantity | Main systems | Background and prerequisites | Run |
|:---|:---|:---|:---|:---|"""]
    for r in rows:
        prior = links(rows,r["prerequisites"].split())
        lines.append(f"| [{r['title']}]({r['path']}) | {r['observable']} | {r['molecules']} | "
                     f"{r['background']} · {prior} | [Colab]({COLAB+r['book']}) |")
    lines.extend(["","## Checks and theory","",
                  "One teaching check per chapter. A = identity or numerical limit, D = derivative, L = library comparison, I = independent implementation of the indicated step, E = empirical data or evaluation. See [scope and sources](data/README.md). Each system carries charge/multiplicity in the order shown above.","",
                  "| Chapter | Charge/multiplicity | Evidence | What to reproduce |",
                  "|:---|:---|:---|:---|"])
    for r in rows:
        anchor = THEORY[(int(r['number'])-1)//6]
        states = ", ".join(f"{m} {q}/{s}" for m,q,s in systems(r))
        lines.append(f"| [{r['number']}]({r['path']}) · [Theory](THEORY.md#{anchor}) | {states} | {r['evidence']} | {r['check']} |")
    for field in ("molecules","methods"):
        lookup = defaultdict(list)
        for row in rows:
            for key in row[field].split(", "):
                lookup[key].append(row["number"])
        lines.extend(["",f"## {field.title()}","","| Topic | Chapters |","|:---|:---|"])
        lines.extend(f"| {key} | {links(rows,lookup[key])} |" for key in sorted(lookup,key=normalize))
    return "\n".join(lines)+"\n"


def module_index(rows):
    lines = ["""# Python functions by subject

[Home](../../README.md) · [Property index](../../INDEX.md) · [Examples](../../examples) · [Conventions](../../CONVENTIONS.md)

Both `from molprops import density` and `from molprops.core import density` resolve to the same function as `from molprops.foundations import density`. Existing scripts can keep their imports. Each chapter carries its own copy for Colab. Tests compare the executable definitions.

Search by function name below. Follow the source link for the numerical implementation and the chapter numbers for its derivation. Use the [installation instructions](../../README.md#run-locally) before running electronic calculations."""]
    for file in sorted((ROOT/"src/molprops").glob("*.py")):
        if file.stem in ("__init__","core"):
            continue
        module = ast.parse(file.read_text())
        lines.extend(["",f"## [{file.stem}]({file.name})","",ast.get_docstring(module),"",
                      "| Function | Standalone chapters |","|:---|:---|"])
        for node in module.body:
            if isinstance(node,ast.FunctionDef):
                numbers = [r["number"] for r in rows if node.name in r["functions"].split()]
                if not numbers:
                    raise ValueError("No standalone copy of "+node.name)
                lines.append(f"| [{node.name}]({file.name}#L{node.lineno}) | {links(rows,numbers,'../../')} |")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query",nargs="?",default="")
    for name in ("molecule","method","level"):
        parser.add_argument("--"+name,default="")
    for name in ("charge","multiplicity"):
        parser.add_argument("--"+name,type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = parser.parse_args()
    rows = records()
    if args.build or args.check:
        for file,render in [("INDEX.md",index),("src/molprops/README.md",module_index)]:
            path = ROOT/file
            output = render(rows)
            if args.build:
                path.write_text(output,encoding="utf-8")
            elif path.read_text(encoding="utf-8")!=output:
                raise SystemExit("Run python tools/catalog.py --build to refresh "+file)
        print("Verified 60 chapter records and shared function links")
        return
    hits = [r for r in rows if matches(r,args.query,args.molecule,args.method,args.level,args.charge,args.multiplicity)]
    if not hits:
        raise SystemExit("No match. See INDEX.md for method and molecule terms.")
    for r in hits:
        print(f"{r['title']}   |   {r['molecules']}   |   {r['methods']}")
        print(" ",r["observable"],r["states"],"\n ",r["check"],"\n ",r["path"],"\n ",COLAB+r["book"])


if __name__=="__main__":
    main()
