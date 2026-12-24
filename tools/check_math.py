"""Extract GitHub math for MathJax and reject Markdown-sensitive TeX."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
INLINE = re.compile(r"\$`([^`\n]+)`\$|\$([^$\n]+)\$")


def formulas(text, name):
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        where = f"{name}:{number}"
        if line.startswith("```"):
            if fence is None:
                fence = line[3:].strip()
                start, block = where, []
            elif line.strip() == "```":
                if fence == "math":
                    yield start, "\n".join(block), True
                fence = None
        elif fence is not None:
            if fence == "math":
                if line.endswith(r"\\") or "<" in line:
                    raise ValueError(f"{where} use protected TeX line breaks and inequalities")
                block.append(line)
        else:
            if "$" in INLINE.sub("", line):
                raise ValueError(f"{where} unpaired delimiter or unfenced display math")
            for m in INLINE.finditer(line):
                tex = m[1] or m[2]
                if m[2] and re.search(r"[\\_*<>]", tex):
                    raise ValueError(f"{where} protect TeX with inline code delimiters")
                if "&" in tex:
                    raise ValueError(f"{where} move aligned expressions into a math fence")
                if m.start() and (line[m.start()-1].isalnum() or line[m.start()-1]=="-"):
                    raise ValueError(f"{where} separate math from words, hyphens and HTML entities")
                yield where, tex, False
    if fence is not None:
        raise ValueError(f"{start} unclosed fence")


if __name__ == "__main__":
    files = sorted(ROOT.glob("*.md")) + sorted((ROOT/"chapters").rglob("*.md"))
    cases = [case for p in files for case in formulas(p.read_text(),p.relative_to(ROOT))]
    json.dump(cases,sys.stdout)
