#!/usr/bin/env python
"""Build a flat LaTeX submission folder (Editorial Manager drops sub-folders).

    python scripts/build_submission.py --out submission

* inlines paper/tables/macros.tex and every \\inputtable{...}
* copies each figure used by \\inputfig{...} to the folder root as fig_<name>.pdf
* removes the review-only \\RES machinery (the author-contribution prefix included),
  so the output contains no red placeholder text
* copies the response letter (it has no file dependencies)
The official Springer Nature class (sn-jnl.cls) is NOT included: add it from the
Springer Nature LaTeX template package before compiling (see README in the output).
"""
import argparse
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(ROOT, "submission"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

src = open(os.path.join(PAPER, "sn-article-revised.tex"), encoding="utf-8").read()


def read(rel):
    return open(os.path.join(PAPER, rel), encoding="utf-8").read().strip()


# 1. drop the review-only helpers and their stand-ins
lines = []
for ln in src.splitlines():
    if re.match(r"\s*\\providecommand\{\\R[A-Za-z]+\}\{\\RES", ln):
        continue
    if ln.lstrip().startswith(("\\newif\\iffinal", "\\newcommand{\\RES}", "\\newcommand{\\inputtable}",
                               "\\newcommand{\\inputfig}", "%% \\RES{", "%% Set \\finalfalse")):
        continue
    lines.append(ln)
src = "\n".join(lines) + "\n"
src = src.replace(r"\RES{[Authors to confirm:]} ", "")

# 2. replace the generated result macros by their literal values (cleaner for production)
macros = dict(re.findall(r"\\newcommand\{\\(R[A-Za-z]+)\}\{([^}]*)\}", read("tables/macros.tex")))
src = src.replace(r"\IfFileExists{tables/macros.tex}{\input{tables/macros.tex}}{}", "")
for k in sorted(macros, key=len, reverse=True):
    src = re.sub(r"\\" + k + r"(?![A-Za-z])(\\ )?", lambda m, v=macros[k]: v + (" " if m.group(1) else ""), src)

# 3. inline tables
def _table(m):
    return "%% table " + m.group(1) + "\n" + read(f"tables/{m.group(1)}.tex")


src = re.sub(r"\\inputtable\{([^}]+)\}", _table, src)

# 4. figures to the root
used = []


def _fig(m):
    name, width = m.group(1), m.group(2)
    shutil.copy(os.path.join(PAPER, "figures", name + ".pdf"), os.path.join(a.out, f"fig_{name}.pdf"))
    used.append(name)
    return rf"\includegraphics[width={width}]{{fig_{name}.pdf}}"


src = re.sub(r"\\inputfig\{([^}]+)\}\{([^}]+)\}", _fig, src)

left = re.findall(r"\\RES\{|\\inputtable|\\inputfig|\\R[A-Z][A-Za-z]+(?![A-Za-z])", src)
if left:
    raise SystemExit(f"unresolved markers: {sorted(set(left))}")

open(os.path.join(a.out, "sn-article.tex"), "w", encoding="utf-8").write(src)
shutil.copy(os.path.join(PAPER, "response_to_reviewers.tex"), a.out)
print(f"wrote {a.out}: sn-article.tex, response_to_reviewers.tex, {len(used)} figures")
