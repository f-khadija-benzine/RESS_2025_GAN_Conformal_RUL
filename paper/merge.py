"""Inline sections/*.tex into a single RESS_article_full.tex."""
import re, pathlib
root = pathlib.Path(__file__).parent
src = (root / "main.tex").read_text()
def inline(m):
    return (root / (m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))).read_text()
(root / "RESS_article_full.tex").write_text(re.sub(r"\\input\{(sections/[^}]+)\}", inline, src))
