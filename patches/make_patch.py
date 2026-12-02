"""make_patch.py TARGET PATCHOUT ANCHOR INSERT

Writes a valid unified diff (correct @@ -a,b +c,d @@ headers) that either:
  * inserts the contents of INSERT *before* the first line of TARGET
    containing ANCHOR (if ANCHOR != "-" and present), or
  * appends INSERT to the end of TARGET (ANCHOR == "-" or not found).

TARGET must be readable; PATCHOUT will be written; ANCHOR "-" means EOF.
"""
import difflib, pathlib, sys

target, patchout, anchor, insert = sys.argv[1:5]

tgt = pathlib.Path(target).read_text()
if not tgt.endswith("\n") and tgt:
    tgt += "\n"
tgt_lines = tgt.splitlines(keepends=True)

ins = pathlib.Path(insert).read_text()
if not ins.endswith("\n"):
    ins += "\n"
ins_lines = ins.splitlines(keepends=True)

if anchor != "-":
    hit = [i for i, l in enumerate(tgt_lines) if anchor in l]
    if hit:
        idx = hit[0]
        new_lines = tgt_lines[:idx] + ins_lines + ["\n"] + tgt_lines[idx:]
    else:
        new_lines = tgt_lines + ["\n"] + ins_lines
else:
    new_lines = tgt_lines + ["\n"] + ins_lines

diff = list(difflib.unified_diff(tgt_lines, new_lines,
                                 fromfile=f"a/{target}", tofile=f"b/{target}"))
pathlib.Path(patchout).write_text("".join(diff))
print(f"wrote {patchout}: {len(diff)} diff lines")
