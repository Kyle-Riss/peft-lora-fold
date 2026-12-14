"""S3 -- compare the numbers printed in a document against numbers_ledger.json.

    uv run python experiments/check_ledger.py [--all] <doc> [<doc> ...]

With no document argument it checks the working documents in $PLF_WORK as a
stand-in; the real manuscript path has not been supplied yet.

A first version compared every printed number against every ledger value and produced 283
findings, almost all of them per-layer values sitting near the ledger's layer maximum.
That is noise, not a check. This version attributes a number to a ledger entry only when
the surrounding text names it, which is what makes a finding actionable:

  attribution   the printed number must appear within a window of the lines that carry
                at least one distinctive keyword from the entry id (e.g. `ordinary`,
                `preserved`, `worst`), and the entry's statistic word (`worst`, `median`,
                `min`, `max`, `mean`) must be present too when the id names one.

Findings:
  STALE     attributed to an entry, but does not equal that entry's value at the printed
            precision. This is the one that catches a number that moved after the text
            was written.
  FLAGGED   attributed to an entry whose status is `mislabelled` or `pending`.
  UNKNOWN   four or more significant digits and matches no ledger value at all -- either
            the ledger is missing an entry or the number has no provenance.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import json
import re
import sys
from pathlib import Path

ROOT = WORK


def _resolve(rel: str) -> Path:
    """A path as given (absolute, or relative to the current directory), else under $PLF_WORK."""
    p = Path(rel)
    return p if p.is_absolute() or p.exists() else ROOT / rel
DEFAULT_DOCS = ["TEST_RECORD_20261109.md", "SURVEY_LOWERINGS_20261109.md",
                "THEOREM1_GENERALIZATION.md", "paper_new_sections.md",
                "server_out/adapter_drop_dynamic.md", "server_out/gate_comparison.md",
                "server_out/provenance_table3.md"]

NUM = re.compile(r"(?<![\w.])(\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
# strict mode tags exact values, including integers and comma-grouped ones, so it needs a
# wider pattern than the scan heuristic (which would otherwise match every year and count).
NUM_STRICT = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w.])")
STATWORDS = {"worst": ("worst", "최댓값", "max"), "median": ("median", "중앙"),
             "min": ("min", "최솟값"), "max": ("max", "최댓값"), "mean": ("mean", "평균"),
             "mean_xarm6": ("xarm6", "xarm")}
GENERIC = {"gate", "value", "real", "s4", "policy", "theorem1", "n16", "drop",
           "weight", "multiple", "verdict", "total", "per", "layer", "and", "the"}
WINDOW = 6


def keywords(eid: str) -> tuple[set[str], tuple[str, ...]]:
    parts = re.split(r"[._]", eid.lower())
    stat = ()
    for p in parts:
        if p in STATWORDS:
            stat = STATWORDS[p]
    kw = {p for p in parts if len(p) >= 3 and p not in GENERIC and p not in STATWORDS}
    return kw, stat


def prints_as(value: float, printed: str) -> bool:
    """Does `value`, rounded to the significant digits the document printed, equal it?

    Comparing formatted strings broke on ``{:,.3g}`` (391.2 prints as "391") and on
    comma grouping, so the comparison is numeric: round the ledger value to the printed
    number of significant digits and compare as floats.
    """
    try:
        x = float(printed.replace(",", ""))
        return float(f"{value:.{sig(printed)}g}") == x
    except Exception:
        return False


def sig(printed: str) -> int:
    s = printed.lower().replace(",", "").split("e")[0].replace(".", "").lstrip("0")
    return len(s.rstrip("0")) or 1


ANN = re.compile(r"\[\[ledger:([A-Za-z0-9_.=]+)\]\]")


def strict(docs, entries):
    """Verify only numbers the document tags with [[ledger:<id>]]. No guessing."""
    bad, ok, missing = [], 0, []
    for rel in docs:
        p = _resolve(rel)
        if not p.exists():
            missing.append((rel, 0, "-", f"document not found (looked in . and {ROOT})"))
            continue
        for ln, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            for m in ANN.finditer(line):
                eid = m.group(1)
                if eid not in entries:
                    missing.append((rel, ln, eid, "no such ledger entry"))
                    continue
                before = line[:m.start()]
                nums = NUM_STRICT.findall(before)
                if not nums:
                    missing.append((rel, ln, eid, "no number before the tag"))
                    continue
                printed = nums[-1]
                v = entries[eid]["value"]
                if isinstance(v, (int, float)) and prints_as(float(v), printed):
                    ok += 1
                else:
                    bad.append((rel, ln, eid, printed, v))
    print("STRICT -- annotated numbers only")
    print("-" * 96)
    for rel, ln, eid, printed, v in bad:
        print(f"  MISMATCH {rel}:{ln}  {eid}  printed {printed}  ledger {v}")
    for rel, ln, eid, why in missing:
        print(f"  BROKEN   {rel}:{ln}  {eid}  ({why})")
    print(f"  verified {ok}, mismatched {len(bad)}, broken {len(missing)}")
    if ok == 0 and not bad and not missing:
        # fail-closed: a document with no [[ledger:<id>]] tags verifies nothing, and
        # "mismatched 0" must never be mistaken for a pass. Point the checker at the
        # tagged file (paper_tables_from_ledger.md, or the annotated manuscript).
        print("  VACUOUS -- no [[ledger:<id>]] tag was found in any input. Nothing was")
        print("            checked. This is a failure, not a pass: give the checker the")
        print("            tagged document (e.g. paper_tables_from_ledger.md).")
        return 2
    return 1 if (bad or missing) else 0


def main(argv):
    show_all = "--all" in argv
    show_unknown = "--unknown" in argv
    docs = [a for a in argv if not a.startswith("--")] or (
        ["paper_tables_from_ledger.md"] if "--strict" in argv else DEFAULT_DOCS)
    led = json.loads(LEDGER.read_text())
    if "--strict" in argv:
        return strict(docs, led["entries"])
    entries = {k: v for k, v in led["entries"].items()
               if isinstance(v["value"], (int, float)) and not isinstance(v["value"], bool)}
    meta = {k: (float(v["value"]), v, *keywords(k)) for k, v in entries.items()}

    print(__doc__.split("Findings:")[0].strip())
    print(f"ledger: {len(led['entries'])} entries, {len(entries)} scalar values, "
          f"generated {led['generated_at']}")
    print()

    stale, flagged, unknown = [], [], []
    hit_ids: set[str] = set()
    for rel in docs:
        p = _resolve(rel)
        if not p.exists():
            print(f"  !! missing document: {p}")
            continue
        lines = p.read_text(errors="replace").splitlines()
        low = [l.lower() for l in lines]
        # Column alignment: a line naming >= 2 statistics has its k-th number owned by
        # its k-th statistic word. Without this, "min A median B worst C" makes A and B
        # look like stale copies of C.
        positional: dict[tuple[int, str], tuple[str, ...]] = {}
        for i, line in enumerate(lines):
            ll = line.lower()
            found = sorted(((ll.find(w), key) for key, ws in STATWORDS.items()
                            for w in ws if ll.find(w) >= 0), key=lambda t: t[0])
            seen_k, order = set(), []
            for _, key in found:
                if key not in seen_k:
                    seen_k.add(key); order.append(key)
            nums = NUM.findall(line)
            if len(order) >= 2 and len(nums) >= len(order):
                for j, key in enumerate(order):
                    positional[(i, nums[j])] = STATWORDS[key]
        for i, line in enumerate(lines):
            ctx = " ".join(low[max(0, i - WINDOW):i + 1])
            for printed in NUM.findall(line):
                try:
                    x = float(printed)
                except ValueError:
                    continue
                attributed, exact = None, False
                want = positional.get((i, printed))
                for eid, (v, m, kw, stat) in meta.items():
                    if kw and not any(k in ctx for k in kw):
                        continue
                    if want is not None:
                        # The line lists several statistics; only the one this column
                        # belongs to may claim this number.
                        if not stat or not any(w in stat for w in want):
                            continue
                    elif stat and not any(s in ctx for s in stat):
                        continue
                    if prints_as(v, printed):
                        attributed, exact = eid, True
                        break
                    if v != 0 and abs(x - v) / abs(v) < 0.05 and sig(printed) >= 3:
                        attributed = attributed or eid
                if attributed and exact:
                    hit_ids.add(attributed)
                    st = meta[attributed][1]["status"]
                    if st in ("mislabelled", "pending"):
                        flagged.append((rel, i + 1, printed, attributed, st))
                elif attributed:
                    v = meta[attributed][0]
                    stale.append((rel, i + 1, printed, attributed, v,
                                  meta[attributed][1]["normalization"]))
                elif (show_unknown and sig(printed) >= 4
                      and not any(prints_as(v, printed) for v, *_ in meta.values())):
                    unknown.append((rel, i + 1, printed))

    def dump(name, rows, fmt, limit=25):
        print(f"{name} ({len(rows)})")
        print("-" * 96)
        for r in (rows if show_all else rows[:limit]):
            print("  " + fmt(r))
        if not show_all and len(rows) > limit:
            print(f"  ... {len(rows) - limit} more (--all)")
        print()

    dump("STALE   -- attributed to a ledger entry, value disagrees", stale,
         lambda r: f"{r[0]}:{r[1]}  printed {r[2]:<12} {r[3]} = {r[4]:.6g}  [{r[5]}]")
    dump("FLAGGED -- quotes a mislabelled or pending entry", flagged,
         lambda r: f"{r[0]}:{r[1]}  printed {r[2]:<12} {r[3]}  status={r[4]}")
    if show_unknown:
        dump("UNKNOWN -- >=4 significant digits, no ledger value matches", unknown,
             lambda r: f"{r[0]}:{r[1]}  printed {r[2]}", limit=15)
    else:
        print("UNKNOWN -- suppressed; the ledger stores aggregates, not per-layer rows "
              "(pass --unknown to list them)\n")

    print(f"ledger entries actually quoted: {len(hit_ids)}/{len(entries)}")
    print(f"RESULT: {len(flagged)} flagged, {len(stale)} stale CANDIDATES.")
    print()
    print("  Scan mode cannot tell a per-|O| theory column from the measured column beside")
    print("  it, so STALE here is a triage list, not a verdict. The authoritative check is")
    print("  --strict, which verifies only numbers the document tags with [[ledger:<id>]].")
    print("  Manuscript tables should be generated by experiments/make_tables.py, which")
    print("  emits those tags, and then checked with --strict.")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
