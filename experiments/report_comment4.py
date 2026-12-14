"""The three offline results Reviewer 4 asked for, printed in one run.

  1. the margin between the two fold rules at every tolerance from 1e-3 to 1e-9
  2. the defective rule's error under every input family, against the tolerance
  3. the gate's verdict on the bundle that actually shipped -- one line

(1) and (2) are read from the measurement runs; (3) is executed live, because a verdict
quoted from a file is not a verdict. Nothing here touches the robot, the external drive or
the network.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from measure_gate_sensitivity import load_layers  # noqa: E402

OUT = WORK
TOL = 1e-5
RULE = "llm/layers/attn/attn_vec_einsum_1"
BAR = "=" * 78


def section_1(sweep):
    print(BAR)
    print("1.  tolerance sweep -- margin between the two fold rules")
    print(BAR)
    der, ordi = sweep["worst_derived"], sweep["best_case_ordinary"]
    print(f"    derived (correct)   {der:.4e}      <- float32 round-off floor")
    print(f"    ordinary (defect)   {ordi:.4e}      <- the defect")
    print(f"    separation          {ordi / der:.3e}\n")
    print(f"    {'tol':>8}  {'derived':>9} {'ordinary':>9}   {'margin below':>13} {'margin above':>14}")
    for r in sweep["table"]:
        print(f"    {r['tol']:>8.0e}  {'accept' if r['derived_passes'] else 'REFUSE':>9} "
              f"{'accept' if r['ordinary_passes'] else 'refuse':>9}   "
              f"{r['derived_headroom']:>12.1f}x {r['ordinary_exceeds_by']:>13.3g}x")
    usable = [r["tol"] for r in sweep["table"] if r["derived_passes"] and not r["ordinary_passes"]]
    print(f"\n    verdict unchanged for every tolerance in "
          f"[{min(usable):.0e}, {max(usable):.0e}]; below the round-off floor a CORRECT "
          f"conversion is refused.")


def section_2(probes, tail, real):
    print(f"\n{BAR}")
    print("2.  input sensitivity -- the defective rule's error, against the tolerance")
    print(BAR)
    print(f"    {'input':<24} {'n':>6} {'min':>9} {'median':>9} {'max':>9}  {'min / tol':>11}")
    rows = []
    if real:
        rows.append(("REAL ACTIVATIONS", real["n"], real["ordinary_min"],
                     real["ordinary_med"], real["ordinary_max"]))
    pretty = {"normal": "standard normal", "uniform": "uniform", "heavy_tail": "Cauchy",
              "sparse_1pct": "sparse (1% nonzero)", "one_head": "one head only",
              "big_scale": "normal x 1e4", "small_scale": "normal x 1e-4"}
    for k, v in probes.items():
        rows.append((pretty.get(k, k), v["n"], v["ordinary_min"], v["ordinary_med"],
                     v["ordinary_max"]))
    rows.append((f"{tail['n']:,} normal draws", tail["n"], tail["min"], tail["median"],
                 tail["max"]))
    for name, n, lo, md, hi in rows:
        print(f"    {name:<24} {n:>6} {lo:>9.4f} {md:>9.4f} {hi:>9.4f}  {lo / TOL:>10.2e}x")
    worst = min(r[2] for r in rows)
    print(f"\n    the defect never falls below {worst:.4f} under any input tested "
          f"= {worst / TOL:.1e} times the tolerance.")
    if real:
        print(f"    real activations are the TIGHTEST case (spread "
              f"{(real['ordinary_max'] - real['ordinary_min']) * 100:.1f}%), with median "
              f"{real['ordinary_med']:.4f} against the algebraic 1-1/N = 0.875.")


def section_3():
    print(f"\n{BAR}")
    print("3.  the bundle that shipped, run through the gate -- live")
    print(BAR)
    conv = importlib.import_module("convert_jax_to_pytorch_lora_merged")
    layers, depth = load_layers()
    params = {f"{RULE}/w": np.stack([L["w"] for L in layers]),
              f"{RULE}/lora_a": np.stack([L["a"] for L in layers]),
              f"{RULE}/lora_b": np.stack([L["b"] for L in layers])}

    def ordinary_fold(eqn, A, B, scaling=1.0, axes=(-2, -1)):
        """The pre-fix rule: pair each head's A with its own B."""
        return scaling * np.einsum("...NHL,...NLD->...NHD", A, B)

    original = conv.fold_delta
    try:
        conv.fold_delta = ordinary_fold
        conv.assert_merge_parity(params, scaling=1.0, tol=TOL)
        line = "NOT BLOCKED -- unexpected"
    except RuntimeError as exc:
        err = re.search(r"rel error\s+([0-9.eE+-]+)", str(exc))
        line = (f"BLOCKED -- CONVERSION ABORTED, rel error {err.group(1)} "
                f"(tolerance {TOL:.0e}), operator {RULE}, orphan ['N'], {depth} layers")
    finally:
        conv.fold_delta = original
    print(f"\n    {line}\n")
    return line


def main():
    d = json.loads((OUT / "xarm6_gate_sensitivity.json").read_text())
    real_path = OUT / "xarm6_real_activations.json"
    real = json.loads(real_path.read_text()) if real_path.exists() else None

    section_1(d["sweep"])
    section_2(d["random_probes"], d["left_tail"], real)
    line = section_3()

    print(BAR)
    print("all three results are offline: local bundles and the local corpus only.")
    print(BAR)
    (OUT / "comment4_result.txt").write_text(line + "\n")


if __name__ == "__main__":
    main()
