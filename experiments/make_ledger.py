"""S3 -- one ledger for every number the manuscript quotes.

Reproduce:
    cd <training repository>
    JAX_PLATFORMS=cpu uv run python experiments/make_ledger.py

Every entry records what it is, how it is defined, which of the four normalisation levels
it belongs to, which raw file it came from, which script produced that file, and when.
Nothing here is typed by hand: each value is read out of a raw JSON.

Normalisation levels, which must never be mixed in one table:
    weight             a property of the merged weight (e.g. `preserved`)
    operator-adapter   relative to the runtime ADAPTER output, base excluded -- the gate
    operator-output    relative to the whole layer output, base included
    policy             relative to the sampled action chunk

"worst" always means the maximum over layers (N=8: 18 expert layers) or blocks
(N=16: 5 SigLIP blocks). The gate multiple is worst / 1e-5.
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import datetime
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = WORK
OUT = ROOT / "numbers_ledger.json"
TOL = 1e-5
NOW = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

SCRIPTS = {
    "xarm6_audit_per_layer.json": "experiments/audit_community_merges.py",
    "xarm6_community_merge_audit.json": "experiments/audit_community_merges.py",
    "xarm6_theorem1_generalization.json": "experiments/theorem1_generalization.py",
    "xarm6_structure_norm_rank.json": "experiments/structure_norm_rank.py",
    "xarm6_n16_siglip_lora.json": "experiments/n16_siglip_lora.py",
    "server_out/adapter_drop_dynamic.json": "experiments/s1_adapter_drop_dynamic.py",
    "server_out/gate_comparison.json": "experiments/s4_gate_comparison.py",
    "flow_amp.json": "experiments/measure_flow_amplification.py",
    "server_out/flow_amp_with_dropped.json": "experiments/measure_flow_amplification.py",
    "flow_amp_e6.json": "experiments/measure_flow_amplification.py",
    "tier2_xarm6_grounded_v2.json": "experiments/measure_flow_amplification.py",
    "tier2_e6_v43_holdout.json": "experiments/measure_flow_amplification.py",
    "tier2_e6_v36_zscore.json": "experiments/measure_flow_amplification.py",
}

E: dict[str, dict] = {}


def add(eid, value, definition, normalization, source, *, status="confirmed", notes=""):
    assert normalization in ("weight", "operator-adapter", "operator-output", "policy", "count",
                             "none"), normalization
    src = source if isinstance(source, list) else [source]
    for s in src:
        assert s is None or (ROOT / s).exists() or status != "confirmed", f"missing raw file {s}"
    E[eid] = {
        "value": value, "definition": definition, "normalization": normalization,
        "source_file": src, "generating_script": sorted({SCRIPTS.get(s, "n/a") for s in src}),
        "generated_at": NOW, "status": status, "notes": notes,
    }


def load(rel):
    return json.loads((ROOT / rel).read_text())


# ───────────────────────────────────────── 18-layer dump: the authoritative probe

def from_18_layer_dump():
    d = load("xarm6_audit_per_layer.json")
    depth = d["depth"]
    order = [str(i) for i in range(depth)]
    rules = {k: np.array([d["per_layer"][i][k] for i in order])
             for k in d["per_layer"]["0"] if not k.startswith("_")}
    muts = {k: np.array([d["mutations_per_layer"][i][k] for i in order])
            for k in d["mutations_per_layer"]["0"]}
    src = "xarm6_audit_per_layer.json"

    for name, v in list(rules.items()) + list(muts.items()):
        slug = (name.lower().replace(" ", "_").replace("/", "_")
                .replace("(", "").replace(")", "").replace("-", "_"))
        add(f"gate.{slug}.worst", float(v.max()),
            "max over the 18 expert layers of ||merged(x) - runtime_adapter(x)||_F / "
            "||runtime_adapter(x)||_F, x ~ RandomState(0), B=T=2",
            "operator-adapter", src,
            notes=f"min {v.min():.6g}, median {np.median(v):.6g}")
        add(f"gate.{slug}.min", float(v.min()),
            "min over the 18 expert layers of the same quantity", "operator-adapter", src)
        add(f"gate.{slug}.median", float(np.median(v)),
            "median over the 18 expert layers of the same quantity", "operator-adapter", src)
        add(f"gate.{slug}.gate_multiple", float(v.max() / TOL),
            "worst / 1e-5", "operator-adapter", src)
        add(f"gate.{slug}.verdict", "PASS" if v.max() <= TOL else "ABORT",
            "PASS iff worst <= 1e-5", "operator-adapter", src)

    add("figure.per_layer_arrays",
        {"depth": depth,
         "rules": {k: [float(x) for x in v] for k, v in rules.items()},
         "mutations": {k: [float(x) for x in v] for k, v in muts.items()}},
        "the 18-layer arrays the gate-verdict figure plots, copied verbatim from the dump "
        "so that figure scripts can read the ledger alone", "operator-adapter", src)

    ratio = (np.array([d["per_layer"][i]["_norm_delta_ours"] for i in order])
             / np.array([d["per_layer"][i]["_norm_w"] for i in order]))
    add("weight.adapter_over_base.median", float(np.median(ratio)),
        "||delta_derived||_F / ||W_base||_F, median over 18 layers", "weight", src,
        notes=f"min {ratio.min():.5f}, max {ratio.max():.5f}")
    return depth


# ───────────────────────────── (c) the probe mismatch between summary and dump

def probe_reconciliation():
    dump = load("xarm6_audit_per_layer.json")
    summ = load("xarm6_community_merge_audit.json")
    probe = [0, dump["depth"] // 2, dump["depth"] - 1]
    rows = {}
    for arm, rec in summ["community_audit"].items():
        old = {p["layer"]: p["rel"] for p in rec["per_probe"]}
        new = {l: dump["per_layer"][str(l)][arm] for l in probe}
        rows[arm] = {
            "probe_layers": probe,
            "summary_file_values": {str(k): v for k, v in old.items()},
            "dump_values_same_layers": {str(k): v for k, v in new.items()},
            "max_abs_diff": max(abs(old[l] - new[l]) for l in probe),
            "summary_worst": rec["worst_rel"],
            "dump_worst_18_layers": max(dump["per_layer"][str(i)][arm]
                                        for i in range(dump["depth"])),
        }
    add("probe.reconciliation", rows,
        "the three-layer summary probe re-evaluated against the 18-layer dump at the same "
        "layers; a non-zero max_abs_diff means the two draws consumed different random state",
        "operator-adapter", ["xarm6_audit_per_layer.json", "xarm6_community_merge_audit.json"],
        notes="the 18-layer dump is authoritative; the summary file must not be cited")


# ───────────────────────────────────────────────────────── Theorem 1 entries

def from_theorem1():
    d = load("xarm6_theorem1_generalization.json")
    src = "xarm6_theorem1_generalization.json"
    for r in d["real_weights"]:
        o = r["orphan_size"]
        add(f"theorem1.real.O{o}.preserved_median", r["preserved"]["median"],
            "<delta_ordinary, delta_derived> / <delta_derived, delta_derived>, median",
            "weight", src, notes=f"{r['operator']}, n={r['n_samples']}; theory 1/|O| = {1/o:.5f}")
        add(f"theorem1.real.O{o}.preserved_min", r["preserved"]["min"],
            "same, minimum", "weight", src)
        add(f"theorem1.real.O{o}.preserved_max", r["preserved"]["max"],
            "same, maximum", "weight", src)
        add(f"theorem1.real.O{o}.rel_weight_median", r["rel_weight"]["median"],
            "||delta_ordinary - delta_derived||_F / ||delta_derived||_F, median",
            "weight", src, notes=f"theory sqrt(1-1/|O|) = {r['theory']['sqrt_1_minus_inv_O']:.5f}")
        add(f"theorem1.real.O{o}.gate_multiple", r["rel_adapter"]["worst_over_tol"],
            "worst / 1e-5", "operator-adapter", src)
    for r in d["real_weights"]:
        o = r["orphan_size"]
        add(f"theorem1.theory.O{o}.inv_O", r["theory"]["inv_O"],
            "1/|O| -- the limit of `preserved`", "none", src)
        add(f"theorem1.theory.O{o}.sqrt_1_minus_inv_O", r["theory"]["sqrt_1_minus_inv_O"],
            "sqrt(1 - 1/|O|) -- the limit of the RELATIVE error", "none", src)
    for r in d["synthetic"]:
        o = r["orphan_size"]
        tag = "x".join(str(x) for x in r["shape"])
        add(f"theorem1.synth.{tag}.preserved_mean", r["preserved_mean"],
            "preserved, mean over 200 i.i.d. draws", "weight", src,
            notes=f"|O| = {o}, theory 1/|O| = {r['theory']['inv_O']:.5f}")
        add(f"theorem1.synth.{tag}.rel_weight_mean", r["rel_weight_mean"],
            "rel (weight), mean over 200 i.i.d. draws", "weight", src,
            notes=f"sd {r['rel_weight_std']:.4f}; theory sqrt(1-1/|O|) = "
                  f"{r['theory']['sqrt_1_minus_inv_O']:.5f}")
        add(f"theorem1.synth.{tag}.theory_inv_O", r["theory"]["inv_O"],
            "1/|O|", "none", src)
        add(f"theorem1.synth.{tag}.theory_sqrt", r["theory"]["sqrt_1_minus_inv_O"],
            "sqrt(1 - 1/|O|)", "none", src)
    add("theorem1.sqrt_form.N8", float(np.sqrt(1 - 1 / 8)),
        "sqrt(1 - 1/N) at N=8 -- the i.i.d. limit of the RELATIVE error, not 1-1/N",
        "none", src, notes="1 - 1/N = 0.875 is the SQUARED relative error, and 1 - preserved")
    add("theorem1.sqrt_form.N16", float(np.sqrt(1 - 1 / 16)),
        "sqrt(1 - 1/N) at N=16", "none", src)


def from_n16():
    d = load("xarm6_n16_siglip_lora.json")
    src = "xarm6_n16_siglip_lora.json"
    add("n16.preserved_median", d["preserved"]["median"],
        "preserved, median over the 5 adapted SigLIP blocks", "weight", src,
        notes=f"theory 1/N = {d['theory']['inv_N']:.5f}; N={d['N']}")
    add("n16.rel_weight_median", d["rel_weight"]["median"],
        "||delta_ord - delta_der||_F / ||delta_der||_F, median over 5 blocks", "weight", src,
        notes=f"theory sqrt(1-1/N) = {d['theory']['sqrt_1_minus_inv_N']:.5f}")
    add("n16.preserved_min", d["preserved"]["min"], "preserved, min over 5 blocks", "weight", src)
    add("n16.preserved_max", d["preserved"]["max"], "preserved, max over 5 blocks", "weight", src)
    add("n16.rel_weight_min", d["rel_weight"]["min"], "rel (weight), min over 5 blocks", "weight", src)
    add("n16.rel_weight_max", d["rel_weight"]["max"], "rel (weight), max over 5 blocks", "weight", src)
    add("n16.gate.worst", d["rel_adapter"]["max"],
        "max over the 5 adapted blocks", "operator-adapter", src)
    add("n16.gate.gate_multiple", d["worst_over_tol"], "worst / 1e-5", "operator-adapter", src)
    add("n16.val_accuracy", d["val_acc"],
        "19-way task-id accuracy on 512 held-out frames after training the adapter",
        "none", src, notes=f"init {d['val_acc_init']:.3f}; lora_b moved {d['lora_b_moved']:.3f}x")


# ────────────────────────────────────────────────────────── S1 adapter drop

def from_s1():
    d = load("server_out/adapter_drop_dynamic.json")
    src = "server_out/adapter_drop_dynamic.json"
    tot = sum(int(np.prod(p["shape"])) for p in d["jax_checkpoint"]["lora_params"])
    add("drop.lora_params_total", tot,
        "sum of all LoRA tensor sizes in the JAX checkpoint, all of which the upstream "
        "converter discards", "count", src,
        notes=f"{len(d['jax_checkpoint']['lora_params'])} tensors, 7 sites")
    vis = 36 * 0 + sum(int(np.prod(p["shape"])) for p in d["jax_checkpoint"]["lora_params"]
                       if "attn_vec_einsum_1" in p["path"])
    add("drop.lora_params_visible_as_missing_keys", vis,
        "the subset that appears as missing keys, and only when the loading model is "
        "configured to expect the adapter", "count", src,
        notes=f"{vis/tot*100:.1f}% of the total")
    add("drop.missing_keys_runtime_config", d["key_diff"]["missing_count"],
        "len(load_state_dict(strict=False).missing_keys) against the runtime arm's key set",
        "count", src)
    add("drop.missing_keys_default_config", d["load_state_dict"]["missing_count"],
        "same call on PI0Pytorch(cfg.model) with the config's own defaults",
        "count", src, notes="the one missing key is a tied embedding, not LoRA")
    add("drop.gate.worst", d["gate"]["rel_adapter"]["worst"],
        "max over 18 layers; exactly 1.0 by definition since the merged delta is zero",
        "operator-adapter", src)
    add("drop.gate.gate_multiple", d["gate"]["worst_over_tol"], "worst / 1e-5",
        "operator-adapter", src)
    add("drop.output_relative_min", d["gate"]["rel_output"]["min"],
        "same, minimum over 18 layers", "operator-output", src)
    add("drop.output_relative_max", d["gate"]["rel_output"]["worst"],
        "same, maximum over 18 layers", "operator-output", src)
    add("drop.output_relative_median", d["gate"]["rel_output"]["median"],
        "||merged(x) - runtime(x)||_F / ||base(x) + adapter(x)||_F, median over 18 layers",
        "operator-output", src,
        notes=f"min {d['gate']['rel_output']['min']:.5f}, max {d['gate']['rel_output']['worst']:.5f}; "
              "replaces the earlier estimate 0.0666")


# ──────────────────────────────────────────────────────── S4 gate comparison

def from_s4():
    d = load("server_out/gate_comparison.json")
    src = "server_out/gate_comparison.json"
    n = len(d["results"]) - 1
    add("s4.gate_A_caught", len(d["summary"]["A_caught"]),
        f"defects aborted by the IMLE-VLA gate, of {n} injected", "count", src,
        notes=f"missed {[k for k in d['results'] if k != '0_correct' and k not in d['summary']['A_caught']]}")
    add("s4.gate_B_caught", len(d["summary"]["B_caught"]),
        f"defects aborted by our gate, of {n} injected", "count", src,
        notes="the one miss is a vacuous injection: alpha == rank makes alpha/rank == 1")
    for k, v in d["results"].items():
        add(f"s4.{k}.A_multiple", v["gate_A"]["over_tol"], "gate A worst / 1e-5",
            "operator-output", src)
        add(f"s4.{k}.B_multiple", v["gate_B"]["over_tol"], "gate B worst / 1e-5",
            "operator-adapter", src)


# ──────────────────────────────────────────────── policy k-step (provenance)

POLICY_FILES = {"flow_amp.json": ("E7 grounded_v1", "xArm6"),
                "tier2_xarm6_grounded_v2.json": ("E7 grounded_v2", "xArm6"),
                "flow_amp_e6.json": ("E6 v23", "Dobot E6"),
                "tier2_e6_v43_holdout.json": ("E6 v43", "Dobot E6"),
                "tier2_e6_v36_zscore.json": ("E6 v36", "Dobot E6")}


def from_policy():
    per = {}
    for f, (lab, robot) in POLICY_FILES.items():
        d = load(f)
        per[lab] = {"robot": robot, "file": f,
                    "rows": {f"{r['arm']}.k{r['num_steps']}": r["rel"] for r in d["rows"]}}
    src = sorted(POLICY_FILES)
    for arm in ("ordinary", "derived"):
        for k in (1, 2, 5, 10):
            vals = [per[l]["rows"][f"{arm}.k{k}"] for l in per]
            e7 = [per[l]["rows"][f"{arm}.k{k}"] for l in per if per[l]["robot"] == "xArm6"]
            add(f"policy.{arm}.k{k}.mean", float(np.mean(vals)),
                "mean over the measured checkpoints of ||arm - runtime||_F / "
                "||runtime||_F on the sampled (16,7) action chunk; 24 observations, "
                "pinned noise draws shared across arms",
                "policy", src,
                notes="spans both embodiments (xArm6 and Dobot E6). The journal extension "
                      "has Dobot in scope, so this is the value to quote; the caption says "
                      "\"across both embodiments\" and does not state a checkpoint count "
                      "-- see server_out/provenance_table3.md")
            add(f"policy.{arm}.k{k}.mean_xarm6", float(np.mean(e7)),
                "same, restricted to the xArm6 checkpoints", "policy", src)
    add("policy.conference_tableIII.k1", per["E7 grounded_v1"]["rows"]["ordinary.k1"],
        "the value printed in the conference Table III", "policy", "flow_amp.json",
        status="mislabelled",
        notes="Table III calls it an average over checkpoints; it is one checkpoint. The journal "
              "extension replaces it with policy.ordinary.k1.mean; the published "
              "conference version is not revised.")
    add("policy.conference_tableIII.k10", per["E7 grounded_v1"]["rows"]["ordinary.k10"],
        "the value printed in the conference Table III", "policy", "flow_amp.json",
        status="mislabelled")
    dsrc = "server_out/flow_amp_with_dropped.json"
    if (ROOT / dsrc).exists():
        rows = {(r["arm"], r["num_steps"]): r for r in load(dsrc)["rows"]}
        for arm in ("ordinary", "derived", "dropped"):
            for k in (1, 2, 5, 10):
                r = rows.get((arm, k))
                if r is None:
                    continue
                add(f"policy.{arm}.k{k}.rel", r["rel"],
                    "relative error of the sampled action chunk against the runtime-adapter "
                    f"policy, {k}-step flow integration, {arm} arm", "policy", dsrc,
                    notes="S1(d). E7 grounded v1, same protocol and inputs across arms.")
                add(f"policy.{arm}.k{k}.cos", r["cos"],
                    f"cosine similarity of the same chunks, {k}-step, {arm} arm",
                    "policy", dsrc, notes="S1(d).")
        add("policy.dropped_arm.amplification_1_to_10",
            rows[("dropped", 10)]["rel"] / rows[("dropped", 1)]["rel"],
            "rel(k=10) / rel(k=1) for the adapter-dropped arm: does the error grow with the "
            "flow integration horizon", "policy", dsrc,
            notes="S1(d). Compare policy.ordinary.amplification_1_to_10: the dropped arm "
                  "saturates while the orphan-fold arm amplifies.")
        add("policy.ordinary.amplification_1_to_10",
            rows[("ordinary", 10)]["rel"] / rows[("ordinary", 1)]["rel"],
            "rel(k=10) / rel(k=1) for the orphan-fold arm", "policy", dsrc, notes="S1(d).")
    else:
        add("policy.dropped_arm", None,
            "the same protocol with the upstream-converted (adapter-dropped) bundle as a "
            "fourth arm", "policy", [], status="pending",
            notes="blocked on the GPU: a training run holds the card. S1(d).")
    add("policy.per_checkpoint", per,
        "the raw per-checkpoint table these means come from", "policy", src)


def from_exact():
    f = ROOT / "xarm6_theorem1_exact.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    src = "xarm6_theorem1_exact.json"
    for tag, r in d["summary"].items():
        slug = (tag.split("(")[0].strip().replace("=", "").replace(" ", "").lower())
        m = r["median"]
        add(f"exact.{slug}.p", m["p"], "preserved = <ord,der>/<der,der>, median", "weight", src,
            notes=f"{tag}; 1/N = {m['inv_N']:.5f}")
        add(f"exact.{slug}.kappa", m["kappa"],
            "kappa = sum_n ||b[n]||^2_{G[n]} / <der,der>, median", "weight", src)
        add(f"exact.{slug}.coherence", m["coherence"],
            "||S||^2_Gbar / sum_n ||b[n]||^2_Gbar; 1 means orthogonal slices", "weight", src)
        add(f"exact.{slug}.identity_gap", r["max_identity_gap"],
            "max |rel_measured - sqrt(kappa - 2p + 1)| over every operator", "weight", src,
            notes="the identity is exact; this is machine epsilon")
        add(f"exact.{slug}.p_correction_max", r["max_abs_p_correction"],
            "max |sum_n tr(b[n]^T E[n] S) / tr(S^T Gbar S)|, the only term that can move "
            "p off 1/|O|", "weight", src)


def from_rbar():
    f = ROOT / "xarm6_rbar_distribution.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    src = "xarm6_rbar_distribution.json"
    add("rbar.family_median", d["family_rbar"],
        "median rbar over every LoRA checkpoint on disk; rbar is the mean pairwise "
        "correlation of B's orphan slices in the Gbar inner product", "weight", src,
        notes=f"n = {d['summary']['all']['n']} checkpoints, two embodiments")
    for emb, k in (("xArm6", "xarm6"), ("Dobot E6", "dobot_e6")):
        ck = [r for r in d["checkpoints"] if r["embodiment"] == emb]
        if ck:
            g = np.array([r["per_O"]["8"]["rel_operator_adapter"]
                          if "8" in r["per_O"] else r["per_O"][8]["rel_operator_adapter"]
                          for r in ck])
            add(f"gate.by_embodiment.{k}.median", float(np.median(g)),
                "operator-level adapter-relative error of the ordinary fold, median over "
                "that embodiment's checkpoints; probe RandomState(0), B=T=2",
                "operator-adapter", src, notes=f"n = {g.size} checkpoints")
            add(f"gate.by_embodiment.{k}.worst", float(g.max()),
                "same, maximum", "operator-adapter", src)
            add(f"gate.by_embodiment.{k}.abort_count", int((g > 1e-5).sum()),
                f"checkpoints aborted of {g.size}", "count", src)
        if emb not in d["summary"]:
            continue
        v = d["summary"][emb]
        for stat in ("min", "median", "max", "sd"):
            add(f"rbar.{k}.{stat}", v[stat], f"rbar across checkpoints, {stat}", "weight", src,
                notes=f"n = {v['n']}")
    oi = d["O_independence_pct"]
    add("rbar.O_independence.O4_median_pct", oi["O4_vs_O8_median"],
        "median |rbar(|O|=4) - rbar(|O|=8)| / rbar(|O|=8), per cent", "weight", src)
    add("rbar.O_independence.O4_max_pct", oi["O4_vs_O8_max"], "same, worst case", "weight", src)
    for N, r in d["prediction"].items():
        add(f"rbar.predict.O{N}.own_median_pct", r["own_median"],
            "median relative error of the one-scalar formula using each checkpoint's own "
            "rbar measured at |O| = 8", "weight", src)
        add(f"rbar.predict.O{N}.family_median_pct", r["family_median"],
            "same, using one family-level rbar for every checkpoint", "weight", src)
        add(f"rbar.predict.O{N}.iid_median_pct", r["iid_median"],
            "same, using the i.i.d. limit sqrt(1 - 1/|O|)", "weight", src)
    if d.get("siglip_n16"):
        add("rbar.siglip_n16", d["siglip_n16"]["rbar"],
            "rbar of the N=16 SigLIP adapter (our controlled experiment)", "weight", src,
            notes="far higher than the robot checkpoints; that tower was adapted hard")


def from_pending():
    add("jetson.latency", None, "end-to-end inference latency on the Jetson", "none", [],
        status="pending", notes="to be filled from the Jetson side; never mixed with [R] numbers")
    add("physical.grasp_distance_mm", None,
        "grasp-point distance in mm between arms", "none", [], status="out_of_scope",
        notes="NOT a fourth normalisation level. The grasp point is computed downstream of "
              "the conversion, so a defective conversion already corrupts it -- the number "
              "would measure the defect's consequence, not an independent level. The three "
              "levels (weight / operator-adapter / policy) are each measured on both "
              "embodiments, which is what the ladder needs.")


def from_structure():
    """Section 2.2: the norm split and the effective rank of the increment."""
    d = load("xarm6_structure_norm_rank.json")["summary"]
    src = "xarm6_structure_norm_rank.json"
    agg = d["aggregation"]
    prec = d["input_precision"]

    add("structure.norm.diagonal_over_correct", d["norm"]["diag_over_correct"],
        "||dW_ord|| / ||dW_der||, the part of the correct increment the defective fold keeps; "
        "equals sqrt(kappa) of Theorem 1(d')", "weight", src,
        notes=f"{agg}. {prec}. Same scalar as theorem1.exact.O8.kappa, square-rooted.")
    add("structure.norm.cross_over_correct", d["norm"]["cross_over_correct"],
        "||dW_der - dW_ord|| / ||dW_der||, the part it discards; equals the relative error",
        "weight", src,
        notes=f"{agg}. {prec}. Same scalar as theorem1.exact.O8.rel_measured.")

    for defn, label in (("participation_ratio", "participation ratio exp(-sum p log p) of the "
                         "squared singular values of the increment flattened to (N*H, D)"),
                        ("stable_rank", "stable rank ||.||_F^2 / ||.||_2^2 of the same matrix"),
                        ("numerical_rank", "numerical rank, singular values above 1e-10 * s_max")):
        v = d["effective_rank"][defn]
        for arm in ("correct", "defective"):
            add(f"structure.rank.{defn}.{arm}", v[arm],
                f"{label}; {arm} fold", "weight", src,
                notes=f"{agg}. {prec}. The manuscript's \"effective rank\" is "
                      f"participation_ratio; the other definitions give different numbers "
                      f"for the same tensors.")


def main():
    print(__doc__.split("Reproduce")[0].strip())
    print()
    depth = from_18_layer_dump()
    probe_reconciliation()
    from_theorem1()
    from_n16()
    from_s1()
    from_s4()
    from_exact()
    from_structure()
    from_rbar()
    from_policy()
    from_pending()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True, cwd=str(OPENPI)).stdout.strip()
    doc = {
        "generated_at": NOW, "generator": "experiments/make_ledger.py",
        "repo_commit": commit, "tol": TOL,
        "worst_definition": {"N=8": f"max over {depth} expert layers",
                             "N=16": "max over 5 adapted SigLIP blocks"},
        "gate_multiple_definition": "worst / 1e-5",
        "normalization_levels": ["weight", "operator-adapter", "operator-output", "policy"],
        "entries": E,
    }
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False))

    by = {}
    for k, v in E.items():
        by[v["status"]] = by.get(v["status"], 0) + 1
    print(f"  entries        {len(E)}")
    print(f"  by status      {by}")
    lv = {}
    for v in E.values():
        lv[v["normalization"]] = lv.get(v["normalization"], 0) + 1
    print(f"  by level       {lv}")
    print()
    print("  probe reconciliation (three-layer summary vs 18-layer dump, same layers):")
    for arm, r in E["probe.reconciliation"]["value"].items():
        print(f"    {arm:32s} max|diff| {r['max_abs_diff']:.3e}   "
              f"summary worst {r['summary_worst']:.4e}  dump worst {r['dump_worst_18_layers']:.4e}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
