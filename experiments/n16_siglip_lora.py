"""A second architecture at N = 16: a real LoRA trained through openpi's own lowering.

Reproduce (CPU only, so a GPU training run can keep the card):
    cd <training repository>
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= taskset -c 0-11 \
        uv run python experiments/n16_siglip_lora.py --stage all

Why this exists. Theorem 1 was measured on one operator: the pi0.5 action expert's
attention output projection, N = 8. Every gemma variant openpi ships has N = 8, and no
public checkpoint carries a head-axis adapter at any other N, so a second measured point
has to be made rather than found.

What is real here, and what is not:

  real   the base weights -- SigLIP So400m/14 from the pi05_base checkpoint, a vision
         encoder with 27 blocks, width 1152, 16 heads, head_dim 72. Its attention
         output projection is stored as (16, 72, 1152), i.e. exactly the NHD layout,
         and the operator is BTNH,NHD->BTD with N = 16.
  real   the activations and the labels -- frames from the xArm6 xarm6_route dataset,
         119 episodes, with their task index and joint state.
  real   the lowering -- openpi's shipped `lora.Einsum` and `make_lora_eqns`, imported,
         not reimplemented. The adapter is trained by gradient descent through it.
  NOT    openpi does not put this adapter here. Its SigLIP LoRA is a parallel residual
         on the pre-norm input (BSD,DR->BSR), which has no head axis and is safe. This
         experiment attaches the equation-derived lowering to the output projection,
         which is what the same derivation produces when pointed at that operator, and
         what anyone extending the codebase to adapt it would get.

Stages:
    cache    decode frames, run blocks 0..D-K-1 frozen, keep block D-K's input
    train    train one lora_a/lora_b per adapted block's output projection, plus a head
    measure  fold each trained adapter both ways and compare against Theorem 1

The adapted range is the last five blocks, which is the range openpi's own
`vision_lora_layer_range` already uses for this tower, so the choice is not ours.
"""
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import argparse
import io
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
pass  # supplementary/ is on sys.path via _paths

CKPT = Path.home() / ".cache/openpi/openpi-assets/checkpoints/pi05_base/params"
DATA = Path.home() / ".cache/huggingface/lerobot/local/xarm6_route"
WORK = (WORK / "n16")
OUT = (WORK / "xarm6_n16_siglip_lora.json")

WIDTH, DEPTH, HEADS, HEAD_DIM, MLP = 1152, 27, 16, 72, 4304
PATCH, TOKENS = 14, 256
EQN = "BTNH,NHD->BTD"
RANK, ALPHA = 16, 16.0            # identical to the pi0.5 action-expert config
N_TRAIN, N_VAL = 2048, 512
LAST_K = 5                        # adapt blocks 22..26 = openpi's own vision_lora_layer_range
GATE_TOL, GATE_SEED = 1e-5, 0
VPATH = "params/PaliGemma/img"


# ───────────────────────────────────────────────────────────────────── data

def _frames(n_total, seed=0):
    """Stratified sample of (image bytes, task_index, state) over episodes."""
    import pyarrow.parquet as pq

    files = sorted((DATA / "data/chunk-000").glob("*.parquet"))
    rng = np.random.RandomState(seed)
    per = max(1, n_total // len(files) + 1)
    rows = []
    for f in files:
        t = pq.read_table(f, columns=["exterior_image_1_left", "task_index", "state"])
        n = t.num_rows
        idx = rng.choice(n, size=min(per, n), replace=False)
        img = t.column("exterior_image_1_left").to_pylist()
        tsk = t.column("task_index").to_pylist()
        st = t.column("state").to_pylist()
        for i in idx:
            rows.append((img[i]["bytes"], int(tsk[i]), np.asarray(st[i], np.float32)))
    rng.shuffle(rows)
    return rows[:n_total]


def _decode(b):
    from PIL import Image

    im = Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224))
    return np.asarray(im, np.float32) / 127.5 - 1.0          # openpi convention


# ───────────────────────────────────────────────────────── frozen tower (manual)

_VCACHE = {}


def load_vision_params():
    """openpi's own loader, then keep only the vision tower and drop the rest."""
    if "p" not in _VCACHE:
        from openpi.models import model as _model

        full = _model.restore_params(CKPT, restore_type=np.ndarray)
        tree = full
        for k in VPATH.split("/")[1:]:          # restore_params already returns params/
            tree = tree[k]
        _VCACHE["p"] = jax.tree.map(jnp.asarray, tree)
        del full
    return _VCACHE["p"]


def _ln(x, scale, bias, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * scale + bias


def block_forward(x, p, i, lora=None):
    """One pre-LN encoder block.

    `lora`, when given, is (A, B, eqn_a, eqn_b, scaling): the adapter openpi's
    `Einsum.__call__` would add to the attention output projection, with the two
    equations as `make_lora_eqns` derives them.
    """
    a = p["Transformer"]["encoderblock"]
    y = _ln(x, a["LayerNorm_0"]["scale"][i], a["LayerNorm_0"]["bias"][i])
    mha = a["MultiHeadDotProductAttention_0"]
    q = jnp.einsum("BTD,DNH->BTNH", y, mha["query"]["kernel"][i]) + mha["query"]["bias"][i]
    k = jnp.einsum("BTD,DNH->BTNH", y, mha["key"]["kernel"][i]) + mha["key"]["bias"][i]
    v = jnp.einsum("BTD,DNH->BTNH", y, mha["value"]["kernel"][i]) + mha["value"]["bias"][i]
    probs = jax.nn.softmax(jnp.einsum("BTNH,BSNH->BNTS", q / np.sqrt(HEAD_DIM), k), axis=-1)
    enc = jnp.einsum("BNTS,BSNH->BTNH", probs, v)

    y = jnp.einsum(EQN, enc, mha["out"]["kernel"][i])
    if lora is not None:
        A, B, eqn_a, eqn_b, scaling = lora
        y = y + jnp.einsum(eqn_b, jnp.einsum(eqn_a, enc, A), B) * scaling
    y = y + mha["out"]["bias"][i]
    x = x + y

    y = _ln(x, a["LayerNorm_1"]["scale"][i], a["LayerNorm_1"]["bias"][i])
    h = jax.nn.gelu(jnp.einsum("BTD,DF->BTF", y, a["MlpBlock_0"]["Dense_0"]["kernel"][i])
                    + a["MlpBlock_0"]["Dense_0"]["bias"][i])
    y = jnp.einsum("BTF,FD->BTD", h, a["MlpBlock_0"]["Dense_1"]["kernel"][i]) \
        + a["MlpBlock_0"]["Dense_1"]["bias"][i]
    return x + y


def embed(images, p):
    x = jax.lax.conv_general_dilated(
        images, p["embedding"]["kernel"], window_strides=(PATCH, PATCH), padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"))
    x = x + p["embedding"]["bias"]
    n, h, w, c = x.shape
    x = x.reshape(n, h * w, c) + p["pos_embedding"]
    return x


# ───────────────────────────────────────────────────────────────── stages

def stage_cache():
    WORK.mkdir(parents=True, exist_ok=True)
    print(f"loading vision params from {CKPT}")
    p = load_vision_params()
    out_k = p["Transformer"]["encoderblock"]["MultiHeadDotProductAttention_0"]["out"]["kernel"]
    print(f"  out kernel {np.shape(out_k)}  -> N={np.shape(out_k)[1]} H={np.shape(out_k)[2]} D={np.shape(out_k)[3]}")
    assert np.shape(out_k)[1] == HEADS

    rows = _frames(N_TRAIN + N_VAL)
    print(f"  {len(rows)} frames sampled from {DATA.name}")

    @jax.jit
    def front(imgs):
        x = embed(imgs, p)
        for i in range(DEPTH - LAST_K):               # frozen prefix
            x = block_forward(x, p, i)
        return x

    xs, ys, st = [], [], []
    B = 8
    for s in range(0, len(rows), B):
        chunk = rows[s:s + B]
        imgs = jnp.stack([_decode(c[0]) for c in chunk])
        xs.append(np.asarray(front(imgs), np.float16))
        ys += [c[1] for c in chunk]
        st += [c[2] for c in chunk]
        if (s // B) % 8 == 0:
            print(f"  cached {s + len(chunk)}/{len(rows)}", flush=True)
    x_in = np.concatenate(xs, 0)
    np.savez(WORK / "cache.npz", x_in=x_in, task=np.asarray(ys, np.int32),
             state=np.stack(st).astype(np.float32))
    print(f"  wrote {WORK/'cache.npz'}  x_in {x_in.shape} {x_in.dtype}")


def stage_train(steps=800, bs=32, lr=1e-3, seed=0):
    import optax
    from openpi.models.lora import LoRAConfig, make_lora_eqns

    d = np.load(WORK / "cache.npz")
    x_all, task, state = d["x_in"], d["task"], d["state"]
    n_task = int(task.max()) + 1
    xt, xv = x_all[:N_TRAIN], x_all[N_TRAIN:]
    tt, tv = task[:N_TRAIN], task[N_TRAIN:]
    st, sv = state[:N_TRAIN], state[N_TRAIN:]
    s_mu, s_sd = st.mean(0), st.std(0) + 1e-6

    p = load_vision_params()
    cfg = LoRAConfig(rank=RANK, alpha=ALPHA)
    eqn_a, eqn_b = make_lora_eqns(EQN, cfg.axes, cfg.label)
    print(f"openpi make_lora_eqns({EQN!r}) -> {eqn_a!r}, {eqn_b!r}")
    print(f"  scaling alpha/rank = {cfg.scaling_value}")

    blocks = list(range(DEPTH - LAST_K, DEPTH))
    w_shape = p["Transformer"]["encoderblock"]["MultiHeadDotProductAttention_0"]["out"]["kernel"].shape[1:]
    shape_a, shape_b = list(w_shape), list(w_shape)
    shape_a[cfg.axes[1]] = RANK
    shape_b[cfg.axes[0]] = RANK
    print(f"  adapting blocks {blocks}:  lora_a {tuple(shape_a)}  lora_b {tuple(shape_b)}")

    keys = jax.random.split(jax.random.key(seed), 2 * LAST_K + 4)
    params = {
        "lora_a": jnp.stack([cfg.init_fn(keys[j], tuple(shape_a)) for j in range(LAST_K)]),
        "lora_b": jnp.stack([cfg.init_fn(keys[LAST_K + j], tuple(shape_b)) for j in range(LAST_K)]),
        "head_w": jax.random.normal(keys[-2], (WIDTH, n_task)) * 0.01,
        "head_b": jnp.zeros((n_task,)),
        "reg_w": jax.random.normal(keys[-1], (WIDTH, state.shape[1])) * 0.01,
        "reg_b": jnp.zeros((state.shape[1],)),
    }
    init_b = np.asarray(params["lora_b"])

    def tail(prm, x):
        for j, i in enumerate(blocks):
            x = block_forward(x, p, i,
                              lora=(prm["lora_a"][j], prm["lora_b"][j],
                                    eqn_a, eqn_b, cfg.scaling_value))
        x = _ln(x, p["Transformer"]["encoder_norm"]["scale"],
                p["Transformer"]["encoder_norm"]["bias"])
        return x.mean(1)

    def loss_fn(prm, x, t, sx):
        f = tail(prm, x)
        logits = f @ prm["head_w"] + prm["head_b"]
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, t).mean()
        mse = ((f @ prm["reg_w"] + prm["reg_b"] - (sx - s_mu) / s_sd) ** 2).mean()
        return ce + mse, (ce, mse, (logits.argmax(-1) == t).mean())

    opt = optax.adam(lr)
    opt_state = opt.init(params)

    @jax.jit
    def step(prm, ostate, x, t, sx):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(prm, x, t, sx)
        upd, ostate = opt.update(g, ostate)
        return optax.apply_updates(prm, upd), ostate, l, aux

    @jax.jit
    def ev(prm, x, t, sx):
        return loss_fn(prm, x, t, sx)[1]

    def val(prm):
        outs = []
        for s0 in range(0, len(xv), 128):
            outs.append(ev(prm, jnp.asarray(xv[s0:s0+128], jnp.float32),
                           jnp.asarray(tv[s0:s0+128]), jnp.asarray(sv[s0:s0+128])))
        return [float(np.mean([float(o[k]) for o in outs])) for k in range(3)]

    rs = np.random.RandomState(seed)
    print(f"training {steps} steps, batch {bs}, lr {lr}")
    base0 = val(params)
    print(f"  step    0 (init)  val ce {base0[0]:.4f} mse {base0[1]:.4f} acc {base0[2]:.3f}")
    for t_ in range(steps):
        idx = rs.choice(N_TRAIN, bs, replace=False)
        params, opt_state, l, _ = step(
            params, opt_state, jnp.asarray(xt[idx], jnp.float32),
            jnp.asarray(tt[idx]), jnp.asarray(st[idx]))
        if (t_ + 1) % 100 == 0:
            ce, mse, acc = val(params)
            print(f"  step {t_+1:>4}  train {float(l):.4f}   "
                  f"val ce {ce:.4f} mse {mse:.4f} acc {acc:.3f}", flush=True)
    ce, mse, acc = val(params)
    fin_b = np.asarray(params["lora_b"])
    moved = float(np.linalg.norm(fin_b - init_b) / np.linalg.norm(init_b))
    print(f"  lora_b moved {moved:.3f} x its initial norm "
          f"(init is normal(0.01), openpi's default for BOTH factors)")
    np.savez(WORK / "trained.npz",
             lora_a=np.asarray(params["lora_a"]), lora_b=fin_b, lora_b_init=init_b,
             w_out=np.asarray(
                 p["Transformer"]["encoderblock"]["MultiHeadDotProductAttention_0"]["out"]["kernel"][
                     DEPTH - LAST_K:DEPTH]),
             blocks=np.asarray(blocks), val_acc=acc, val_ce=ce, val_mse=mse,
             val_acc_init=base0[2], lora_b_moved=moved)
    print(f"  wrote {WORK/'trained.npz'}")


def stage_measure():
    import lora_fold_checker as fchk
    from openpi.models.lora import LoRAConfig, make_lora_eqns

    d = np.load(WORK / "trained.npz")
    A_all, B_all, W_all = (d["lora_a"].astype(np.float64), d["lora_b"].astype(np.float64),
                           d["w_out"].astype(np.float64))
    blocks = d["blocks"].tolist()
    cfg = LoRAConfig(rank=RANK, alpha=ALPHA)
    sa, sb = make_lora_eqns(EQN, cfg.axes, cfg.label)
    r = fchk.check(EQN, sa, sb)
    N, Hd, Dw = A_all.shape[1], A_all.shape[2], B_all.shape[-1]

    per = []
    for j in range(len(blocks)):
        A, B, W = A_all[j], B_all[j], W_all[j]
        d_der = fchk.corrected_fold(EQN, sa, sb, A, B, cfg.scaling_value)
        d_ord = fchk.ordinary_fold(EQN, sa, sb, A, B, cfg.scaling_value)
        rng = np.random.RandomState(GATE_SEED)
        x = rng.standard_normal((2, 2, N, Hd))
        y_rt, y_ord = np.einsum(EQN, x, d_der), np.einsum(EQN, x, d_ord)
        y_base = np.einsum(EQN, x, W)
        per.append({
            "block": int(blocks[j]),
            "preserved": float(np.vdot(d_ord, d_der) / np.vdot(d_der, d_der)),
            "rel_weight": float(np.linalg.norm(d_ord - d_der) / np.linalg.norm(d_der)),
            "rel_adapter": float(np.linalg.norm(y_ord - y_rt) / np.linalg.norm(y_rt)),
            "rel_output": float(np.linalg.norm(y_ord - y_rt) / np.linalg.norm(y_base + y_rt)),
            "adapter_over_base": float(np.linalg.norm(d_der) / np.linalg.norm(W)),
        })

    def agg(k):
        v = np.array([q[k] for q in per])
        return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}

    worst = agg("rel_adapter")["max"]
    res = {
        "architecture": "SigLIP So400m/14 vision encoder (PaliGemma tower of pi05_base)",
        "adapted": f"attention output projection of blocks {blocks}",
        "base_weights": str(CKPT), "data": str(DATA),
        "equation": EQN, "stage_a": sa, "stage_b": sb,
        "orphan": sorted(r.orphan), "verdict": r.verdict,
        "N": int(N), "head_dim": int(Hd), "width": int(Dw),
        "rank": RANK, "alpha": ALPHA, "scaling": cfg.scaling_value,
        "n_layers": len(blocks),
        "val_acc": float(d["val_acc"]), "val_acc_init": float(d["val_acc_init"]),
        "val_ce": float(d["val_ce"]), "val_mse": float(d["val_mse"]),
        "lora_b_moved": float(d["lora_b_moved"]),
        "preserved": agg("preserved"), "rel_weight": agg("rel_weight"),
        "rel_adapter": agg("rel_adapter"), "rel_output": agg("rel_output"),
        "adapter_over_base": agg("adapter_over_base"),
        "theory": {"inv_N": 1 / N, "sqrt_1_minus_inv_N": float(np.sqrt(1 - 1 / N))},
        "gate": "PASS" if worst <= GATE_TOL else "ABORT",
        "worst_over_tol": worst / GATE_TOL,
        "per_layer": per,
    }
    print()
    print(f"  architecture   {res['architecture']}")
    print(f"  adapted        {res['adapted']}")
    print(f"  equation       {EQN}  ->  {sa} | {sb}")
    print(f"  orphan         {res['orphan']}    verdict {r.verdict}")
    print(f"  N              {N}   head_dim {Hd}   width {Dw}   rank {RANK}")
    print(f"  val accuracy   {res['val_acc_init']:.3f} (init) -> {res['val_acc']:.3f} "
          f"(19-way task id, {N_VAL} held-out frames)")
    print(f"  lora_b moved   {res['lora_b_moved']:.3f} x initial norm")
    print()
    hdr = f"  {'quantity':<26}{'min':>12}{'median':>12}{'max':>12}   theory"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    pr, rw = res["preserved"], res["rel_weight"]
    print(f"  {'preserved':<26}{pr['min']:>12.5f}{pr['median']:>12.5f}{pr['max']:>12.5f}"
          f"   1/N = {1/N:.5f}")
    print(f"  {'rel error (weight)':<26}{rw['min']:>12.5f}{rw['median']:>12.5f}{rw['max']:>12.5f}"
          f"   sqrt(1-1/N) = {np.sqrt(1-1/N):.5f}")
    ra, ro = res["rel_adapter"], res["rel_output"]
    print(f"  {'rel error (adapter)':<26}{ra['min']:>12.5f}{ra['median']:>12.5f}{ra['max']:>12.5f}"
          f"   {res['worst_over_tol']:,.0f}x tol -> {res['gate']}")
    print(f"  {'rel error (output)':<26}{ro['min']:>12.5f}{ro['median']:>12.5f}{ro['max']:>12.5f}")
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["cache", "train", "measure", "all"])
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()
    print(__doc__.split("Reproduce")[0].strip())
    print()
    if args.stage in ("cache", "all"):
        stage_cache()
    if args.stage in ("train", "all"):
        stage_train(steps=args.steps)
    if args.stage in ("measure", "all"):
        stage_measure()
