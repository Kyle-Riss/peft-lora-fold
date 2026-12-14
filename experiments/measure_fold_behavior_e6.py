"""attn_vec fold 결함이 E6 정책의 출력을 어느 방향으로 바꾸는가 (행동 수준).

가중치 수준은 닫혀 있다 (preserved = 1/N = 12.5%, 체크포인트 불변). 닫히지 않은 것은
**부호**다. Jetson 실기(2026-10-16)에서 E6 는 결함 쪽(ordinary)이 derived 보다 파지목표에
더 가깝고 j4 지령이 1.8배 컸다 (n=9 vs 8, p=0.0005~0.0019). E7 에서는 반대였다.

제안된 설명 H1: E6 파인튜닝이 출력을 억제하도록 학습했고, 결함이 어댑터 기여를 1/8 로
깎아 그 억제를 푼다. H1 이 맞으면 attn_vec 어댑터를 약하게 할수록 |dq| 가 **단조 증가**해야
하고, 어댑터를 아예 뺀 조건이 상한이 된다. 틀리면 ordinary 는 noadapter 와 같은 쪽에 서지
않고 따로 논다 (= 방향 왜곡이지 억제 해제가 아니다).

네 조건. 같은 프레임, 같은 노이즈 키, attn_vec 외의 어댑터는 모두 그대로:

    runtime    어댑터를 그래프에 남긴 정확한 계산 (ground truth)
    derived    head_summed fold          w += einsum("lnhr,lrd->lnhd", a, sum_n b)
    ordinary   결함 fold                 w += einsum("lnhr,lnrd->lnhd", a, b)
    noadapter  attn_vec 어댑터 제거       (억제 해제의 상한)

scaling = alpha/rank = 16/16 = 1.0 이므로 보정이 없다 (gemma.py:123).

    uv run experiments/measure_fold_behavior_e6.py --config-name pi05_e6_v51_dsi_valcurve \
        --checkpoint checkpoints/pi05_e6_v51_dsi_valcurve/e6_dsi_valcurve_v51/19999
"""

from __future__ import annotations
from _paths import ARCHIVE, LEDGER, OPENPI, SUPP, WORK  # noqa: E402,F401

import dataclasses
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from openpi.models import model as _model  # noqa: E402
from openpi.training import config as _config  # noqa: E402
from openpi.training import data_loader as _data_loader  # noqa: E402

REAL = 7
P = "PaliGemma/llm/layers/attn/attn_vec_einsum_1"
CONDS = ("runtime", "derived", "ordinary", "noadapter")
# expert 를 full 로 파인튜닝한 런에는 attn_vec 어댑터가 없다. 접을 것이 없으므로
# 네 조건이 성립하지 않고, 학습된 가중치 그대로 한 번 재는 것만 의미가 있다.
TRAINED = ("trained",)


@dataclasses.dataclass
class Args:
    config_name: str = "pi05_e6_v51_dsi_valcurve"
    checkpoint: pathlib.Path = pathlib.Path(
        "checkpoints/pi05_e6_v51_dsi_valcurve/e6_dsi_valcurve_v51/19999")
    episode_split: str = "val"
    batches: int = 5
    batch_size: int = 8
    samples: int = 4
    seed: int = 0
    # 기본값은 네 조건. expert full 런은 --conds trained 하나만 쓴다.
    conds: tuple[str, ...] = CONDS
    # v57 처럼 episode_split_manifest 가 없는 런을 재려면 명시적으로 켠다.
    # 그 경우 held-out 이 없으므로 수치는 학습 데이터 성능으로 읽어야 한다.
    allow_no_split: bool = False
    out: pathlib.Path = (WORK / "fold_behavior_e6.json")


def _get(tree: dict, path: str):
    node = tree
    for part in path.split("/"):
        node = node[part]
    return node


def _set(tree: dict, path: str, val) -> None:
    parts = path.split("/")
    node = tree
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = val


def _denormalizer(data_config):
    from openpi import transforms as _transforms  # noqa: PLC0415

    stats = data_config.norm_stats["actions"]
    if data_config.use_quantile_norm:
        offset, width = _transforms.quantile_bounds(
            stats.q01, stats.q99, data_config.quantile_range_floor)
        offset, width = np.asarray(offset)[:REAL], np.asarray(width)[:REAL]
        return lambda x: (x[..., :REAL] + 1.0) / 2.0 * (width + 1e-6) + offset
    mean, std = np.asarray(stats.mean)[:REAL], np.asarray(stats.std)[:REAL]
    return lambda x: x[..., :REAL] * (std + 1e-6) + mean


def _variant(params: dict, cond: str) -> dict:
    """attn_vec 만 바꾼 변형.

    경로상의 dict 만 얕게 복사하고 텐서는 원본과 공유한다. deepcopy 를 쓰면 3.3B 파라미터가
    GPU 에 두 벌 올라가 OOM 이 난다 (실측).
    """
    if cond in ("runtime", "trained"):
        return params

    parts = P.split("/")
    out = dict(params)
    node = out
    for part in parts:
        node[part] = dict(node[part])
        node = node[part]

    a = np.asarray(jax.device_get(node["lora_a"]), dtype=np.float64)
    b = np.asarray(jax.device_get(node["lora_b"]), dtype=np.float64)
    if cond != "noadapter":
        w = jax.device_get(node["w"])
        dw = (np.einsum("lnhr,lnrd->lnhd", a, b) if cond == "ordinary"
              else np.einsum("lnhr,lrd->lnhd", a, b.sum(axis=1)))
        node["w"] = jnp.asarray(np.asarray(w, dtype=np.float64) + dw, dtype=w.dtype)
    node["lora_a"] = jnp.zeros_like(node["lora_a"])
    return out


def main(args: Args) -> None:
    train_cfg = _config.get_config(args.config_name)
    base = train_cfg.data.base_config
    if base is None or base.episode_split_manifest is None:
        if not args.allow_no_split:
            raise SystemExit(
                f"{args.config_name} has no split manifest -- held-out 이 없다. "
                "학습 데이터 성능으로 읽을 각오가 되었으면 --allow-no-split")
        print("⚠️ split manifest 없음 — 학습 데이터로 측정한다 (held-out 아님)", flush=True)
        no_split = True
    else:
        no_split = False
    if not no_split:
        train_cfg = dataclasses.replace(
            train_cfg,
            data=dataclasses.replace(
                train_cfg.data,
                base_config=dataclasses.replace(base, episode_split=args.episode_split)))
    data_config = train_cfg.data.create(pathlib.Path("assets"), train_cfg.model)
    to_deg = _denormalizer(data_config)

    loader = _data_loader.create_data_loader(
        dataclasses.replace(train_cfg, batch_size=args.batch_size),
        shuffle=True, num_batches=args.batches)
    batches = list(loader)
    print(f"프레임 {len(batches) * args.batch_size}  (배치 {len(batches)} x {args.batch_size}), "
          f"샘플 {args.samples}, split={args.episode_split}", flush=True)

    params0 = _model.restore_params(args.checkpoint / "params",
                                    restore_type=jnp.ndarray, dtype=jnp.bfloat16)

    # 가중치 수준 대조 — 행동 수치가 알려진 1/N 과 같은 체크포인트에서 나왔음을 묶어둔다.
    # expert 를 full 로 파인튜닝한 런에는 어댑터가 없다. 그 경우 fold 가 일어나지 않으므로
    # preserved 를 정의할 수 없고, 결함이 생길 자리 자체가 없다는 것이 결론이다.
    try:
        a = np.asarray(jax.device_get(_get(params0, f"{P}/lora_a")), dtype=np.float64)
        b = np.asarray(jax.device_get(_get(params0, f"{P}/lora_b")), dtype=np.float64)
    except KeyError:
        weight = {"expert_adaptation": "full", "note": "attn_vec 어댑터 없음 — fold 대상 아님"}
        print("가중치: attn_vec 어댑터 없음 (expert full) — 접을 것이 없다", flush=True)
    else:
        o = np.einsum("lnhr,lnrd->lnhd", a, b).ravel()
        d = np.einsum("lnhr,lrd->lnhd", a, b.sum(axis=1)).ravel()
        weight = {"preserved": float(o @ d / (d @ d)),
                  "cos": float(o @ d / (np.linalg.norm(o) * np.linalg.norm(d))),
                  "ord_over_der": float(np.linalg.norm(o) / np.linalg.norm(d)),
                  "n_heads": int(a.shape[1]), "expert_adaptation": "lora"}
        print(f"가중치: preserved={weight['preserved']:.4f} (1/N={1/weight['n_heads']:.4f})  "
              f"cos={weight['cos']:.3f}  |ord|/|der|={weight['ord_over_der']:.4f}", flush=True)

    conds = tuple(args.conds)
    ref = conds[0]      # 상대 비교의 기준. 네 조건이면 runtime, 단일이면 trained
    # 측정 창을 기록한다. 이게 없어서 2026-10-20 에 batches 5 로 재고 공개값(batches 10)과
    # 비교해 "재현 실패"로 오판했다. 창을 모르는 수치는 비교 대상이 아니다.
    out: dict = {"config": args.config_name, "checkpoint": str(args.checkpoint),
                 "split": "train(no manifest)" if no_split else args.episode_split,
                 "window": {"batches": args.batches, "batch_size": args.batch_size,
                            "frames": len(batches) * args.batch_size,
                            "samples": args.samples, "seed": args.seed},
                 "conds": list(conds), "ref_cond": ref,
                 "weight_level": weight, "conditions": {}}
    preds_by_cond: dict[str, np.ndarray] = {}
    gt_deg_all = None

    for cond in conds:
        params = _variant(params0, cond)
        model = train_cfg.model.load(params)
        chunks, gts = [], []
        for i, (obs, act) in enumerate(batches):
            ps = [np.asarray(model.sample_actions(
                      jax.random.key(args.seed * 1000 + i * 100 + k), obs))
                  for k in range(args.samples)]
            chunks.append(np.stack([to_deg(p) for p in ps]))  # (s, b, ah, 7) — 평균하지 않는다
            gts.append(to_deg(np.asarray(act)))
        pred = np.concatenate(chunks, axis=1)          # (s, frames, ah, 7)
        pred = pred.reshape(-1, *pred.shape[2:])       # 샘플을 프레임처럼 쌓는다
        preds_by_cond[cond] = pred
        if gt_deg_all is None:
            gt_deg_all = np.tile(np.concatenate(gts, axis=0), (args.samples, 1, 1))
        del model, params
        jax.clear_caches()

        dq = np.abs(np.diff(pred[..., :6], axis=1))     # 프레임당 관절 변화 (deg)
        # action 은 프레임당 delta 이므로 청크의 이동량은 **합**이다. 끝-시작 차가 아니다
        # (그것은 delta 의 delta 가 되어 가속도를 재게 된다).
        net = np.abs(pred[..., :6].sum(axis=1))         # (frames, 6) 16프레임 순변위
        path = np.abs(pred[..., :6]).sum(axis=1)        # (frames, 6) 경로길이
        straight = net / (path + 1e-9)                  # 직진성 0~1
        out["conditions"][cond] = {
            "dq_median_per_joint": np.median(dq, axis=(0, 1)).tolist(),
            "dq_median": float(np.median(dq)),
            "dq_max": float(dq.max()),
            "net_median_per_joint": np.median(net, axis=0).tolist(),
            "net_median": float(np.median(net)),
            "path_median_per_joint": np.median(path, axis=0).tolist(),
            "straightness_median_per_joint": np.median(straight, axis=0).tolist(),
            "straightness_median": float(np.median(straight)),
            "abs_action_median": float(np.median(np.abs(pred[..., :6]))),
        }
        print(f"  {cond:10s} |delta| med {np.median(np.abs(pred[...,:6])):.5f}  "
              f"순변위 med {np.median(net):.4f}  직진성 med {np.median(straight):.4f}", flush=True)

    # 지상진실 대비 오차, 그리고 runtime 기준 상대 변화
    g = gt_deg_all[..., :6]
    gnet, gpath = np.abs(g.sum(axis=1)), np.abs(g).sum(axis=1)
    # 🔴 분모의 불확실성을 같이 낸다. E6 순변위 분포는 궤적 절반이 스크립트 재생이라
    # 이봉이고, n=80 에서 풀링 중앙의 95% 구간이 7.4배에 걸친다 (2026-10-20 실측).
    # 이게 없어서 "목표 거리의 79%" 를 안정된 값처럼 보고했다. 비(比)는 분모가 같아
    # 상쇄되지만 절대값은 이 구간 안에서만 읽어야 한다.
    _rng = np.random.default_rng(0)
    _n = len(gnet)
    _bs = np.array([np.median(gnet[_rng.integers(0, _n, _n)]) for _ in range(2000)])
    _lo, _hi = np.percentile(_bs, [2.5, 97.5])
    out["ground_truth"] = {
        "abs_delta_median": float(np.median(np.abs(g))),
        "net_median": float(np.median(gnet)),
        "net_median_per_joint": np.median(gnet, axis=0).tolist(),
        "straightness_median": float(np.median(gnet / (gpath + 1e-9))),
        "straightness_median_per_joint": np.median(gnet / (gpath + 1e-9), axis=0).tolist(),
        "net_median_ci95": [float(_lo), float(_hi)],
        "net_median_ci95_ratio": float(_hi / _lo),
    }
    print(f"\n  GT 분모 95% 구간 [{_lo:.4f}, {_hi:.4f}]  폭 {_hi/_lo:.2f}배 "
          f"— 절대 비율은 이 안에서만 읽을 것", flush=True)
    print(f"\n  {'GT':10s} |delta| med {out['ground_truth']['abs_delta_median']:.5f}  "
          f"순변위 med {out['ground_truth']['net_median']:.4f}  "
          f"직진성 med {out['ground_truth']['straightness_median']:.4f}")

    base_pred = preds_by_cond[ref]
    for cond in conds:
        p = preds_by_cond[cond]
        err = np.abs(p[..., :6] - gt_deg_all[..., :6])
        rel = np.linalg.norm(p - base_pred) / np.linalg.norm(base_pred)
        c = out["conditions"][cond]
        c["joint_ade_vs_gt"] = float(err.mean())
        c["rel_to_ref"] = float(rel)
        c["dq_ratio_to_ref"] = c["dq_median"] / out["conditions"][ref]["dq_median"]

    gt_net = out["ground_truth"]["net_median"]
    print(f"\n조건        순변위/GT   직진성    GT관절ADE   {ref}대비 rel")
    for cond in conds:
        c = out["conditions"][cond]
        c["net_over_gt"] = c["net_median"] / gt_net
        print(f"{cond:10s} {c['net_over_gt']:8.4f}  {c['straightness_median']:8.4f}  "
              f"{c['joint_ade_vs_gt']:9.4f}   {c['rel_to_ref']:8.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\n기록: {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
