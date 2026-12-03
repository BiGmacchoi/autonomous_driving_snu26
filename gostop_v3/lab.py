#!/usr/bin/env python3
"""GoStop V3 command interface. Run ``python lab.py --help``. Paths are relative to this file.

    python lab.py check                     # tests
    python lab.py prepare                   # scenarios + split (validates if present)
    python lab.py figures                   # the situation figure for the documents
    python lab.py evaluate                  # the control group and the reference rules on the 500 test scenarios
    python lab.py failure-gifs              # a GIF of every test scenario the control group fails
    python lab.py video --token ...         # GIF of one scenario under several policies
    python lab.py ppo --steps 10e6          # train the learned candidate (learning stage)
    python lab.py compare                   # rules + candidate, overall and per situation, failure review
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DATA, RUNS, DOCS = ROOT / "data", ROOT / "runs", ROOT / "docs"
DATA_SEED, SPLIT_SEED = 15500512, 0

from gostop3 import SimConfig, ScenarioBank, read_split   # noqa: E402
from gostop3.policies import RULES, CONTROL_GROUP   # noqa: E402
from gostop3.env import EPISODE_KEYS   # noqa: E402
from gostop3.rollout import boot_ci, run_episodes   # noqa: E402
from gostop3.synth import PER_TYPE_TEST, PER_TYPE_TRAIN, TYPES, TYPE_LABEL_KO, generate, make_split   # noqa: E402

N_TRAIN, N_TEST = PER_TYPE_TRAIN * len(TYPES), PER_TYPE_TEST * len(TYPES)

METRICS = EPISODE_KEYS
COUNT_KEYS = ("success", "at_fault", "collision", "danger", "violation", "reached", "missed", "timeout")
LABELS_KO = {"policy": "정책", "subset": "평가 대상", "n": "시나리오 수",
             "success_n": "주행 성공 [개]", "at_fault_n": "책임 충돌 [개]", "collision_n": "전체 충돌 [개]",
             "danger_n": "위험 차로 변경 [개]", "violation_n": "단속 구간 위반 [개]", "reached_n": "출구 진입 [개]", "missed_n": "출구 놓침 [개]",
             "timeout_n": "시간 초과 [개]", "score": "평균 점수 [0-1]", "time_eff": "평균 시간 효율 [0-1]",
             "t_exit": "평균 출구 진입 시각 [s]", "progress": "평균 진행률 [0-1]",
             "hard_brake": "평균 급제동 시간 [s]", "n_lc": "평균 차로 변경 횟수", "car_lc": "평균 주변 차량 차로 변경 횟수",
             "score_ci": "점수 95% 구간"}
POLICY_KO = {"never_change": "차로 유지 (참고선)", "current_gap": "현재 간격 규칙 (대조군)",
             "projected_gap": "예측 간격 규칙 (참고)", "gap_seeker": "간격 맞춤 규칙 (참고)",
             "ppo": "학습 플래너 (후보)"}
REASONS = (("collision", "충돌"), ("danger", "위험 차로 변경"), ("violation", "단속 구간 위반"), ("timeout", "시간 초과"), ("missed", "출구 놓침"))


def require_data():
    if not (DATA / "split.json").is_file():
        raise SystemExit("데이터가 없습니다. 먼저 python lab.py prepare 를 실행하세요.")
    split = read_split(DATA / "split.json")
    if len(split["train"]) != N_TRAIN or len(split["test"]) != N_TEST:
        raise SystemExit(f"이 실습은 학습 {N_TRAIN:,}개 / 평가 {N_TEST}개 분할을 사용합니다.")
    if set(split["train"]) & set(split["test"]):
        raise SystemExit("학습·평가 데이터가 겹칩니다.")
    return split


def load_policies(names, device="cpu"):
    from gostop3.ppo import ActorCritic
    from gostop3.rollout import torch_policy
    from gostop3.safety import shielded_policy
    out = {}
    for n in names:
        if n in RULES:
            out[n] = (RULES[n], SimConfig())
        else:
            path = Path(n)
            m, ck = ActorCritic.load(path, device=device)
            m.eval()
            cfg_m = SimConfig.from_dict(ck["sim_cfg"])
            out[path.stem] = (shielded_policy(m, cfg_m), cfg_m)      # the candidate = PPO + safety rule
            out[path.stem + "_norule"] = (torch_policy(m), cfg_m)    # diagnostic only, not judged by the gate
    return out


def row_from(name, res, mask=None, subset="test"):
    m = np.ones(len(res["score"]), bool) if mask is None else np.asarray(mask, bool)
    cnt = lambda k: int(np.nansum(res[k][m]))
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    lo, hi = boot_ci(res["score"][m])
    row = {"policy": name, "subset": subset, "n": int(m.sum())}
    for k in COUNT_KEYS:
        row[k + "_n"] = cnt(k)
    row.update({"score": round(mean(res["score"][m]), 4), "time_eff": round(mean(res["time_eff"][m]), 4),
                "t_exit": round(mean(res["t_exit"][m]), 2), "progress": round(mean(res["progress"][m]), 4),
                "hard_brake": round(mean(res["hard_brake"][m]), 2), "n_lc": round(mean(res["n_lc"][m]), 2),
                "car_lc": round(mean(res["car_lc"][m]), 1), "score_ci": f"[{lo:.3f}, {hi:.3f}]"})
    return row


def write_csv(rows, out):
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    ko = [{LABELS_KO.get(k, k): (POLICY_KO.get(v, v) if k == "policy" else v) for k, v in r.items()} for r in rows]
    out_ko = out.with_name(out.stem + "_ko.csv")
    with open(out_ko, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ko[0]))
        w.writeheader(); w.writerows(ko)
    print("표 저장:", out.relative_to(ROOT), "/", out_ko.relative_to(ROOT))


def evaluate(policies, subset="test", num=-1, out=None, device="cpu"):
    split = require_data()
    toks = sorted(split[subset]) if subset != "all" else sorted(split["train"]) + sorted(split["test"])
    if num >= 0:
        toks = toks[:num]
    bank = ScenarioBank(DATA, toks, device)
    stype = bank.stype.cpu().numpy()
    result = {"subset": subset, "num": num, "data_seed": bank.data_seed, "tokens": bank.tokens,
              "stype": [TYPES[int(s)] for s in stype], "n_lanes": bank.n_lanes.cpu().numpy().tolist(),
              "policies": {}}
    rows, rows_type = [], []
    for name, (fn, cfg) in policies.items():
        t0 = time.time()
        res = run_episodes(bank, fn, np.arange(bank.S), cfg)
        result["policies"][name] = {"seconds": round(time.time() - t0, 1),
                                    "per_scenario": {m: [None if np.isnan(z) else round(float(z), 4)
                                                         for z in res[m]] for m in METRICS}}
        rows.append(row_from(name, res, subset=subset))
        for ty in range(len(TYPES)):
            rows_type.append(row_from(name, res, stype == ty, subset=f"{subset}:{TYPES[ty]}"))
        r, n = rows[-1], rows[-1]["n"]
        print(f"  {name:14s} 성공 {r['success_n']:3d}/{n}  충돌 {r['collision_n']:3d}  위험변경 {r['danger_n']:3d}  위반 {r['violation_n']:3d}  "
              f"출구진입 {r['reached_n']:3d}  놓침 {r['missed_n']:3d}  시간초과 {r['timeout_n']:3d}  "
              f"점수 {r['score']:.4f}  ({time.time() - t0:.1f}s)")
        print("      상황별 성공:", "  ".join(f"{TYPES[t][:4]} {int(np.nansum(res['success'][stype == t]))}/{int((stype == t).sum())}"
                                           for t in range(len(TYPES))))
    if out:
        with open(out, "w") as f:
            json.dump(result, f)
        write_csv(rows, out.with_suffix(".csv"))
        write_csv(rows_type, out.with_name(out.stem + "_by_type.csv"))
        print("결과 저장:", out.relative_to(ROOT))
    return result, rows, rows_type


def failure_reason(p, i):
    for k, ko in REASONS:
        if p[k][i]:
            return ko
    return ""


def failure_review(result, baseline, candidate, out):
    pb = result["policies"][baseline]["per_scenario"]
    pc = result["policies"][candidate]["per_scenario"]
    ok = lambda p, i: (p["success"][i] or 0) > 0
    rows = []
    for i, tok in enumerate(result["tokens"]):
        b, c = ok(pb, i), ok(pc, i)
        if b != c:
            rows.append({"token": tok, "type": result["stype"][i], "n_lanes": result["n_lanes"][i],
                         "baseline_success": b, "candidate_success": c,
                         "baseline_failure": failure_reason(pb, i), "candidate_failure": failure_reason(pc, i),
                         "baseline_score": pb["score"][i], "candidate_score": pc["score"][i],
                         "candidate_t_exit": pc["t_exit"][i]})
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fixed = sum(1 for r in rows if r["candidate_success"])
    broke = sum(1 for r in rows if r["baseline_success"])
    print(f"  실패 검토 ({baseline} 대비 {candidate}): 개선 {fixed}건, 악화 {broke}건, {out.relative_to(ROOT)}")
    return rows


def failure_gifs(policy, out_dir, limit=None):
    from gostop3.viz import render_gif
    split = require_data()
    bank = ScenarioBank(DATA, sorted(split["test"]))
    name, (fn, cfg) = next(iter(load_policies([policy]).items()))
    res = run_episodes(bank, fn, np.arange(bank.S), cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failed = np.nonzero(res["success"] == 0)[0]
    if limit:
        failed = failed[:limit]
    for i in failed:
        key, ko = next((k, v) for k, v in REASONS if res[k][i] > 0)
        ty = TYPES[int(bank.stype[i])]
        letter = TYPE_LABEL_KO[ty][0]
        folder = out_dir / f"{letter}_{key}"
        folder.mkdir(exist_ok=True)
        gif = folder / f"{bank.tokens[i]}.gif"
        header = (f"{TYPE_LABEL_KO[ty]} · {bank.tokens[i]} · 실패: {ko} · "
                  f"자차 {float(bank.v0[i]):.1f} m/s, 출구 지점 x = {float(bank.x_exit[i]):.0f} m")
        render_gif(bank, cfg, {name: fn}, int(i), gif, header=header)
        rows.append({"token": bank.tokens[i], "situation": letter, "n_lanes": int(bank.n_lanes[i]), "failure": ko,
                     "t_exit": None if np.isnan(res["t_exit"][i]) else round(float(res["t_exit"][i]), 1),
                     "gif": str(gif.relative_to(out_dir))})
    with open(out_dir / "index.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    counts = {}
    for r in rows:
        counts[(r["situation"], r["failure"])] = counts.get((r["situation"], r["failure"]), 0) + 1
    print(f"  {name}: 실패 {len(rows)}건 GIF 저장 → {out_dir.relative_to(ROOT)}")
    for (a, b), c in sorted(counts.items()):
        print(f"    {a} {b}: {c}")


def main():
    ap = argparse.ArgumentParser(description="GoStop V3: 출구 진입 시뮬레이터 실습 명령")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="시뮬레이터 테스트")
    p = sub.add_parser("prepare", help="공통 시나리오 2,000개 생성 + 분할 (있으면 검증)")
    p.add_argument("--overwrite", action="store_true")
    sub.add_parser("figures", help="문서용 상황 그림")
    p = sub.add_parser("evaluate", help="대조군과 참고 규칙을 평가 500개에서 측정")
    p.add_argument("--subset", default="test", choices=("train", "test", "all"))
    p = sub.add_parser("ppo", help="PPO 후보 학습")
    p.add_argument("--steps", type=float, default=10e6)
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/ppo.pt")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--init", default="")
    p.add_argument("--critic-warmup", type=int, default=0)
    p.add_argument("--mask-train", action="store_true", help="안전 규칙을 학습 중에도 적용 (H1); 기본은 평가 때만")
    p.add_argument("--hidden", type=int, default=128, help="--init 없이 새로 만들 때 은닉층 크기 (ours = 256)")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--fixed-draws", action="store_true",
                   help="주변 차량 무작위를 --seed 로 고정 (예: --seed 42, 정답 궤적과 같은 세계); 기본은 에피소드마다 새로 뽑음")
    p = sub.add_parser("grpo", help="GRPO 후보 학습 (critic 없음, 같은 시나리오·같은 무작위 그룹 내 상대 보상)")
    p.add_argument("--steps", type=float, default=20e6)
    p.add_argument("--scenarios", type=int, default=64, help="반복마다 시나리오 수")
    p.add_argument("--group", type=int, default=8, help="시나리오당 에피소드 수 (scenarios x group = 동시 환경 수)")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/grpo.pt")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--kl", type=float, default=0.01, help="초기 정책(참조)과의 KL 계수")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--init", default="")
    p.add_argument("--mask-train", action="store_true")
    p = sub.add_parser("bc", help="규칙 정책을 행동 모방해 PPO 초기화 모델 생성")
    p.add_argument("--teacher", default="gap_seeker", choices=list(RULES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="runs/bc_gap_seeker.pt")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("compare", help="규칙 정책 + PPO를 평가 500개에서 비교, 실패 사례 검토")
    p.add_argument("--model", default="runs/ppo.pt")
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("failure-gifs", help="정책(기본: 대조군)이 실패한 평가 시나리오를 모두 GIF로 저장")
    p.add_argument("--policy", default=CONTROL_GROUP)
    p.add_argument("--out", default="runs/control_failures")
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("video", help="시나리오 하나를 여러 정책으로 재생한 GIF")
    p.add_argument("--token", default="")
    p.add_argument("--policy", action="append", default=[])
    p.add_argument("--out", default="")
    args = ap.parse_args()
    RUNS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True); DOCS.mkdir(exist_ok=True)

    if args.command == "check":
        subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "gostop3/tests")], cwd=ROOT, check=True)
        print("데이터:", "있음" if (DATA / "split.json").is_file() else "prepare 필요")
        return
    if args.command == "prepare":
        if (DATA / "scenarios.npz").is_file() and not args.overwrite:
            require_data(); print("기존 공통 데이터를 사용합니다.")
        else:
            generate(DATA, seed=DATA_SEED)
            make_split(DATA, train=N_TRAIN, test=N_TEST, seed=SPLIT_SEED)
            require_data(); print(f"생성 완료: 학습 {N_TRAIN:,}개 / 평가 {N_TEST}개")
        return
    split = require_data()
    if args.command == "figures":
        from gostop3.viz import scenario_figure
        bank = ScenarioBank(DATA, sorted(split["test"]))
        ids = scenario_figure(bank, SimConfig(), DOCS / "fig_situations.png", fs=1.45, aspect=3.5, title_fs=1.0)
        scenario_figure(bank, SimConfig(), DOCS / "fig_situations_en.png", ids=ids, lang="en", fs=1.45, aspect=3.5, title_fs=1.0)
        print("그림 저장:", (DOCS / "fig_situations.png").relative_to(ROOT), "+ fig_situations_en.png", [bank.tokens[i] for i in ids])
        from gostop3.viz import behaviour_distribution_figure, speed_distribution_figure
        from gostop3.rollout import lane_change_stats
        everything = ScenarioBank(DATA, sorted(split["train"]) + sorted(split["test"]))
        sp = speed_distribution_figure(everything, DOCS / "fig_speed_dist.png")
        lc = lane_change_stats(everything, SimConfig())
        behaviour_distribution_figure(everything, SimConfig(), lc, DOCS / "fig_behaviour_dist.png")
        with open(DOCS / "dist_stats.json", "w") as f:
            json.dump({"lane_changes_20s": lc, **sp}, f, indent=1)
        print("분포 그림 저장: docs/fig_speed_dist.png, docs/fig_behaviour_dist.png, docs/dist_stats.json")
    elif args.command == "evaluate":
        result, _, _ = evaluate(load_policies(list(RULES)), subset=args.subset, out=RUNS / f"eval_rules_{args.subset}.json")
        failure_review(result, CONTROL_GROUP, "gap_seeker", RUNS / "failure_review_gap_seeker.csv")
    elif args.command == "ppo":
        import torch
        from gostop3.ppo import ActorCritic, train_ppo
        from gostop3.safety import shielded_policy
        from gostop3.viz import plot_learning
        out = ROOT / args.out
        if out.exists() and not args.overwrite:
            raise SystemExit(f"{out.name} 이 이미 있습니다. 재학습은 --overwrite 를 지정하세요.")
        dev = args.device if torch.cuda.is_available() else "cpu"
        cfg = SimConfig()
        tr = ScenarioBank(DATA, sorted(split["train"]), dev)
        print(f"PPO: 학습 {tr.S}개 (평가 세트는 gate 전에는 쓰지 않음), 장치 {dev}, 예산 {args.steps / 1e6:.1f}M 스텝, "
              f"안전 규칙 {'학습+평가' if args.mask_train else '평가만'}")
        init_model = None
        if args.init:
            init_model, _ = ActorCritic.load(ROOT / args.init, device=dev)
        else:
            init_model = ActorCritic.for_cfg(cfg, hidden=args.hidden, layers=args.layers)

        def eval_fn(model):
            fn = shielded_policy(model, cfg)                # the candidate is PPO + safety rule
            o = {}
            for key, bank in (("train", tr),):          # design doc: the test set is not used before the gate
                r = run_episodes(bank, fn, np.arange(bank.S), cfg, seed=args.seed if args.fixed_draws else 0)
                o[key] = {m: round(float(np.nanmean(r[m])), 4)
                          for m in ("success", "score", "at_fault", "collision", "danger", "reached", "missed", "time_eff")}
            return o

        model, hist = train_ppo(tr, cfg, model=init_model, envs=args.envs, rollout=args.rollout,
                                total_steps=int(args.steps), eval_every=args.eval_every, eval_fn=eval_fn,
                                seed=args.seed, ent_coef=args.ent, lr=args.lr, critic_warmup=args.critic_warmup,
                                mask_train=args.mask_train, fresh_draws=not args.fixed_draws)
        model.save(out, sim_cfg=cfg, extra={"kind": "ppo", "steps": hist["steps_total"], "minutes": hist["minutes"],
                                            "data_seed": tr.data_seed, "seed": args.seed, "init": args.init,
                                            "mask_train": bool(args.mask_train),
                                            "fixed_draws": bool(args.fixed_draws)})
        with open(out.with_suffix(".log.json"), "w") as f:
            json.dump(hist, f)
        plot_learning(hist, out.with_name(out.stem + "_learning.png"))
        print("저장:", out.relative_to(ROOT))
    elif args.command == "grpo":
        import torch
        from gostop3.grpo import train_grpo
        from gostop3.ppo import ActorCritic
        from gostop3.safety import shielded_policy
        out = ROOT / args.out
        if out.exists() and not args.overwrite:
            raise SystemExit(f"{out.name} 이 이미 있습니다. 재학습은 --overwrite 를 지정하세요.")
        dev = args.device if torch.cuda.is_available() else "cpu"
        cfg = SimConfig()
        tr = ScenarioBank(DATA, sorted(split["train"]), dev)
        print(f"GRPO: 학습 {tr.S}개, 장치 {dev}, 예산 {args.steps / 1e6:.1f}M 스텝, 그룹 {args.scenarios}x{args.group}, "
              f"안전 규칙 {'학습+평가' if args.mask_train else '평가만'}, 초기화 {args.init or '없음'}")
        init_model = ActorCritic.load(ROOT / args.init, device=dev)[0] if args.init else None

        def eval_fn(model):
            r = run_episodes(tr, shielded_policy(model, cfg), np.arange(tr.S), cfg)
            return {"train": {m: round(float(np.nanmean(r[m])), 4)
                              for m in ("success", "score", "at_fault", "collision", "danger", "reached", "missed", "time_eff")}}

        model, hist = train_grpo(tr, cfg, model=init_model, scenarios=args.scenarios, group=args.group,
                                 total_steps=int(args.steps), lr=args.lr, ent_coef=args.ent, kl_coef=args.kl,
                                 eval_every=args.eval_every, eval_fn=eval_fn, seed=args.seed, mask_train=args.mask_train)
        model.save(out, sim_cfg=cfg, extra={"kind": "grpo", "steps": hist["steps_total"], "minutes": hist["minutes"],
                                            "data_seed": tr.data_seed, "seed": args.seed, "init": args.init,
                                            "mask_train": bool(args.mask_train)})
        with open(out.with_suffix(".log.json"), "w") as f:
            json.dump(hist, f)
        print("저장:", out.relative_to(ROOT))
    elif args.command == "bc":
        import torch
        from gostop3.bc import train_bc
        from gostop3.rollout import torch_policy
        out = ROOT / args.out
        if out.exists() and not args.overwrite:
            raise SystemExit(f"{out.name} 이 이미 있습니다. 재학습은 --overwrite 를 지정하세요.")
        dev = args.device if torch.cuda.is_available() else "cpu"
        cfg = SimConfig()
        tr = ScenarioBank(DATA, sorted(split["train"]), dev)
        model, hist = train_bc(tr, RULES[args.teacher], cfg, epochs=args.epochs)
        model.save(out, sim_cfg=cfg, extra={"kind": "bc", "teacher": args.teacher, "data_seed": tr.data_seed})
        print("저장:", out.relative_to(ROOT))
    elif args.command == "compare":
        from gostop3.viz import plot_compare
        names = list(RULES)
        model = ROOT / args.model
        if model.exists():
            names.append(str(model))
        else:
            print(f"{model.name} 이 없어 규칙 정책만 비교합니다.")
        result, rows, rows_type = evaluate(load_policies(names, args.device), subset="test",
                                           out=RUNS / "comparison.json", device=args.device)
        plot_compare(rows, RUNS / "comparison.png")
        for cand in result["policies"]:
            if cand not in (CONTROL_GROUP, "never_change"):
                failure_review(result, CONTROL_GROUP, cand, RUNS / f"failure_review_{cand}.csv")
    elif args.command == "failure-gifs":
        failure_gifs(args.policy, ROOT / args.out, limit=args.limit or None)
    elif args.command == "video":
        from gostop3.viz import render_gif
        bank = ScenarioBank(DATA, sorted(split["test"]))
        token = args.token or bank.tokens[0]
        sc = bank.tokens.index(token)
        names = args.policy or [CONTROL_GROUP, "gap_seeker"]
        pols = {k: v[0] for k, v in load_policies(names).items()}
        out = ROOT / (args.out or f"runs/video_{token}.gif")
        render_gif(bank, SimConfig(), pols, sc, out)
        print("영상 저장:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
