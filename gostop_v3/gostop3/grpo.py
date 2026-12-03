"""GRPO (group relative policy optimisation) for the GoStop environment, as a baseline to PPO.

No critic. Every iteration draws ``scenarios`` training scenarios and plays each ``group`` times with
the SAME traffic draws (one shared per-episode salt per group), so the episodes of a group differ only
through the policy's own action sampling. Each episode's return is turned into an advantage relative
to its group, (R - mean_group) / (std_group + eps), and every step of the episode gets that advantage.
The actor is updated with the PPO clipped surrogate on those advantages, plus an entropy bonus and a
KL penalty to the frozen initial policy (the reference, e.g. the BC policy). The same safety-rule mask
as PPO is used when ``mask_train``. ``total_steps`` counts live environment steps, as in PPO.
"""
import copy
import time

import numpy as np
import torch

from .env import VecEnv
from .ppo import ActorCritic
from .safety import allowed_actions, masked_logits


def train_grpo(bank, cfg, model=None, scenarios=64, group=8, total_steps=20_000_000, lr=1e-4, clip=0.2,
               passes=4, minibatches=8, ent_coef=0.01, kl_coef=0.01, max_grad_norm=0.5, eval_every=10,
               eval_fn=None, seed=0, verbose=True, mask_train=True):
    dev = bank.v0.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if model is None:
        model = ActorCritic.for_cfg(cfg)
    model.to(dev)
    ref = copy.deepcopy(model.actor).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.actor.parameters(), lr=lr, eps=1e-5)
    N = scenarios * group
    T = cfg.steps + 1
    hist = {"iter": [], "steps": [], "time": [], "ep_score": [], "ep_at_fault": [], "ep_danger": [],
            "ep_return": [], "loss_pi": [], "kl_ref": [], "entropy": [], "approx_kl": [], "clip_frac": [],
            "lr": [], "eval": [], "frac_zero_adv": [],
            "hparams": {"algo": "grpo", "scenarios": scenarios, "group": group, "lr": lr, "clip": clip,
                        "passes": passes, "minibatches": minibatches, "ent_coef": ent_coef, "kl_coef": kl_coef,
                        "max_grad_norm": max_grad_norm, "total_steps": int(total_steps), "seed": seed,
                        "hidden": model.hparams["hidden"], "layers": model.hparams["layers"],
                        "mask_train": bool(mask_train)}}
    D = None
    steps, it, t0 = 0, 0, time.time()
    salt_next = 1_000_003 + 1_000_000 * seed            # never 0 (0 = the evaluation draws)
    while steps < total_steps:
        it += 1
        lr_now = lr * (1.0 - min(1.0, steps / total_steps))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        # ---- roll out: scenarios x group, identical draws inside a group
        sc = rng.integers(0, bank.S, scenarios)
        ids = np.repeat(sc, group)
        env = VecEnv(bank, cfg, num_envs=N, scenario_ids=ids, auto_reset=False, seed=seed)
        obs = env.reset(ids)
        env.salt[:] = torch.as_tensor(np.repeat(salt_next + np.arange(scenarios), group), device=dev)
        salt_next += scenarios
        obs = env.observe()
        D = obs.shape[1]
        b_obs = torch.zeros(T, N, D, device=dev)
        b_act = torch.zeros(T, N, dtype=torch.long, device=dev)
        b_logp = torch.zeros(T, N, device=dev)
        b_ok = torch.ones(T, N, cfg.n_actions, dtype=torch.bool, device=dev)
        b_live = torch.zeros(T, N, dtype=torch.bool, device=dev)
        R = torch.zeros(N, device=dev)
        score = np.full(N, np.nan); fault = np.full(N, np.nan); danger = np.full(N, np.nan)
        for t in range(T):
            if not bool(env.alive.any()):
                break
            ok = allowed_actions(obs, cfg) if mask_train else None
            with torch.no_grad():
                d = model.dist(obs, ok)
                a = d.sample()
            b_obs[t], b_act[t], b_logp[t], b_live[t] = obs, a, d.log_prob(a), env.alive
            if ok is not None:
                b_ok[t] = ok
            obs, _, _, info = env.step(a)
            if "episode" in info:
                ep = info["episode"]
                j = ep["env_index"]
                R[j] = ep["return"]
                jn = j.cpu().numpy()
                score[jn] = ep["score"].cpu().numpy(); fault[jn] = ep["at_fault"].cpu().numpy()
                danger[jn] = ep["danger"].cpu().numpy()
        Tn = t + 1 if bool(env.alive.any()) else t
        del env
        Rg = R.view(scenarios, group)
        adv_ep = ((Rg - Rg.mean(1, keepdim=True)) / (Rg.std(1, keepdim=True) + 1e-6)).reshape(N)
        live = b_live[:Tn].reshape(-1)
        f_obs = b_obs[:Tn].reshape(-1, D)[live]
        f_act = b_act[:Tn].reshape(-1)[live]
        f_logp = b_logp[:Tn].reshape(-1)[live]
        f_ok = b_ok[:Tn].reshape(-1, cfg.n_actions)[live]
        f_adv = adv_ep[None, :].expand(Tn, N).reshape(-1)[live]
        n = int(live.sum())
        steps += n
        # ---- update
        mb = max(1, n // minibatches)
        st = {"loss_pi": 0.0, "kl_ref": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "n": 0}
        for _ in range(passes):
            perm = torch.randperm(n, device=dev)
            for a_ in range(0, n, mb):
                j = perm[a_:a_ + mb]
                lg = model.actor(f_obs[j])
                okj = f_ok[j] if mask_train else None
                if okj is not None:
                    lg = masked_logits(lg, okj)
                dist = torch.distributions.Categorical(logits=lg)
                lp = dist.log_prob(f_act[j])
                ratio = (lp - f_logp[j]).exp()
                loss_pi = -torch.min(ratio * f_adv[j], ratio.clamp(1 - clip, 1 + clip) * f_adv[j]).mean()
                with torch.no_grad():
                    lr_ = ref(f_obs[j])
                    if okj is not None:
                        lr_ = masked_logits(lr_, okj)
                    lp_ref = torch.distributions.Categorical(logits=lr_).log_prob(f_act[j])
                kl = ((lp_ref - lp).exp() - (lp_ref - lp) - 1.0).mean()          # k3 estimator of KL(pi || ref)
                ent = dist.entropy().mean()
                loss = loss_pi + kl_coef * kl - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.actor.parameters(), max_grad_norm)
                opt.step()
                with torch.no_grad():
                    st["loss_pi"] += float(loss_pi); st["kl_ref"] += float(kl); st["entropy"] += float(ent)
                    st["approx_kl"] += float((f_logp[j] - lp).mean())
                    st["clip_frac"] += float(((ratio - 1).abs() > clip).float().mean()); st["n"] += 1
        nrm = max(1, st["n"])
        hist["iter"].append(it); hist["steps"].append(steps); hist["time"].append(round(time.time() - t0, 2))
        hist["lr"].append(lr_now)
        for k in ("loss_pi", "kl_ref", "entropy", "approx_kl", "clip_frac"):
            hist[k].append(st[k] / nrm)
        hist["ep_score"].append(float(np.nanmean(score))); hist["ep_at_fault"].append(float(np.nanmean(fault)))
        hist["ep_danger"].append(float(np.nanmean(danger))); hist["ep_return"].append(float(R.mean()))
        hist["frac_zero_adv"].append(float((Rg.std(1) < 1e-6).float().mean()))
        if verbose:
            print(f"  it {it:4d}  {steps / 1e6:6.2f}M  {hist['time'][-1] / 60:5.1f}min  score {hist['ep_score'][-1]:.3f}  "
                  f"at-fault {hist['ep_at_fault'][-1]:.3f}  danger {hist['ep_danger'][-1]:.3f}  "
                  f"return {hist['ep_return'][-1]:.3f}  ent {hist['entropy'][-1]:.3f}  kl_ref {hist['kl_ref'][-1]:.4f}  "
                  f"groups w/o signal {hist['frac_zero_adv'][-1]:.2f}  lr {lr_now:.2e}", flush=True)
        if eval_fn is not None and eval_every and it % eval_every == 0:
            ev = eval_fn(model)
            hist["eval"].append([steps, it, ev])
            if verbose:
                parts = "  ".join(f"{k} score {v['score']:.3f} at-fault {v['at_fault']:.3f} danger {v['danger']:.3f}"
                                  for k, v in ev.items())
                print(f"    eval  {parts}", flush=True)
    hist["iters_run"] = it
    hist["steps_total"] = steps
    hist["minutes"] = (time.time() - t0) / 60
    return model, hist
