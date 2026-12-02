"""A categorical actor-critic and proximal policy optimisation (after minisim/ppo.py).

The actor outputs logits over the 9 discrete actions; the critic is a separate network. Collect
``rollout`` steps in ``envs`` simulators at once, compute generalised advantages, then a few passes
of minibatch gradient steps on the clipped objective.
"""
import time

import numpy as np
import torch
import torch.nn as nn

from .config import SimConfig
from .env import VecEnv
from .obs import obs_dim
from .safety import allowed_actions, masked_logits


def mlp(n_in, n_out, hidden, layers, gain_out=0.01):
    mods, d = [], n_in
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, 2.0 ** 0.5)
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]
        d = hidden
    out = nn.Linear(d, n_out)
    nn.init.orthogonal_(out.weight, gain_out)
    nn.init.zeros_(out.bias)
    mods.append(out)
    return nn.Sequential(*mods)


class ActorCritic(nn.Module):
    def __init__(self, n_obs, n_act, hidden=128, layers=2):
        super().__init__()
        self.hparams = {"n_obs": int(n_obs), "n_act": int(n_act), "hidden": int(hidden),
                        "layers": int(layers)}
        self.actor = mlp(n_obs, n_act, hidden, layers, gain_out=0.01)
        self.critic = mlp(n_obs, 1, hidden, layers, gain_out=1.0)

    def dist(self, obs, ok=None):
        logits = self.actor(obs)
        if ok is not None:                     # the safety rule during training (design doc H1)
            logits = masked_logits(logits, ok)
        return torch.distributions.Categorical(logits=logits)

    def act_greedy(self, obs):
        with torch.no_grad():
            return self.actor(obs).argmax(-1)

    def act(self, obs, ok=None):
        with torch.no_grad():
            d = self.dist(obs, ok)
            a = d.sample()
            return a, d.log_prob(a), self.critic(obs).squeeze(-1)

    def evaluate(self, obs, act, ok=None):
        d = self.dist(obs, ok)
        return d.log_prob(act), d.entropy(), self.critic(obs).squeeze(-1)

    def value(self, obs):
        with torch.no_grad():
            return self.critic(obs).squeeze(-1)

    def save(self, path, sim_cfg=None, extra=None):
        torch.save({"state_dict": self.state_dict(), "hparams": self.hparams,
                    "sim_cfg": (sim_cfg or SimConfig()).to_dict(), "extra": extra or {}}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=True)
        h = ck["hparams"]
        m = cls(h["n_obs"], h["n_act"], h["hidden"], h["layers"])
        m.load_state_dict(ck["state_dict"])
        m.to(device)
        return m, ck

    @classmethod
    def for_cfg(cls, cfg, hidden=128, layers=2):
        return cls(obs_dim(cfg), cfg.n_actions, hidden, layers)


def train_ppo(bank, cfg, model=None, envs=1024, rollout=64, total_steps=10_000_000,
              gamma=0.99, lam=0.95, clip=0.2, passes=4, minibatches=8, lr=3e-4, vf_coef=0.5,
              ent_coef=0.01, max_grad_norm=0.5, critic_warmup=0, eval_every=10, eval_fn=None,
              seed=0, verbose=True, mask_train=False, fresh_draws=True):
    """``fresh_draws=False``: the other drivers' draws are fixed by ``seed`` (every episode of a scenario
    sees the same traffic, e.g. seed 42 as in the expert data).
    ``mask_train``: the policy samples only the actions the safety rule allows (H1); otherwise
    the rule is applied at evaluation only. ``critic_warmup``: during the first that many iterations
    only the critic learns (value loss only), so the initial policy, e.g. a BC policy, stays exactly
    as it is; the actor gets no gradient, not even from the entropy bonus."""
    dev = bank.v0.device
    torch.manual_seed(seed)
    if model is None:
        model = ActorCritic.for_cfg(cfg)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    env = VecEnv(bank, cfg, num_envs=envs, auto_reset=True, seed=seed, fresh_draws=fresh_draws)
    obs = env.reset()
    batch = envs * rollout
    mb = max(1, batch // minibatches)
    hist = {"iter": [], "steps": [], "time": [], "ep_score": [], "ep_at_fault": [],
            "ep_danger": [], "ep_return": [], "loss_pi": [], "loss_v": [], "entropy": [],
            "approx_kl": [], "clip_frac": [], "lr": [], "eval": [],
            "hparams": {"envs": envs, "rollout": rollout, "batch": batch, "gamma": gamma,
                        "lam": lam, "clip": clip, "passes": passes, "minibatches": minibatches,
                        "lr": lr, "vf_coef": vf_coef, "ent_coef": ent_coef,
                        "max_grad_norm": max_grad_norm, "total_steps": int(total_steps),
                        "critic_warmup": critic_warmup, "seed": seed, "hidden": model.hparams["hidden"],
                        "layers": model.hparams["layers"], "mask_train": bool(mask_train),
                        "fresh_draws": bool(fresh_draws)}}
    D = obs.shape[1]
    b_obs = torch.zeros(rollout, envs, D, device=dev)
    b_act = torch.zeros(rollout, envs, dtype=torch.long, device=dev)
    b_logp = torch.zeros(rollout, envs, device=dev)
    b_val = torch.zeros(rollout, envs, device=dev)
    b_rew = torch.zeros(rollout, envs, device=dev)
    b_done = torch.zeros(rollout, envs, device=dev)
    b_ok = torch.ones(rollout, envs, cfg.n_actions, dtype=torch.bool, device=dev)
    steps, it, t0 = 0, 0, time.time()
    g = torch.Generator().manual_seed(seed + 1)
    while steps < total_steps:
        it += 1
        frac = min(1.0, steps / total_steps)
        lr_now = lr * (1.0 - frac)
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        ep_s, ep_f, ep_d, ep_r = [], [], [], []
        for n in range(rollout):
            b_obs[n] = obs
            ok = allowed_actions(obs, cfg) if mask_train else None
            if ok is not None:
                b_ok[n] = ok
            a, lp, vl = model.act(obs, ok)
            b_act[n], b_logp[n], b_val[n] = a, lp, vl
            obs, r, done, info = env.step(a)
            b_rew[n] = r
            b_done[n] = done.to(torch.float32)
            if "episode" in info:
                ep = info["episode"]
                ep_s.append(ep["score"].cpu().numpy())
                ep_f.append(ep["at_fault"].cpu().numpy())
                ep_d.append(ep["danger"].cpu().numpy())
                ep_r.append(ep["return"].cpu().numpy())
        steps += batch
        with torch.no_grad():
            last_val = model.value(obs)
        adv = torch.zeros_like(b_rew)
        running = torch.zeros(envs, device=dev)
        for n in reversed(range(rollout)):
            nv = last_val if n == rollout - 1 else b_val[n + 1]
            nonterm = 1.0 - b_done[n]
            delta = b_rew[n] + gamma * nv * nonterm - b_val[n]
            running = delta + gamma * lam * nonterm * running
            adv[n] = running
        ret = adv + b_val
        f_obs, f_act = b_obs.reshape(-1, D), b_act.reshape(-1)
        f_logp, f_adv, f_ret = b_logp.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        f_ok = b_ok.reshape(-1, cfg.n_actions)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        stats = {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0, "approx_kl": 0.0,
                 "clip_frac": 0.0, "n": 0}
        policy_frozen = it <= critic_warmup
        for _ in range(passes):
            perm = torch.randperm(batch, generator=g).to(dev)
            for a_ in range(0, batch, mb):
                j = perm[a_:a_ + mb]
                lp, ent, vpred = model.evaluate(f_obs[j], f_act[j], f_ok[j] if mask_train else None)
                ratio = (lp - f_logp[j]).exp()
                un = ratio * f_adv[j]
                cl = ratio.clamp(1 - clip, 1 + clip) * f_adv[j]
                loss_pi = -torch.min(un, cl).mean()
                loss_v = ((vpred - f_ret[j]) ** 2).mean()
                if policy_frozen:                       # warm-up: no actor term at all (the entropy bonus too)
                    loss = vf_coef * loss_v
                else:                                   # same expression and order as before the fix
                    loss = vf_coef * loss_v - ent_coef * ent.mean() + loss_pi
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()
                with torch.no_grad():
                    stats["loss_pi"] += float(loss_pi)
                    stats["loss_v"] += float(loss_v)
                    stats["entropy"] += float(ent.mean())
                    stats["approx_kl"] += float((f_logp[j] - lp).mean())
                    stats["clip_frac"] += float(((ratio - 1).abs() > clip).float().mean())
                    stats["n"] += 1
        nrm = max(1, stats["n"])
        hist["iter"].append(it)
        hist["steps"].append(steps)
        hist["time"].append(round(time.time() - t0, 2))
        hist["lr"].append(lr_now)
        for k in ("loss_pi", "loss_v", "entropy", "approx_kl", "clip_frac"):
            hist[k].append(stats[k] / nrm)
        cat = lambda L: float(np.concatenate(L).mean()) if L else float("nan")
        hist["ep_score"].append(cat(ep_s))
        hist["ep_at_fault"].append(cat(ep_f))
        hist["ep_danger"].append(cat(ep_d))
        hist["ep_return"].append(cat(ep_r))
        if verbose:
            print(f"  it {it:4d}  {steps / 1e6:6.2f}M  {hist['time'][-1] / 60:5.1f}min  "
                  f"score {hist['ep_score'][-1]:.3f}  at-fault {hist['ep_at_fault'][-1]:.3f}  "
                  f"danger {hist['ep_danger'][-1]:.3f}  return {hist['ep_return'][-1]:.3f}  "
                  f"ent {hist['entropy'][-1]:.3f}  lr {lr_now:.2e}", flush=True)
        if eval_fn is not None and eval_every and it % eval_every == 0:
            ev = eval_fn(model)
            hist["eval"].append([steps, it, ev])
            if verbose:
                parts = "  ".join(f"{k} score {v['score']:.3f} at-fault {v['at_fault']:.3f} "
                                  f"danger {v['danger']:.3f}" for k, v in ev.items())
                print(f"    eval  {parts}", flush=True)
    hist["iters_run"] = it
    hist["steps_total"] = steps
    hist["minutes"] = (time.time() - t0) / 60
    return model, hist
