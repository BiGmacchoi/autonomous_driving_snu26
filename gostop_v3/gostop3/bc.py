"""Behaviour cloning of a rule policy, to initialise PPO.

The teacher (a rule from ``policies.py``) is rolled out in closed loop on the training scenarios;
to visit the states a learner will reach, a fraction ``eps`` of the executed actions is random
while the *teacher's* action is always the label (DAgger-style collection in one pass). The actor
is trained with cross-entropy; the critic is left untouched, so PPO should start with a critic
warm-up.
"""
import numpy as np
import torch

from .env import VecEnv
from .ppo import ActorCritic


def collect(bank, teacher, cfg, episodes_per_scenario=2, eps=0.15, seed=0, device=None):
    dev = device or bank.v0.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    X, Y = [], []
    for rep in range(episodes_per_scenario):
        env = VecEnv(bank, cfg, auto_reset=False, seed=seed + rep)
        obs = env.reset()
        for _ in range(cfg.steps + 1):
            if not bool(env.alive.any()):
                break
            with torch.no_grad():
                a_t = teacher(obs, env)
            live = env.alive.clone()
            X.append(obs[live].cpu()); Y.append(a_t[live].cpu())
            noise = torch.rand(a_t.shape[0], generator=gen) < eps
            rnd = torch.randint(cfg.n_actions, a_t.shape, generator=gen)
            a_exec = torch.where(noise.to(dev), rnd.to(dev), a_t)
            obs, _, _, _ = env.step(a_exec)
    return torch.cat(X), torch.cat(Y)


def train_bc(bank, teacher, cfg, epochs=20, batch=4096, lr=1e-3, eps=0.15, seed=0, verbose=True):
    dev = bank.v0.device
    torch.manual_seed(seed)
    X, Y = collect(bank, teacher, cfg, eps=eps, seed=seed)
    X, Y = X.to(dev), Y.to(dev)
    model = ActorCritic.for_cfg(cfg).to(dev)
    opt = torch.optim.Adam(model.actor.parameters(), lr=lr)
    n = len(X)
    g = torch.Generator().manual_seed(seed)
    hist = {"rows": int(n), "loss": [], "acc": []}
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        tot, correct = 0.0, 0
        for i in range(0, n, batch):
            j = perm[i:i + batch]
            logits = model.actor(X[j])
            loss = torch.nn.functional.cross_entropy(logits, Y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
            correct += int((logits.argmax(-1) == Y[j]).sum())
        hist["loss"].append(tot / n); hist["acc"].append(correct / n)
        if verbose:
            print(f"  epoch {ep + 1:3d}  loss {tot / n:.4f}  acc {correct / n:.4f}", flush=True)
    return model, hist
