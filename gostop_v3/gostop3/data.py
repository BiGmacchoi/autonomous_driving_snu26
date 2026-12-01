"""Loading scenarios into a bank of tensors, so the environment steps all of them at once."""
import json
import os

import numpy as np
import torch

from .synth import FIELDS, SCALARS, TYPES


def read_split(path):
    with open(path) as f:
        return json.load(f)


class ScenarioBank:
    """Stacked scenarios. S scenarios, K vehicle slots (lane -1 = empty slot)."""

    def __init__(self, data_dir, tokens=None, device="cpu"):
        z = np.load(os.path.join(data_dir, "scenarios.npz"))
        all_tokens = [str(t) for t in z["tokens"]]
        if tokens is None:
            idx = np.arange(len(all_tokens))
        else:
            pos = {t: i for i, t in enumerate(all_tokens)}
            idx = np.array([pos[t] for t in tokens], np.int64)
        self.tokens = [all_tokens[i] for i in idx]
        self.S = len(idx)
        self.device = device
        t = lambda a, dt=None: torch.as_tensor(a[idx] if dt is None else a[idx].astype(dt), device=device)
        self.stype = t(z["stype"], np.int64)
        self.stype_name = [TYPES[int(s)] for s in z["stype"][idx]]
        self.n_lanes = t(z["n_lanes"], np.int64)
        self.acc_lane = t(z["acc_lane"], np.int64)
        for k in SCALARS:
            setattr(self, k, t(z[k]))
        self.c_lane = t(z["car_lane"], np.int64)
        self.c_kind = t(z["car_kind"], np.int64)
        self.c_dtype = t(z["car_dtype"], np.int64)
        for f in FIELDS:
            if f not in ("lane", "kind", "dtype"):
                setattr(self, "c_" + f, t(z["car_" + f]))
        self.c_present = self.c_lane >= 0
        self.K = int(self.c_lane.shape[1])
        meta_path = os.path.join(data_dir, "dataset.json")
        self.data_seed = None
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self.data_seed = json.load(f).get("data_seed")


def load_subset(data_dir, split, subset, num=-1, device="cpu"):
    if subset == "all":
        toks = sorted(split["train"]) + sorted(split["test"])
    else:
        toks = sorted(split[subset])
    if num is not None and num >= 0:
        toks = toks[:num]
    return ScenarioBank(data_dir, toks, device)
