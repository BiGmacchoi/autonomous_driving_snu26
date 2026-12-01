"""Synthetic GoStop V3 scenarios: reach the exit from the leftmost lane of a three-lane road.

The ego starts in lane 0 (leftmost) at x = 0. Lane 2 (rightmost) is the exit lane: from x = 200 m
on it is separated from the two main lanes, so the ego must be settled in it when it passes that
point. Lanes are
numbered from the left. Five situations (fixed by the team on 2026-11-10):

  A  free      light traffic, few lane changes
  B  jam       lanes 1 and 2 are congested from ``x_jam`` on; every queued driver is one of three
               types, each with probability 1/3: LEAVE (tries to get out of the queue to the left),
               YIELD (opens the gap in front of it for an ego waiting alongside), COMPETE (closes
               that gap). Lane 0 flows freely.
  C  accident  a stretch of lane 1 or lane 2 (``acc_x`` to ``acc_end``) is filled with stopped
               vehicles; the lane is usable again behind the stretch (always before the exit point).
               Traffic in that lane ahead of it has to leave.
  D  cctv      medium traffic; from ``x_cctv`` to the exit point nobody may change lanes.
               The ego learns of the zone only at ``x_notice``; the other drivers know it.
  E  platoon   a long platoon of slow 12 m trucks occupies lane 1 and never changes lanes; at the
               start its head is before the exit point

Every vehicle follows an intelligent driver model (IDM) and reacts to the ego after a 1 s human
reaction time; cars (not trucks, not stopped vehicles) change lanes with a per-second probability
when their own safety check passes. All x are vehicle centres relative to the ego's start.
A scenario is one row of a few scalars plus up to ``K`` vehicles, so the dataset is one ``.npz``.
"""
import json
import os

import numpy as np

TYPES = ("free", "jam", "accident", "cctv", "platoon")
TYPE_LABEL_KO = {"free": "A 원활", "jam": "B 정체", "accident": "C 사고 차로",
                 "cctv": "D 단속 구간", "platoon": "E 저속 군집"}
TYPE_LABEL_EN = {"free": "A Free flow", "jam": "B Congestion", "accident": "C Accident in lane 2",
                 "cctv": "D CCTV zone", "platoon": "E Slow platoon"}
TYPE_LETTER = {t: TYPE_LABEL_KO[t][0] for t in TYPES}
PER_TYPE_TRAIN, PER_TYPE_TEST = 300, 100                    # team decision: 100 test scenarios per situation
DEFAULT_COUNTS = {t: PER_TYPE_TRAIN + PER_TYPE_TEST for t in TYPES}
KIND_CAR, KIND_TRUCK, KIND_STOPPED = 0, 1, 2
KIND_LABEL_KO = {KIND_CAR: "승용차", KIND_TRUCK: "대형차", KIND_STOPPED: "사고 정차 차량"}
DTYPE_NORMAL, DTYPE_LEAVE, DTYPE_YIELD, DTYPE_COMPETE = 0, 1, 2, 3
DTYPE_LABEL_KO = {DTYPE_NORMAL: "일반", DTYPE_LEAVE: "이탈", DTYPE_YIELD: "양보", DTYPE_COMPETE: "경쟁"}
DTYPE_LABEL_EN = {DTYPE_NORMAL: "normal", DTYPE_LEAVE: "leave", DTYPE_YIELD: "yield", DTYPE_COMPETE: "compete"}
K_MAX = 96
CAR_L, CAR_W, TRUCK_L, TRUCK_W = 4.5, 1.9, 12.0, 2.5
LANE_W = 3.5

# ---- common (uniform ranges unless stated)
N_LANES = 3
X_EXIT = 200.0                  # the exit point: lane 2 is separated from lanes 0-1 from here on [m], fixed
V0 = (15.0, 22.0)               # ego speed [m/s]
WINDOW = (-80.0, 120.0)         # vehicles are placed from WINDOW[0] to x_exit + WINDOW[1]
EGO_CLEAR = 30.0                # no vehicle in lane 0 within this distance of the ego at the start
# free-flow desired speed by lane counted from the right: rightmost first [m/s]
V_LANE_FROM_RIGHT = ((14.0, 17.0), (16.0, 19.0), (18.0, 21.0))
V_JITTER = 1.0                  # per-vehicle desired-speed jitter around the lane's draw [m/s]
OTHER_P_LC = 0.03               # lane-change attempts per second per car where nothing else is said

# ---- per situation
FREE_SPACING = (60.0, 120.0)    # bumper gap between successive vehicles in a lane [m]
FREE_P_LC = 0.02
JAM_X = (60.0, 140.0)           # the congestion (tail of the queue in lanes 1 and 2) starts here
JAM_V = (5.0, 10.0)             # speed inside the congestion (+-1 m/s per vehicle)
JAM_SPACING = (12.0, 24.0)
JAM_P_LC = 0.01                 # random lane changes of queued drivers (LEAVE drivers use CarConfig.leave_p_lc)
JAM_UPSTREAM_SPACING = (40.0, 70.0)   # before the queue, lanes 1 and 2 carry free-flow traffic
JAM_TYPE_P = (1 / 3, 1 / 3, 1 / 3)    # LEAVE, YIELD, COMPETE
ACC_LANES = (1, 2)              # the blocked lane: lane 2 or lane 3 (exit lane) in the team's numbering, 1/2 each
ACC_X = (60.0, 130.0)           # the blocked stretch starts here ...
ACC_LEN = (30.0, 80.0)          # ... and is this long (stopped cars 2.5 m apart)
ACC_END_MAX = 170.0             # the stretch always reopens at least 30 m before the exit point
ACC_STOPPED_GAP = 2.5
ACC_SPACING = (40.0, 80.0)      # traffic in the blocked lane upstream of the stretch
ACC_OTHER_SPACING = (45.0, 90.0)
CCTV_SPACING = (35.0, 70.0)     # medium traffic in all lanes
CCTV_P_LC = 0.03
CCTV_BEFORE_EXIT = (0.0, 60.0)  # the zone starts this much before the exit point ...
CCTV_NOTICE = (60.0, 120.0)     # ... and the ego learns of it this far before the zone starts
PLATOON_LANE = 1
PLATOON_V = (13.0, 16.0)        # platoon speed (+-0.5 m/s per truck)
PLATOON_N = (4, 7)              # trucks in the platoon (inclusive)
PLATOON_GAP = (18.0, 30.0)
PLATOON_HEAD = (120.0, 190.0)   # the first truck's front bumper starts here; the platoon extends backwards,
                                # often to beside or behind the ego (about 100-260 m long)
PLATOON_HEAD_MARGIN = 10.0      # ... so its head is still before the exit point at t = 0
PLATOON_OTHER_SPACING = (45.0, 90.0)

# initial speeds: no vehicle starts too fast to stop behind its leader in the same lane
START_DECEL = 5.0               # braking it must be able to use (the IDM allows up to 6 m/s^2) [m/s^2]
START_S0 = 2.5                  # gap left after stopping [m]
START_REACT = 0.1               # one simulation step before the braking starts [s]

# the control group's threshold, used only to describe the situations
BASELINE_GAP = 10.0


def _lane_v(rng, n_lanes, lane):
    lo, hi = V_LANE_FROM_RIGHT[min(n_lanes - 1 - lane, len(V_LANE_FROM_RIGHT) - 1)]
    return float(rng.uniform(lo, hi))


def _fill(rng, cars, lane, x0, x1, spacing, v_des, v=None, kind=KIND_CAR, p_lc=OTHER_P_LC,
          length=CAR_L, width=CAR_W, avoid_ego=False, jitter=V_JITTER, dtype=None):
    """Place vehicles one after another from x0 to x1 with bumper gaps drawn from ``spacing``.
    ``v_des`` is a number (lane speed) or a callable; initial speed is ``v`` or the desired one.
    ``dtype`` is a driver type or a callable drawing one. Returns the position just behind which
    the next vehicle of the lane may be placed."""
    x = x0 + float(rng.uniform(0.0, spacing[1]))
    last = x0
    while x < x1:
        vd = (v_des() if callable(v_des) else v_des) + float(rng.uniform(-jitter, jitter))
        vd = max(vd, 2.0)
        if not (avoid_ego and abs(x) < EGO_CLEAR + 0.5 * (length + CAR_L)):
            dt_ = DTYPE_NORMAL if dtype is None else (dtype() if callable(dtype) else dtype)
            cars.append(dict(lane=lane, x=x, v=(vd if v is None else v), vdes=vd, length=length,
                             width=width, p_lc=p_lc, kind=kind, dtype=dt_))
        last = x + 0.5 * length
        x += length + float(rng.uniform(*spacing))
    return last


def _cap_start_speeds(cars):
    """Lower the initial speed of any vehicle that could not stop behind its leader in the same lane
    braking at START_DECEL (e.g. free-flow traffic placed just behind the tail of a queue). Only
    initial speeds change; desired speeds and positions stay as drawn."""
    for lane in {c["lane"] for c in cars}:
        row = sorted((c for c in cars if c["lane"] == lane), key=lambda c: -c["x"])   # front first
        for lead, foll in zip(row, row[1:]):
            gap = (lead["x"] - foll["x"]) - 0.5 * (lead["length"] + foll["length"]) - START_S0
            if foll["v"] <= lead["v"]:
                continue
            # largest closing speed dv with dv * START_REACT + dv^2 / (2 START_DECEL) <= gap
            a, r = START_DECEL, START_REACT
            dv_max = max(0.0, -a * r + float(np.sqrt((a * r) ** 2 + 2.0 * a * max(gap, 0.0))))
            foll["v"] = min(foll["v"], lead["v"] + dv_max)


def make_scenario(stype, rng):
    """One scenario as a dict of plain numbers plus a list of vehicles."""
    n = N_LANES
    v0 = float(rng.uniform(*V0))
    x_exit = X_EXIT
    lo, hi = WINDOW[0], x_exit + WINDOW[1]
    right = n - 1
    acc_lane, acc_x, acc_end, x_jam = -1, float("nan"), float("nan"), float("nan")
    x_cctv, x_notice = float("nan"), float("nan")
    cars = []
    lane_v = {L: _lane_v(rng, n, L) for L in range(n)}

    if stype == "free":                                           # nobody alongside the ego at the start
        for L in range(n):
            _fill(rng, cars, L, lo, hi, FREE_SPACING, lane_v[L], p_lc=FREE_P_LC, avoid_ego=(L <= 1))
    elif stype == "jam":
        x_jam = float(rng.uniform(*JAM_X))
        v_jam = float(rng.uniform(*JAM_V))
        draw_type = lambda: int(rng.choice([DTYPE_LEAVE, DTYPE_YIELD, DTYPE_COMPETE], p=JAM_TYPE_P))
        for L in range(n):
            if L >= 1:
                end = _fill(rng, cars, L, lo, x_jam, JAM_UPSTREAM_SPACING, lane_v[L], p_lc=OTHER_P_LC)
                _fill(rng, cars, L, max(x_jam, end + JAM_SPACING[0]), hi, JAM_SPACING, v_jam,
                      p_lc=JAM_P_LC, dtype=draw_type)
            else:
                _fill(rng, cars, L, lo, hi, FREE_SPACING, lane_v[L], p_lc=FREE_P_LC, avoid_ego=True)
    elif stype == "accident":
        acc_lane = int(rng.choice(ACC_LANES))
        acc_x = float(rng.uniform(*ACC_X))
        acc_end = min(acc_x + float(rng.uniform(*ACC_LEN)), ACC_END_MAX)
        for L in range(n):
            if L == acc_lane:
                _fill(rng, cars, L, lo, acc_x - 40.0, ACC_SPACING, lane_v[L], p_lc=OTHER_P_LC)
                x = acc_x + 0.5 * CAR_L
                while x + 0.5 * CAR_L <= acc_end + 1e-6:
                    cars.append(dict(lane=L, x=x, v=0.0, vdes=0.0, length=CAR_L, width=CAR_W,
                                     p_lc=0.0, kind=KIND_STOPPED, dtype=DTYPE_NORMAL))
                    x += CAR_L + ACC_STOPPED_GAP
                _fill(rng, cars, L, acc_end + 60.0, hi, ACC_OTHER_SPACING, lane_v[L], p_lc=OTHER_P_LC)
            else:
                _fill(rng, cars, L, lo, hi, ACC_OTHER_SPACING, lane_v[L], p_lc=OTHER_P_LC,
                      avoid_ego=(L == 0))
    elif stype == "cctv":
        x_cctv = x_exit - float(rng.uniform(*CCTV_BEFORE_EXIT))
        x_notice = x_cctv - float(rng.uniform(*CCTV_NOTICE))
        for L in range(n):
            _fill(rng, cars, L, lo, hi, CCTV_SPACING, lane_v[L], p_lc=CCTV_P_LC, avoid_ego=(L == 0))
    elif stype == "platoon":
        v_p = float(rng.uniform(*PLATOON_V))
        n_t = int(rng.integers(PLATOON_N[0], PLATOON_N[1] + 1))
        gaps = [float(rng.uniform(*PLATOON_GAP)) for _ in range(n_t - 1)]
        head = float(rng.uniform(PLATOON_HEAD[0], min(PLATOON_HEAD[1], x_exit - PLATOON_HEAD_MARGIN)))
        x = head - 0.5 * TRUCK_L
        for j in range(n_t):
            cars.append(dict(lane=PLATOON_LANE, x=x, v=v_p + float(rng.uniform(-0.5, 0.5)),
                             vdes=v_p + float(rng.uniform(-0.5, 0.5)), length=TRUCK_L, width=TRUCK_W,
                             p_lc=0.0, kind=KIND_TRUCK, dtype=DTYPE_NORMAL))
            if j < n_t - 1:
                x -= TRUCK_L + gaps[j]
        rear = x
        for L in range(n):
            if L == PLATOON_LANE:
                _fill(rng, cars, L, lo, rear - 0.5 * TRUCK_L - 25.0, PLATOON_OTHER_SPACING, lane_v[L], p_lc=OTHER_P_LC)
                _fill(rng, cars, L, head + 40.0, hi, PLATOON_OTHER_SPACING, lane_v[L], p_lc=OTHER_P_LC)
            else:
                _fill(rng, cars, L, lo, hi, PLATOON_OTHER_SPACING, lane_v[L], p_lc=OTHER_P_LC, avoid_ego=(L == 0))
    else:
        raise ValueError(stype)

    if len(cars) > K_MAX:                                         # keep the nearest to the ego's path
        cars.sort(key=lambda c: abs(c["x"] - 0.5 * x_exit))
        cars = cars[:K_MAX]
    _cap_start_speeds(cars)
    moving_right = [c["v"] for c in cars if c["lane"] == right and c["kind"] != KIND_STOPPED]
    v_ref = min(v0, float(np.mean(moving_right))) if moving_right else v0
    return {"stype": stype, "n_lanes": n, "v0": v0, "x_exit": x_exit, "acc_lane": acc_lane,
            "acc_x": acc_x, "acc_end": acc_end, "x_jam": x_jam, "x_cctv": x_cctv, "x_notice": x_notice,
            "v_ref": v_ref, "cars": cars}


FIELDS = ("lane", "x", "v", "vdes", "length", "width", "p_lc", "kind", "dtype")
SCALARS = ("v0", "x_exit", "acc_x", "acc_end", "x_jam", "x_cctv", "x_notice", "v_ref")


def generate(out_dir, counts=None, seed=15500512, verbose=True):
    """Write ``scenarios.npz`` and ``dataset.json``. Returns the token list."""
    counts = dict(counts or DEFAULT_COUNTS)
    os.makedirs(out_dir, exist_ok=True)
    order = []
    for ty in TYPES:
        order += [ty] * counts.get(ty, 0)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    S = len(order)
    prefix = f"gostop3_s{seed}"
    scen = [make_scenario(ty, np.random.default_rng(seed * 1_000_003 + i)) for i, ty in enumerate(order)]
    K = max(len(d["cars"]) for d in scen)
    tokens = [f"{prefix}_{i:05d}" for i in range(S)]
    scal = {k: np.array([d[k] for d in scen], np.float32) for k in SCALARS}
    stype = np.array([TYPES.index(d["stype"]) for d in scen], np.int8)
    n_lanes = np.array([d["n_lanes"] for d in scen], np.int8)
    acc_lane = np.array([d["acc_lane"] for d in scen], np.int8)
    car = {f: np.zeros((S, K), np.float32) for f in FIELDS}
    car["lane"] = np.full((S, K), -1, np.int8)
    car["kind"] = np.zeros((S, K), np.int8)
    car["dtype"] = np.zeros((S, K), np.int8)
    for i, d in enumerate(scen):
        for k, c in enumerate(d["cars"]):
            for f in FIELDS:
                car[f][i, k] = c[f]
    np.savez_compressed(os.path.join(out_dir, "scenarios.npz"), tokens=np.array(tokens), stype=stype,
                        n_lanes=n_lanes, acc_lane=acc_lane, **scal,
                        **{"car_" + f: car[f] for f in FIELDS})
    meta = {"data_seed": int(seed), "num": S, "version": "V3", "K": int(K),
            "counts": {t: int(sum(1 for o in order if o == t)) for t in TYPES},
            "generator": "gostop3.synth"}
    with open(os.path.join(out_dir, "dataset.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if verbose:
        print(f"  {S} scenarios written to {out_dir}: {meta['counts']}, up to {K} vehicles each")
    return tokens


def make_split(data_dir, train=PER_TYPE_TRAIN * len(TYPES), test=PER_TYPE_TEST * len(TYPES), seed=0):
    """A stratified train/test split by situation. Writes ``split.json``."""
    z = np.load(os.path.join(data_dir, "scenarios.npz"))
    tokens, stype = [str(t) for t in z["tokens"]], z["stype"]
    rng = np.random.default_rng(seed)
    tr, te = [], []
    groups = [[i for i in range(len(tokens)) if stype[i] == ty] for ty in range(len(TYPES))]
    exact = [len(g) * test / (train + test) for g in groups]
    n_tes = [int(x) for x in exact]
    for j in sorted(range(len(groups)), key=lambda j: exact[j] - n_tes[j], reverse=True):
        if sum(n_tes) >= test:
            break
        n_tes[j] += 1
    for idx, n_te in zip(groups, n_tes):
        rng.shuffle(idx)
        te += [tokens[i] for i in idx[:n_te]]
        tr += [tokens[i] for i in idx[n_te:]]
    tr, te = sorted(tr)[:train], sorted(te)[:test]
    with open(os.path.join(data_dir, "dataset.json")) as f:
        data_seed = json.load(f)["data_seed"]
    split = {"meta": {"data_seed": data_seed, "split_seed": seed}, "train": tr, "test": te}
    with open(os.path.join(data_dir, "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    return split
