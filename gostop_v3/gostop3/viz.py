"""Drawing: the five V3 situations at t = 0, animated rollouts, comparison charts."""
import os

import numpy as np

from .synth import (DTYPE_COMPETE, DTYPE_LEAVE, DTYPE_YIELD, KIND_CAR, KIND_STOPPED, KIND_TRUCK,
                    TYPE_LABEL_KO, TYPES)

EGO_COLOUR = "#3755a6"
CAR_COLOUR = (0.62, 0.68, 0.78)
TRUCK_COLOUR = (0.45, 0.50, 0.58)
STOPPED_COLOUR = "#c0392b"
ROAD = (0.88, 0.88, 0.88)
EXIT_COLOUR = "#f3d9a4"
POLICY_LABEL_KO = {"never_change": "차로 유지 (참고선)", "current_gap": "현재 간격 규칙 (대조군)",
                   "projected_gap": "예측 간격 규칙 (참고)", "gap_seeker": "간격 맞춤 규칙 (참고)",
                   "ppo": "학습 플래너 (후보)", "model": "학습 플래너 (후보)"}
KIND_COLOUR = {KIND_CAR: CAR_COLOUR, KIND_TRUCK: TRUCK_COLOUR, KIND_STOPPED: STOPPED_COLOUR}
# validated categorical steps (all-pairs CVD / normal-vision checks pass on a light surface)
DTYPE_COLOUR = {DTYPE_LEAVE: "#eda100", DTYPE_YIELD: "#008300", DTYPE_COMPETE: "#6250d6"}
LANE_COLOUR = ("#2a78d6", "#eb6834", "#1baf7a")          # lane 1, 2, 3
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ORDINAL_BLUE = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
DTYPE_LABEL = {DTYPE_LEAVE: "이탈", DTYPE_YIELD: "양보", DTYPE_COMPETE: "경쟁"}
DTYPE_LABEL_EN = {DTYPE_LEAVE: "leave", DTYPE_YIELD: "yield", DTYPE_COMPETE: "compete"}
TYPE_LABEL_EN = {"free": "A Free flow", "jam": "B Congestion", "accident": "C Accident", "cctv": "D CCTV zone",
                 "platoon": "E Slow platoon"}
# figure wording in Korean (team sheets) and English (design document)
TXT = {
    "ko": dict(exit="출구 지점: 여기부터 본선 2차로 + 분리된 우측 1차로 (옮길 수 없음)", zone="단속 구간(차로 변경 금지) →",
               notice="인지 지점", ego="자차 {v:.0f} m/s", acc="{lane}차로 사고 정차 {a:.0f}–{b:.0f} m", jam="정체 시작 →",
               lane="{k}차로 {v:.0f}", title="{label}  ·  {n}차로  ·  {token}   (차로별 속도 예 [m/s]: {lanes})",
               xlabel="x [m]  (자차 시작점 기준, 진행 방향 →; 세로 축 {asp:g}배 과장)", dtype=DTYPE_LABEL, tlabel=TYPE_LABEL_KO),
    "en": dict(exit="exit point: from here two main lanes + a separated right lane (no crossing)", zone="CCTV zone (no lane change) →",
               notice="notice point", ego="ego {v:.0f} m/s", acc="lane-{lane} accident, stopped {a:.0f}–{b:.0f} m", jam="queue starts →",
               lane="lane {k} {v:.0f}", title="{label}  ·  {token}   (initial lane speeds [m/s]: {lanes})",
               xlabel="x [m]  (from the ego's start, driving direction →; vertical axis exaggerated {asp:g}x)",
               dtype=DTYPE_LABEL_EN, tlabel=TYPE_LABEL_EN),
}


def vehicle_colour(bank, i, k):
    """Grey cars, dark trucks, red stopped vehicles; congested drivers coloured by type."""
    d = int(bank.c_dtype[i, k])
    return DTYPE_COLOUR.get(d, KIND_COLOUR[int(bank.c_kind[i, k])])

_FONT_DONE = False


def setup_korean_font():
    global _FONT_DONE
    if _FONT_DONE:
        return
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        os.path.join(here, "..", "Physical_AI_Student_Kit_PDF_only", "Physical_AI_Student_Kit",
                     "assets", "fonts", "NotoSansCJKkr-Regular.otf"),
    ]
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            rcParams["font.family"] = [name, "DejaVu Sans"]
            break
    rcParams["axes.unicode_minus"] = False
    _FONT_DONE = True


def _box(ax, x, y, yaw, L, W, fc, ec="white", lw=0.6, z=5):
    from matplotlib.patches import Polygon
    c, s = np.cos(yaw), np.sin(yaw)
    px = np.array([L / 2, L / 2, -L / 2, -L / 2])
    py = np.array([W / 2, -W / 2, -W / 2, W / 2])
    pts = np.stack([x + c * px - s * py, y + s * px + c * py], 1)
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z))


def lane_y(cfg, n, i):
    return cfg.road.lane_y(n, i)


def draw_road(ax, cfg, n, x0, x1, x_exit, aspect=3.0, lang="ko", fs=1.0, exit_label=True):
    """The lanes. The rightmost lane is the exit lane: from ``x_exit`` on it is separated from the
    other two (two main lanes + one separate right lane), so no lane change is possible there."""
    from matplotlib.patches import Rectangle
    road = cfg.road
    w = road.lane_w
    top, bot = lane_y(cfg, n, 0) + w / 2, lane_y(cfg, n, n - 1) - w / 2
    ax.add_patch(Rectangle((x0, bot - 0.4), x1 - x0, top - bot + 0.8, color=(0.55, 0.55, 0.55), zorder=0))
    ax.add_patch(Rectangle((x0, bot), x1 - x0, top - bot, color=ROAD, zorder=1))
    for i in range(1, n):
        yy = lane_y(cfg, n, i) + w / 2
        ax.plot([x0, x1], [yy, yy], color="white", lw=0.8, ls=(0, (6, 6)), zorder=2)
    # the exit lane (rightmost) is tinted; from x_exit on a solid separator closes it off from lane 2
    ax.add_patch(Rectangle((x0, bot), x1 - x0, w, fc=EXIT_COLOUR, ec="none", alpha=0.35, zorder=1.5))
    ysep = bot + w
    if x1 > x_exit:
        ax.add_patch(Rectangle((x_exit, ysep - 0.25), x1 - x_exit, 0.5, color=(0.45, 0.45, 0.45), zorder=2.6))
        ax.plot([x_exit, x1], [ysep, ysep], color="white", lw=1.0, zorder=2.7)
    ax.plot([x_exit, x_exit], [bot - 1.2 * w, top], color="#7a5a1e", lw=1.2, ls=(0, (3, 3)), zorder=3)
    if exit_label:
        ax.annotate(TXT[lang]["exit"], (x_exit, bot - 0.9 * w), ha="right", va="center", fontsize=8.5 * fs,
                    color="#7a5a1e", zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(bot - 1.6 * w, top + 1.0 * w)
    ax.set_aspect(aspect)
    ax.set_yticks([])


def draw_zone(ax, cfg, n, x_cctv, x_notice, x_exit, lang="ko", fs=1.0):
    """The CCTV zone (hatched, no lane changes) and the point where the ego learns of it."""
    from matplotlib.patches import Rectangle
    w = cfg.road.lane_w
    top, bot = lane_y(cfg, n, 0) + w / 2, lane_y(cfg, n, n - 1) - w / 2
    ax.add_patch(Rectangle((x_cctv, bot), x_exit - x_cctv, top - bot, fc="none",
                           ec="#b03a2e", hatch="//", lw=0.0, alpha=0.45, zorder=2.5))
    ax.plot([x_cctv, x_cctv], [bot, top], color="#b03a2e", lw=1.4, zorder=3)
    ax.annotate(TXT[lang]["zone"], (x_cctv, top + 0.3), ha="left", va="bottom", fontsize=9 * fs, color="#b03a2e")
    ax.plot([x_notice, x_notice], [bot, top], color="#b03a2e", lw=1.0, ls="--", zorder=3)
    ax.annotate(TXT[lang]["notice"], (x_notice, bot - 0.3), ha="center", va="top", fontsize=8.5 * fs, color="#b03a2e")


def scenario_figure(bank, cfg, out, ids=None, lang="ko", fs=1.0, aspect=5.0, width=11.0, title_fs=None):
    """Five panels, one per situation, at t = 0 (the whole stretch to past the exit point).
    ``lang`` picks the wording, ``fs`` scales the fonts, ``aspect`` the vertical exaggeration."""
    setup_korean_font()
    import matplotlib.pyplot as plt
    T = TXT[lang]
    veh = cfg.veh
    stype = bank.stype.cpu().numpy()
    if ids is None:
        ids = [int(np.nonzero(stype == ty)[0][0]) for ty in range(len(TYPES))]
    fig, axs = plt.subplots(len(ids), 1, figsize=(width, (2.35 * aspect / 5.0 * width / 11.0 + 0.45 * fs) * len(ids) + 0.3),
                            constrained_layout=True)
    x0, x1 = -70.0, max(float(bank.x_exit[i]) for i in ids) + 90.0
    for row, (ax, i) in enumerate(zip(np.atleast_1d(axs), ids)):
        n = int(bank.n_lanes[i]); x_exit = float(bank.x_exit[i]); v0 = float(bank.v0[i])
        draw_road(ax, cfg, n, x0, x1, x_exit, aspect=aspect, lang=lang, fs=fs, exit_label=(row == 0))
        top = lane_y(cfg, n, 0) + cfg.road.lane_w / 2
        bot = lane_y(cfg, n, n - 1) - cfg.road.lane_w / 2
        for k in range(bank.K):
            if int(bank.c_lane[i, k]) < 0:
                continue
            kind = int(bank.c_kind[i, k]); L = int(bank.c_lane[i, k])
            cx = float(bank.c_x[i, k])
            _box(ax, cx, lane_y(cfg, n, L), 0.0, float(bank.c_length[i, k]), float(bank.c_width[i, k]),
                 vehicle_colour(bank, i, k), lw=0.4)
        _box(ax, 0.0, lane_y(cfg, n, 0), 0.0, veh.ego_l, veh.ego_w, EGO_COLOUR, z=6)
        ax.annotate(T["ego"].format(v=v0), (0, top + 0.3), ha="center", va="bottom", fontsize=9 * fs, color=EGO_COLOUR)
        if not np.isnan(float(bank.acc_x[i])):
            ax.annotate(T["acc"].format(lane=int(bank.acc_lane[i]) + 1, a=float(bank.acc_x[i]), b=float(bank.acc_end[i])),
                        (0.5 * (float(bank.acc_x[i]) + float(bank.acc_end[i])), top + 0.3), ha="center", va="bottom",
                        fontsize=9 * fs, color=STOPPED_COLOUR)
        if not np.isnan(float(bank.x_cctv[i])):
            draw_zone(ax, cfg, n, float(bank.x_cctv[i]), float(bank.x_notice[i]), x_exit, lang=lang, fs=fs)
        if not np.isnan(float(bank.x_jam[i])):
            ax.annotate(T["jam"], (float(bank.x_jam[i]), top + 0.3), ha="left", va="bottom", fontsize=9 * fs, color="#555555")
            step = 32 * fs * (1.0 if lang == "ko" else 1.35)
            for j, d in enumerate((DTYPE_LEAVE, DTYPE_YIELD, DTYPE_COMPETE)):
                ax.annotate(f"■ {T['dtype'][d]}", (x1 - 5 - 3 * step + step * j, bot - 0.9 * cfg.road.lane_w),
                            ha="left", va="center", fontsize=9 * fs, color=DTYPE_COLOUR[d])
        lanes_txt = ", ".join(T["lane"].format(k=int(bank.c_lane[i, k]) + 1, v=float(bank.c_v[i, k])) for k in _lane_examples(bank, i, n))
        ax.set_title(T["title"].format(label=T["tlabel"][TYPES[int(stype[i])]], n=n, token=bank.tokens[i], lanes=lanes_txt),
                     fontsize=10.5 * (fs if title_fs is None else title_fs), loc="left")
        ax.set_xticks(np.arange(0, x1, 100))
        ax.tick_params(labelsize=8 * fs)
    np.atleast_1d(axs)[-1].set_xlabel(T["xlabel"].format(asp=aspect), fontsize=9 * fs)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    _autocrop(out)
    return ids


def _autocrop(path, pad=12):
    """Trim the white margins matplotlib leaves around aspect-locked panels."""
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        l, t, r, b = bbox
        im.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, im.width), min(b + pad, im.height))).save(path)


def _lane_examples(bank, i, n):
    """One vehicle slot per lane (the first ahead of the ego), for the speed note in a title."""
    out = []
    for L in range(n):
        ks = [k for k in range(bank.K) if int(bank.c_lane[i, k]) == L and int(bank.c_kind[i, k]) != KIND_STOPPED
              and float(bank.c_x[i, k]) > 0]
        if ks:
            out.append(min(ks, key=lambda k: float(bank.c_x[i, k])))
    return out


def render_gif(bank, cfg, policies, sc, out, every=3, radius=70.0, header=None, aspect=2.5, seed=0):
    """Animate one scenario under several policies, one row per policy; the camera follows the ego."""
    setup_korean_font()
    import matplotlib.pyplot as plt
    from PIL import Image
    from .rollout import CAR_COLS, EGO_COLS, run_episodes
    veh = cfg.veh
    trajs, names = [], []
    for name, fn in policies.items():
        r = run_episodes(bank, fn, [sc], cfg, record=True, seed=seed)
        trajs.append(r["traj"][0]); names.append((name, r))
    n = int(bank.n_lanes[sc]); x_exit = float(bank.x_exit[sc])
    K = bank.K
    last_step = max(int(r["length"][0]) for _, r in names)
    stop = min(cfg.steps, last_step + int(round(1.5 / cfg.dt)))
    frames = []
    row_h = 1.0 + 0.55 * (n + 2) * aspect / 2.5
    for f in range(0, stop + 1, every):
        fig, axs = plt.subplots(len(trajs), 1, figsize=(10, row_h * len(trajs) + (0.4 if header else 0)),
                                constrained_layout=True, squeeze=False)
        if header:
            fig.suptitle(header, fontsize=9.5, x=0.01, ha="left")
        for ax, tr, (name, r) in zip(axs[:, 0], trajs, names):
            ex, ey, eyaw, ev = tr[f, :EGO_COLS]
            draw_road(ax, cfg, n, ex - radius, ex + radius, x_exit, aspect=aspect)
            if not np.isnan(float(bank.x_cctv[sc])):
                draw_zone(ax, cfg, n, float(bank.x_cctv[sc]), float(bank.x_notice[sc]), x_exit)
            cars = tr[f, EGO_COLS:].reshape(K, CAR_COLS)
            for k in range(K):
                if cars[k, 4] > 0.5:
                    _box(ax, cars[k, 0], cars[k, 1], cars[k, 2], float(bank.c_length[sc, k]),
                         float(bank.c_width[sc, k]), vehicle_colour(bank, sc, k))
                    if abs(cars[k, 0] - ex) < radius:
                        ax.annotate(f"{cars[k, 3]:.0f}", (cars[k, 0], cars[k, 1]), ha="center", va="center",
                                    fontsize=5.5, color="white", zorder=7)
            _box(ax, ex, ey, eyaw, veh.ego_l, veh.ego_w, EGO_COLOUR, z=8)
            ax.annotate(f"{ev:.0f}", (ex, ey), ha="center", va="center", fontsize=5.5, color="white", zorder=9)
            ended = f > int(r["length"][0])
            status = ""
            if ended:
                status = ("충돌 · 주행 종료" if r["collision"][0] > 0 else "출구 진입" if r["reached"][0] > 0
                          else "출구 놓침" if r["missed"][0] > 0 else "시간 초과")
                if r["violation"][0] > 0:
                    status += " · 단속 구간 위반"
            elif r["danger"][0] > 0 and f * cfg.dt >= _first_danger_t(r):
                status = "위험 차로 변경 판정"
            ax.set_title(f"{POLICY_LABEL_KO.get(name, name)}   t = {f * cfg.dt:4.1f} s   자차 {ev:4.1f} m/s"
                         + (f"   [{status}]" if status else ""), fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(Image.fromarray(img))
        plt.close(fig)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(every * cfg.dt * 1000), loop=0)
    return out


def _first_danger_t(r):
    return float("inf")      # the episode record has no danger time; the status shows at the end only


def plot_compare(rows, out):
    """rows: list of dicts from lab.row_from (scenario counts and means)."""
    setup_korean_font()
    import matplotlib.pyplot as plt
    names = [POLICY_LABEL_KO.get(r["policy"], r["policy"]) for r in rows]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    cols = ["#3755a6", "#cf6f36", "#3e8e7b", "#8e44ad", "#7f8c8d", "#c0392b"]
    for ax, key, lab in zip(axs, ("success_n", "danger_n", "collision_n", "score"),
                            ("주행 성공 [개 / 300]", "위험 차로 변경 [개]", "충돌 [개]", "평균 점수 [0-1]")):
        ax.bar(names, [r[key] for r in rows], color=cols[:len(rows)])
        ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.2); ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_learning(log, out):
    setup_korean_font()
    import matplotlib.pyplot as plt
    ev = log.get("eval", [])
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    steps = np.array(log["steps"]) / 1e6
    axs[0].plot(steps, log["ep_return"], color="#3755a6", lw=0.8, label="학습 에피소드 보상")
    axs[0].set_ylabel("에피소드 보상 합")
    if ev:
        for key, lab, col in (("train", "학습 시나리오", "#3755a6"), ("eval", "평가 시나리오", "#cf6f36")):
            pts = [(r[0] / 1e6, r[2][key]) for r in ev if key in r[2]]
            axs[1].plot([x for x, _ in pts], [v["score"] for _, v in pts], color=col, label=lab)
            axs[2].plot([x for x, _ in pts], [100 * (v["at_fault"] + v["danger"]) for _, v in pts], color=col, label=lab)
    axs[1].set_ylabel("점수 (결정적 정책)")
    axs[2].set_ylabel("책임 충돌 + 위험 차로변경 [%]")
    for ax in axs:
        ax.set_xlabel("환경 스텝 수 [백만]"); ax.grid(alpha=0.2); ax.legend(fontsize=8)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def timeline_figure(trajs, labels, bank, sc, cfg, out, title=""):
    """Lane position and speed over time for several policies on one scenario."""
    setup_korean_font()
    import matplotlib.pyplot as plt
    from .rollout import EGO_COLS
    t = np.arange(trajs[0].shape[0]) * cfg.dt
    n = int(bank.n_lanes[sc]); x_exit = float(bank.x_exit[sc])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    colours = ["#cf6f36", "#3755a6", "#3e8e7b", "#8e44ad"]
    for j, (tr, lab) in enumerate(zip(trajs, labels)):
        ego_x, ego_y, ego_v = tr[:, 0], tr[:, 1], tr[:, 3]
        live = np.r_[True, np.abs(np.diff(ego_x)) > 1e-6] | (np.arange(len(t)) < 2)
        last = int(np.nonzero(live)[0].max()) + 1
        axs[0].plot(t[:last], ego_x[:last], color=colours[j % 4], label=lab)
        axs[1].plot(t[:last], ego_y[:last], color=colours[j % 4], label=lab)
        axs[2].plot(t[:last], ego_v[:last], color=colours[j % 4], label=lab)
    axs[0].axhline(x_exit, color="#7a5a1e", lw=1.0, ls="--", label="출구 지점")
    if not np.isnan(float(bank.acc_x[sc])):
        axs[0].axhspan(float(bank.acc_x[sc]), float(bank.acc_end[sc]), color="#c0392b", alpha=0.15, lw=0,
                       label=f"사고 구간({int(bank.acc_lane[sc]) + 1}차로)")
    if not np.isnan(float(bank.x_cctv[sc])):
        axs[0].axhline(float(bank.x_cctv[sc]), color="#b03a2e", lw=0.8, ls="--", label="단속 구간 시작")
    axs[0].set_ylabel("자차 위치 x [m]")
    for i in range(n):
        axs[1].axhline(cfg.road.lane_y(n, i), color="#aaaaaa", lw=0.6, ls=":")
    axs[1].set_yticks([cfg.road.lane_y(n, i) for i in range(n)])
    axs[1].set_yticklabels([f"{i + 1}차로" for i in range(n)])
    axs[1].set_ylabel("자차 차로 위치")
    axs[2].set_ylabel("자차 속도 [m/s]")
    for ax in axs:
        ax.set_xlabel("시간 [s]"); ax.grid(alpha=0.2); ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _style(ax, fs=10):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9994")
    ax.tick_params(colors=INK2, labelsize=fs - 1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def speed_distribution_figure(bank, out):
    """Speed distributions of the generated scenarios: the ego's start speed, free-flow desired
    speeds by lane, the congested queue and the slow platoon (share of vehicles per 0.5 m/s)."""
    setup_korean_font()
    import matplotlib.pyplot as plt
    from . import synth as S
    pres = bank.c_present.numpy()
    kind, dtype, lane = bank.c_kind.numpy(), bank.c_dtype.numpy(), bank.c_lane.numpy()
    vdes, v = bank.c_vdes.numpy(), bank.c_v.numpy()
    free = pres & (kind == KIND_CAR) & (dtype == 0)
    queue = pres & (dtype != 0)
    trucks = pres & (kind == KIND_TRUCK)
    bins = np.arange(0.0, 23.01, 0.5)
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.6), constrained_layout=True, sharex=True)

    def hist(ax, x, colour, label=None):
        h, _ = np.histogram(x, bins=bins)
        share = 100.0 * h / max(len(x), 1)
        ax.stairs(share, bins, color=colour, lw=2, label=label)
        return share

    ax = axs[0, 0]
    hist(ax, bank.v0.numpy(), LANE_COLOUR[0])
    ax.set_title(f"자차 출발 속도 (균등 {S.V0[0]:.0f}–{S.V0[1]:.0f}, {bank.S:,}개)", loc="left", fontsize=10.5, color=INK)
    ax = axs[0, 1]
    for L in range(3):
        lo, hi = S.V_LANE_FROM_RIGHT[2 - L]
        sh = hist(ax, vdes[free & (lane == L)], LANE_COLOUR[L], label=f"{L + 1}차로  {lo:.0f}–{hi:.0f} ±{S.V_JITTER:.0f}")
    ax.legend(fontsize=9, frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title(f"일반 차량 희망 속도, 차로별 ({int(free.sum()):,}대)", loc="left", fontsize=10.5, color=INK)
    ax = axs[1, 0]
    hist(ax, vdes[queue], "#6250d6")
    ax.set_title(f"B 정체 차로 ({S.JAM_V[0]:.0f}–{S.JAM_V[1]:.0f} ±1, {int(queue.sum()):,}대)", loc="left", fontsize=10.5, color=INK)
    ax = axs[1, 1]
    hist(ax, vdes[trucks], "#52514e")
    ax.set_title(f"E 군집 대형차 ({S.PLATOON_V[0]:.0f}–{S.PLATOON_V[1]:.0f} ±0.5, {int(trucks.sum()):,}대)", loc="left", fontsize=10.5, color=INK)
    for ax in axs.flat:
        _style(ax)
        ax.set_ylabel("비율 [%]", fontsize=9.5, color=INK2)
        ax.set_xlim(0, 23)
    for ax in axs[1]:
        ax.set_xlabel("속도 [m/s]", fontsize=9.5, color=INK2)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    capped = (v < vdes - 1e-3) & pres & (kind != KIND_STOPPED) & (dtype == 0)
    return {"capped_share": float(capped.sum() / max((pres & (kind != KIND_STOPPED) & (dtype == 0)).sum(), 1))}


def behaviour_distribution_figure(bank, cfg, lc_stats, out):
    """Lane-change behaviour: attempt probability per vehicle category, time to the first attempt,
    the congested driver-type mix, and attempted vs executed lane changes per situation."""
    setup_korean_font()
    import matplotlib.pyplot as plt
    from . import synth as S
    cc, dt = cfg.car, cfg.dt
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.6), constrained_layout=True)

    ax = axs[0, 0]
    cats = [("B 이탈 운전자", cc.leave_p_lc),
            ("C·D·E 일반, B 상류", S.OTHER_P_LC),
            ("A 전체, B 1차로", S.FREE_P_LC),
            ("B 양보·경쟁 운전자", S.JAM_P_LC),
            ("대형차·정차·단속 구간 안", 0.0)]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, [c[1] for c in cats], color=LANE_COLOUR[0], height=0.55)
    for yi, (name, p) in zip(y, cats):
        ax.text(p + 0.002, yi, f"{p:.2f}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in cats], fontsize=9.5, color=INK)
    ax.set_xlim(0, 0.12)
    ax.set_xlabel("차로 변경 시도 확률 [1/s]", fontsize=9.5, color=INK2)
    ax.set_title("차량 종류별 시도 확률", loc="left", fontsize=10.5, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, lw=0.8)

    ax = axs[0, 1]
    t = np.arange(0.0, 30.01, dt)
    ax.axvspan(13, 21, color="#f0efec", lw=0)
    ax.text(17, 101, "자차 에피소드", ha="center", va="bottom", fontsize=9, color=INK2)
    for colour, p in zip(ORDINAL_BLUE, (S.JAM_P_LC, S.FREE_P_LC, S.OTHER_P_LC, cc.leave_p_lc)):
        cdf = 100.0 * (1.0 - (1.0 - p * dt) ** (t / dt))
        ax.plot(t, cdf, color=colour, lw=2, label=f"{p:.2f} /s")
        ax.text(30.4, cdf[-1], f"{cdf[-1]:.0f}%", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, 30); ax.set_ylim(0, 112)
    ax.set_xlabel("시간 [s]", fontsize=9.5, color=INK2)
    ax.set_ylabel("시도했을 확률 [%]", fontsize=9.5, color=INK2)
    ax.set_title("첫 시도까지 걸리는 시간 (차 한 대 기준)", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", labelcolor=INK)
    _style(ax)

    ax = axs[1, 0]
    dtype = bank.c_dtype.numpy()[bank.c_present.numpy()]
    kinds = (DTYPE_LEAVE, DTYPE_YIELD, DTYPE_COMPETE)
    n = np.array([(dtype == k).sum() for k in kinds], float)
    share = 100.0 * n / n.sum()
    xs = np.arange(3)
    ax.bar(xs, share, color=[DTYPE_COLOUR[k] for k in kinds], width=0.55)
    for x, k, sh, c in zip(xs, kinds, share, n):
        ax.text(x, sh + 2.5, f"{sh:.1f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([DTYPE_LABEL[k] for k in kinds], fontsize=10, color=INK)
    ax.set_ylim(0, 45)
    ax.axhline(100 / 3, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_ylabel("비율 [%]", fontsize=9.5, color=INK2)
    ax.set_title("B 정체 운전자 유형 (점선 = 1/3)", loc="left", fontsize=10.5, color=INK)
    _style(ax)

    ax = axs[1, 1]
    letters = [TYPE_LABEL_KO[t] for t in TYPES]
    xs = np.arange(len(TYPES))
    w = 0.27
    series = (("attempts", "무작위 시도", LANE_COLOUR[0]), ("executed", "무작위 시도 중 실행", LANE_COLOUR[1]),
              ("forced", "사고 구간 앞 강제 실행", LANE_COLOUR[2]))
    top = max(lc_stats[t][k] for t in TYPES for k, _, _ in series)
    for j, (key, label, colour) in enumerate(series):
        vals = [lc_stats[t][key] for t in TYPES]
        ax.bar(xs + (j - 1) * w, vals, width=w, color=colour, label=label)
        for x, val in zip(xs, vals):
            if val > 0:
                lift = top * (0.075 if j == 2 else 0.015)        # keep neighbouring labels apart
                ax.text(x + (j - 1) * w, val + lift, f"{val:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([TYPE_LABEL_KO[t][0] for t in TYPES], fontsize=10, color=INK)
    ax.set_ylim(0, top * 1.3)
    ax.set_ylabel("횟수 [회]", fontsize=9.5, color=INK2)
    ax.set_title("상황별 차로 변경 횟수 (20초, 장면 전체)", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=9, frameon=False, loc="upper right", labelcolor=INK)
    _style(ax)
    fig.savefig(out, dpi=170)
    plt.close(fig)
