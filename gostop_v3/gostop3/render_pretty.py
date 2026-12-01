"""Smooth, true-to-scale animations of one scenario under several policies (one panel each).

Unlike ``viz.render_gif`` (matplotlib, vertical axis stretched 2.5x so the road reads at a glance),
this renderer draws in metres with ONE scale for both axes, so a 4.5 m x 1.9 m car keeps its shape
and a car rotated during a lane change stays a rectangle instead of shearing into a parallelogram.
Frames are interpolated between the 0.1 s simulation steps (``sub`` frames per step).
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rollout import CAR_COLS, EGO_COLS, run_episodes
from .viz import vehicle_colour

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
GRASS = (214, 222, 205)
ASPHALT = (74, 78, 84)
EXIT_TINT = (88, 88, 80)
LINE = (235, 235, 235)
EGO = (31, 92, 214)


def _rgb(c):
    if isinstance(c, str):
        c = c.lstrip("#")
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(int(255 * v) for v in c[:3])


def _box(cx, cy, yaw, L, W):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return np.stack([cx + pts[:, 0] * c - pts[:, 1] * s, cy + pts[:, 0] * s + pts[:, 1] * c], 1)


class Panel:
    def __init__(self, cfg, n_lanes, x_exit, x_cctv, x_notice, width_px, scale, ahead, behind, ss):
        self.cfg, self.n = cfg, n_lanes
        self.x_exit, self.x_cctv, self.x_notice = x_exit, x_cctv, x_notice
        self.s = scale * ss
        self.ss = ss
        self.W = width_px * ss
        self.ahead, self.behind = ahead, behind
        self.road_w = n_lanes * cfg.road.lane_w
        self.margin = 0.75 * cfg.road.lane_w
        self.title_h = 30 * ss
        self.H = int(self.title_h + (self.road_w + 2 * self.margin) * self.s + 6 * ss)

    def to_px(self, x, y, x0):
        cy = self.title_h + (self.margin + self.road_w / 2) * self.s
        return (x - x0) * self.s, cy - y * self.s

    def lane_y(self, i):
        return (self.n - 1) / 2 * self.cfg.road.lane_w - i * self.cfg.road.lane_w

    def draw(self, img, top, ego_xy, cars, car_dims, car_cols, ego_yaw, title, font, small):
        d = ImageDraw.Draw(img, "RGBA")
        lw = self.cfg.road.lane_w
        ex = ego_xy[0]
        x0 = ex - self.behind
        x1 = x0 + self.W / self.s
        P = lambda x, y: (lambda p: (p[0], p[1] + top))(self.to_px(x, y, x0))
        # ground + road
        d.rectangle([0, top, self.W, top + self.H], fill=GRASS)
        yt, yb = self.road_w / 2, -self.road_w / 2
        d.rectangle([*P(x0, yt), *P(x1, yb)], fill=ASPHALT)
        y_l2_top = self.lane_y(self.n - 1) + lw / 2
        d.rectangle([*P(x0, y_l2_top), *P(x1, yb)], fill=EXIT_TINT)
        # CCTV zone
        if self.x_cctv < 9e3:
            a, b = P(self.x_cctv, yt), P(self.x_exit, yb)
            d.rectangle([a[0], a[1], b[0], b[1]], fill=(220, 60, 60, 55))
            step = 1.6 * self.s
            k = a[0] - (b[1] - a[1])
            while k < b[0]:
                xa, xb = max(k, a[0]), min(k + (b[1] - a[1]), b[0])
                ya = a[1] + (xa - k)
                yb_ = a[1] + (xb - k)
                d.line([(xa, ya), (xb, yb_)], fill=(200, 50, 50, 120), width=max(1, self.ss))
                k += step
            d.line([a, (a[0], b[1])], fill=(200, 40, 40), width=2 * self.ss)
            d.text((a[0] + 4 * self.ss, a[1] - 17 * self.ss), "단속 구간 (차로 변경 금지)", fill=(170, 30, 30), font=small)
            if self.x_notice < 9e3:
                n0 = P(self.x_notice, yt + 0.6)
                n1 = P(self.x_notice, yb - 0.6)
                y = n0[1]
                while y < n1[1]:
                    d.line([(n0[0], y), (n0[0], min(y + 6 * self.ss, n1[1]))], fill=(200, 40, 40), width=2 * self.ss)
                    y += 11 * self.ss
                d.text((n0[0] + 4 * self.ss, n0[1] - 17 * self.ss), "인지 지점", fill=(170, 30, 30), font=small)
        # lane lines
        for i in range(1, self.n):
            y = yt - i * lw
            sep = i == self.n - 1
            xs = np.arange(np.floor(x0 / 12) * 12, x1, 12.0)
            for xa in xs:
                if sep and xa + 6 > self.x_exit:
                    continue
                d.line([P(xa, y), P(xa + 6, y)], fill=LINE, width=max(1, int(0.15 * self.s)))
            if sep and self.x_exit < x1:
                d.rectangle([*P(max(self.x_exit, x0), y + 0.25), *P(x1, y - 0.25)], fill=(200, 200, 200))
        d.line([P(x0, yt), P(x1, yt)], fill=LINE, width=max(2, int(0.2 * self.s)))
        d.line([P(x0, yb), P(x1, yb)], fill=LINE, width=max(2, int(0.2 * self.s)))
        # exit point
        if x0 < self.x_exit < x1:
            a, b = P(self.x_exit, yt + 0.6), P(self.x_exit, yb - 0.6)
            y = a[1]
            while y < b[1]:
                d.line([(a[0], y), (a[0], min(y + 7 * self.ss, b[1]))], fill=(140, 90, 20), width=2 * self.ss)
                y += 12 * self.ss
            d.text((a[0] + 4 * self.ss, a[1] - 17 * self.ss), "출구 지점 (200 m)", fill=(120, 75, 10), font=small)
        # distance ticks
        for xt in np.arange(np.ceil(x0 / 20) * 20, x1, 20):
            p = P(xt, yb - 0.12 * self.margin)
            d.text((p[0] - 10 * self.ss, p[1]), f"{xt:.0f} m", fill=(90, 100, 90), font=small)
        # vehicles
        for (cx, cy, cyaw), (L, Wd), col in zip(cars, car_dims, car_cols):
            if cx < x0 - 15 or cx > x1 + 15:
                continue
            self._vehicle(d, P, cx, cy, cyaw, L, Wd, col)
        self._vehicle(d, P, ego_xy[0], ego_xy[1], ego_yaw, self.cfg.veh.ego_l, self.cfg.veh.ego_w, EGO, ego=True)
        d.text((10 * self.ss, top + 4 * self.ss), title, fill=(25, 25, 25), font=font)

    def _vehicle(self, d, P, cx, cy, yaw, L, Wd, col, ego=False):
        body = [P(*p) for p in _box(cx, cy, yaw, L, Wd)]
        d.polygon(body, fill=col, outline=(255, 255, 255) if ego else (40, 40, 40), width=max(1, self.ss))
        if L < 8:   # car: windscreen
            f = 0.18 * L
            c, s = np.cos(yaw), np.sin(yaw)
            wx, wy = cx + c * f, cy + s * f
            ws = [P(*p) for p in _box(wx, wy, yaw, 0.22 * L, 0.8 * Wd)]
            d.polygon(ws, fill=(25, 30, 40, 170))
        else:       # truck: cab
            c, s = np.cos(yaw), np.sin(yaw)
            f = L / 2 - 1.1
            cab = [P(*p) for p in _box(cx + c * f, cy + s * f, yaw, 2.2, Wd)]
            d.polygon(cab, fill=tuple(max(0, v - 35) for v in col[:3]), outline=(40, 40, 40))


def render(bank, cfg, policies, sc, out, header="", seed=0, sub=2, width=1100, scale=11.0,
           ahead=62.0, behind=34.0, ss=2, tail=1.5, labels=None, mp4=True):
    """``policies``: {name: fn}; one panel per policy. ``sub`` frames per 0.1 s step."""
    runs = []
    for name, fn in policies.items():
        r = run_episodes(bank, fn, [sc], cfg, record=True, seed=seed)
        runs.append((name, r))
    K = bank.K
    n = int(bank.n_lanes[sc])
    x_exit = float(bank.x_exit[sc])
    xc = float(bank.x_cctv[sc]) if not np.isnan(float(bank.x_cctv[sc])) else 1e4
    xn = float(bank.x_notice[sc]) if not np.isnan(float(bank.x_notice[sc])) else 1e4
    dims = [(float(bank.c_length[sc, k]), float(bank.c_width[sc, k])) for k in range(K)]
    cols = [_rgb(vehicle_colour(bank, sc, k)) for k in range(K)]
    panel = Panel(cfg, n, x_exit, xc, xn, width, scale, ahead, behind, ss)
    font = ImageFont.truetype(FONT, 17 * ss)
    small = ImageFont.truetype(FONT, 12 * ss)
    head_font = ImageFont.truetype(FONT, 15 * ss)
    head_h = 34 * ss if header else 0
    H = head_h + panel.H * len(runs)
    last = max(int(r["length"][0]) for _, r in runs)
    stop = min(cfg.steps, last + int(round(tail / cfg.dt)))
    frames = []
    for fi in range(stop * sub + 1):
        t = fi / sub
        i0 = int(np.floor(t)); u = t - i0
        i1 = min(i0 + 1, cfg.steps)
        img = Image.new("RGB", (panel.W, H), (250, 250, 250))
        if header:
            ImageDraw.Draw(img).text((10 * ss, 7 * ss), header, fill=(30, 30, 30), font=head_font)
        for p, (name, r) in enumerate(runs):
            tr = r["traj"][0]
            a, b = tr[i0], tr[i1]
            lerp = a + (b - a) * u
            ex, ey, eyaw, ev = lerp[:EGO_COLS]
            cars_now = lerp[EGO_COLS:].reshape(K, CAR_COLS)
            pres = a[EGO_COLS:].reshape(K, CAR_COLS)[:, 4] > 0.5
            cars = [(cars_now[k, 0], cars_now[k, 1], cars_now[k, 2]) for k in range(K) if pres[k]]
            cd = [dims[k] for k in range(K) if pres[k]]
            cc = [cols[k] for k in range(K) if pres[k]]
            L = int(r["length"][0])
            status = ""
            if t > L:
                status = ("충돌" if r["collision"][0] > 0 else "출구 진입" if r["reached"][0] > 0
                          else "출구 놓침" if r["missed"][0] > 0 else "시간 초과")
                if r["violation"][0] > 0:
                    status += " · 단속 위반"
                if r["danger"][0] > 0:
                    status += " · 위험 차로 변경"
            lab = (labels or {}).get(name, name)
            title = f"{lab}    t = {min(t, L) * cfg.dt:4.1f} s    자차 {ev:4.1f} m/s" + (f"    [{status}]" if status else "")
            panel.draw(img, head_h + p * panel.H, (ex, ey), cars, cd, cc, eyaw, title, font, small)
        frames.append(img.resize((panel.W // ss, H // ss), Image.LANCZOS))
    dur = int(round(cfg.dt * 1000 / sub))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=False)
    if mp4:
        import shutil, subprocess, tempfile, os
        if shutil.which("ffmpeg"):
            with tempfile.TemporaryDirectory() as td:
                for i, f in enumerate(frames):
                    f.save(os.path.join(td, f"{i:05d}.png"))
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(1000 // dur), "-i",
                                os.path.join(td, "%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                                os.path.splitext(out)[0] + ".mp4"], check=True)
    return out
