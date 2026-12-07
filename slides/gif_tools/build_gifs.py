"""Build auto-looping slide GIFs (3D oblique view + HUD + 0-200 m progress bar)."""
import asyncio, io, os, shutil, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFont
import capture

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../assets/gifs"))
os.makedirs(OUT, exist_ok=True)
FPS, SPEED = 12.5, 2.0
STEP = SPEED / FPS                       # sim seconds per GIF frame (2x real time)
HOLD = int(1.6 * FPS)                    # hold last frame ~1.6 s before looping
CAM = [-15, 21, 24, 40, 30]               # oblique 3D chase view from the exit side
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
def font(sz, bold=True): return ImageFont.truetype(FB if bold else FR, sz, index=1)

NAVY, GOLD, RED, GREEN, BLUE, GRAY = (30, 58, 95), (200, 164, 92), (197, 48, 48), (39, 103, 73), (29, 78, 216), (100, 116, 139)
OUTC = {"success": ("성공", GREEN), "collision": ("충돌", RED), "danger": ("위험 변경", RED),
        "violation": ("단속 위반", RED), "missed": ("출구 놓침", (180, 83, 9)), "timeout": ("시간 초과", (180, 83, 9))}
ACT = ['유지·감속', '유지·유지', '유지·가속', '우측·감속', '우측·유지', '우측·가속', '좌측·감속', '좌측·유지', '좌측·가속']

def pill(d, xy, text, f, fg=(255, 255, 255), bg=(15, 23, 42, 190), pad=(8, 3), anchor_right=False):
    x, y = xy
    bb = d.textbbox((0, 0), text, font=f)
    w, h = bb[2] - bb[0] + 2 * pad[0], bb[3] - bb[1] + 2 * pad[1]
    if anchor_right: x -= w
    d.rounded_rectangle([x, y, x + w, y + h], radius=6, fill=bg)
    d.text((x + pad[0] - bb[0], y + pad[1] - bb[1]), text, font=f, fill=fg)
    return w

def hud(img, label, fr, meta, final, s=1.0, tag=None):
    """overlay label/t/v on the view; outcome badge on the final frames"""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    f = font(int(17 * s)); fs = font(int(15 * s), False)
    x = int(10 * s); y = int(8 * s)
    x += pill(d, (x, y), label, f, bg=(30, 58, 95, 225)) + int(6 * s)
    pill(d, (x, y), f"t={fr['t']:.1f}s  v={fr['v']:.1f}m/s", fs)
    if tag: pill(d, (img.width - int(10 * s), y), tag, fs, anchor_right=True)
    if final:
        txt, col = OUTC.get(meta["out"], (meta["out"], GRAY))
        sc = meta.get("score")
        big = font(int(26 * s))
        t2 = f"{txt}" + (f" · 점수 {sc:.3f}" if sc is not None else "")
        bb = d.textbbox((0, 0), t2, font=big)
        w = bb[2] - bb[0] + int(28 * s); h = bb[3] - bb[1] + int(16 * s)
        cx, cy = img.width // 2, int(img.height * 0.42)
        d.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=10, fill=col + (235,))
        d.text((cx - (bb[2] - bb[0]) // 2 - bb[0], cy - (bb[3] - bb[1]) // 2 - bb[1]), t2, font=big, fill=(255, 255, 255))
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")

def bar(W, meta, dots, s=1.0, H=None):
    """0-200 m progress bar. dots: list of (x, color, label)"""
    H = H or int(46 * s)
    im = Image.new("RGB", (W, H), (248, 250, 252)); d = ImageDraw.Draw(im)
    L, R = int(46 * s), W - int(110 * s); ty = int(15 * s)
    X = lambda x: L + (R - L) * max(0.0, min(1.0, x / 200.0))
    fl = font(int(11 * s), False)
    d.text((int(6 * s), ty - int(8 * s)), "진행", font=font(int(12 * s)), fill=NAVY)
    d.rounded_rectangle([L, ty - 3 * s, R, ty + 3 * s], radius=3, fill=(203, 213, 225))
    if meta.get("stopped"):
        a, b = meta["stopped"]; d.rectangle([X(a), ty - 5 * s, X(b), ty + 5 * s], fill=(239, 154, 154))
    if meta.get("x_cctv") is not None:
        d.rectangle([X(meta["x_cctv"]), ty - 5 * s, X(200), ty + 5 * s], fill=(239, 154, 154))
    if meta.get("x_notice") is not None:
        xn = X(meta["x_notice"]); d.rectangle([xn - 1.5 * s, ty - 8 * s, xn + 1.5 * s, ty + 8 * s], fill=(37, 99, 235))
    for m in (0, 50, 100, 150):
        xm = X(m); d.line([xm, ty + 5 * s, xm, ty + 9 * s], fill=GRAY, width=max(1, int(s)))
        d.text((xm, ty + 10 * s), f"{m}", font=fl, fill=GRAY, anchor="mt")
    xe = X(200); d.rectangle([xe - 2 * s, ty - 10 * s, xe + 2 * s, ty + 10 * s], fill=GOLD)
    d.text((xe, ty + 10 * s), "출구 200 m", font=font(int(11 * s)), fill=(146, 112, 40), anchor="mt")
    for i, (x, col, lab) in enumerate(dots):
        cx = X(x); r = 7 * s
        d.ellipse([cx - r, ty - r, cx + r, ty + r], fill=col, outline=(255, 255, 255), width=max(1, int(2 * s)))
        if lab:
            d.text((min(cx + r + 3 * s, W - 2), ty - r - (1 if i == 0 else -r * 0.3)), lab, font=font(int(10 * s)), fill=col, anchor="lb" if i == 0 else "lt")
    xs = f"x={dots[-1][0]:.0f} m" if len(dots) == 1 else ""
    if xs: d.text((W - int(6 * s), ty), xs, font=font(int(12 * s)), fill=NAVY, anchor="rm")
    return im

def vstack(ims, gap=0, bg=(255, 255, 255)):
    W = max(i.width for i in ims); H = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W, H), bg); y = 0
    for i in ims: out.paste(i, (0, y)); y += i.height + gap
    return out

def hstack(ims, gap=0, bg=(255, 255, 255)):
    H = max(i.height for i in ims); W = sum(i.width for i in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W, H), bg); x = 0
    for i in ims: out.paste(i, (x, 0)); x += i.width + gap
    return out

def write_gif(frames, name):
    tmp = tempfile.mkdtemp()
    seq = frames + [frames[-1]] * HOLD
    for k, f in enumerate(seq): f.save(os.path.join(tmp, f"{k:04d}.png"))
    out = os.path.join(OUT, name)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", os.path.join(tmp, "%04d.png"),
                    "-filter_complex", "[0:v]split[a][b];[a]palettegen=max_colors=192:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", out], check=True)
    shutil.rmtree(tmp)
    print(f"{name}: {len(seq)} frames, {os.path.getsize(out)/1e6:.2f} MB", flush=True)

def frames_of(res, key):
    meta, fr = res[key]
    return meta, [(Image.open(io.BytesIO(f["png"])).convert("RGB"), f) for f in fr]

def pad_to(lst, n): return lst + [lst[-1]] * (n - len(lst))

# ---------------------------------------------------------------- slide jobs
SC3 = [("free", "A 원활 · 00153"), ("jam", "B 정체 · 00890"), ("accident", "C 사고 · 00846"),
       ("cctv", "D 단속 · 00470"), ("platoon", "E 군집 · 01590")]
CMP = [("free", "A 원활"), ("jam_col", "B 정체"), ("accident", "C 사고"), ("cctv", "D 단속"), ("platoon", "E 군집")]
FAIL = [("fail_slowing", "유형1 · A #00510"), ("fail_forecast", "유형2 · B #01477"), ("reg_col", "유형3 · E #01394")]

def slide3(res, W, H):
    for k, lab in SC3:
        meta, fr = frames_of(res, (k, "ours", W, H)); n = len(fr)
        out = [vstack([hud(im, lab, f, meta, j == n - 1, 2.1), bar(W, meta, [(f["x"], BLUE, None)], 2.1)]) for j, (im, f) in enumerate(fr)]
        write_gif(out, f"s3_{k}.gif")

def slide5(res, W, H):
    k = "platoon"; meta, fr = frames_of(res, (k, "ours", W, H)); saf = meta["safety"]; n = len(fr)
    PW = 400; out = []; seen = set()
    for j, (im, f) in enumerate(fr):
        i = min(f["i0"], len(saf) - 1); sf = saf[i]
        for q in range(0, i + 1):
            if saf[q]["raw"] != saf[q]["act"]: seen.add(q)
        v = vstack([hud(im, "E 군집 · 01590  PPO + 안전규칙", f, meta, j == n - 1, 1.6), bar(W, meta, [(f["x"], BLUE, None)], 1.6)])
        p = Image.new("RGB", (PW, v.height), (248, 250, 252)); d = ImageDraw.Draw(p)
        d.text((20, 18), "9-Action 마스크 (0.1초)", font=font(26), fill=NAVY)
        gx, gy, cw, ch = 96, 100, 96, 74
        for c, h in enumerate(["−3.0", "0.0", "+1.5"]):
            d.text((gx + c * cw + cw // 2, gy - 8), h, font=font(19), fill=GRAY, anchor="mb")
        for r, rl in enumerate(["유지", "우측", "좌측"]):
            d.text((gx - 14, gy + r * ch + ch // 2), rl, font=font(21), fill=NAVY, anchor="rm")
            for c in range(3):
                a = r * 3 + c; code = sf["r"][a]; x0, y0 = gx + c * cw + 4, gy + r * ch + 4; x1, y1 = x0 + cw - 8, y0 + ch - 8
                fill, tx, tc = {0: ((220, 239, 226), "허용", GREEN), 1: ((250, 214, 214), "Rule a", RED),
                                2: ((250, 214, 214), "Rule b", RED), 3: ((250, 214, 214), "Rule c", RED),
                                4: ((226, 232, 240), "차로 없음", GRAY)}[code]
                chosen = a == sf["act"]
                d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(30, 58, 95) if chosen else fill,
                                    outline=GOLD if chosen else None, width=4)
                d.text(((x0 + x1) // 2, (y0 + y1) // 2), "★ 실행" if chosen else tx, font=font(17), fill=(255, 255, 255) if chosen else tc, anchor="mm")
        y = gy + 3 * ch + 22
        over = sf["raw"] != sf["act"]
        d.text((20, y), f"실행: {ACT[sf['act']]}", font=font(21), fill=NAVY); y += 34
        if over:
            d.rounded_rectangle([16, y - 4, PW - 16, y + 34], radius=8, fill=(254, 243, 199))
            d.text((26, y), f"교정: 정책 {ACT[sf['raw']]} → 차단", font=font(19), fill=(146, 64, 14))
        y += 46
        d.text((20, y), f"누적 마스크 교정 {len(seen)}회", font=font(19, False), fill=GRAY)
        ly = v.height - 112
        for t_ in ["Rule a  4초 내 위험 변경", "Rule b  인지된 CCTV 구간 변경", "Rule c  전방 2 m 미확보 가속"]:
            d.text((20, ly), t_, font=font(17, False), fill=GRAY); ly += 30
        out.append(hstack([v, p]))
    write_gif(out, "s5_platoon_mask.gif")

TOP_CAM = ["top", 84, 22]        # orthographic top view: 84 m wide window, centred 22 m ahead of ego
LBL_W = 190

def side_label(H, name, col, fr, meta, final):
    """left label column of a strip: name chip, t/v, outcome once finished"""
    im = Image.new("RGB", (LBL_W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
    f = font(30)
    bb = d.textbbox((0, 0), name, font=f)
    d.rounded_rectangle([14, 16, 14 + bb[2] - bb[0] + 24, 16 + bb[3] - bb[1] + 16], radius=8, fill=col)
    d.text((26 - bb[0], 24 - bb[1]), name, font=f, fill=(255, 255, 255))
    d.text((16, 76), f"t={fr['t']:.1f}s", font=font(22, False), fill=GRAY)
    d.text((16, 104), f"v={fr['v']:.1f}m/s", font=font(22, False), fill=GRAY)
    if final:
        txt, oc = OUTC.get(meta["out"], (meta["out"], GRAY))
        d.text((16, H - 56), f"{txt} {meta['score']:.3f}", font=font(26), fill=oc)
    return im

def slide10(res, W, H):
    for k, lab in CMP:
        mc, fc = frames_of(res, (k, "ctrl", W, H)); mo, fo = frames_of(res, (k, "ours", W, H))
        n = max(len(fc), len(fo)); fc2, fo2 = pad_to(fc, n), pad_to(fo, n); out = []
        for j in range(n):
            (ic, gc), (io_, go) = fc2[j], fo2[j]
            a = hstack([side_label(H, "Baseline", (100, 116, 139), gc, mc, j >= len(fc) - 1), ic])
            b = hstack([side_label(H, "Ours", BLUE, go, mo, j >= len(fo) - 1), io_])
            sep = Image.new("RGB", (a.width, 8), (226, 232, 240))
            out.append(vstack([a, sep, b, bar(a.width, mo, [(gc["x"], (100, 116, 139), None), (go["x"], BLUE, None)], 2.0)]))
        write_gif(out, f"s10_{k}.gif")

def slide11(res, W, H):
    for k, lab in FAIL:
        meta, fr = frames_of(res, (k, "ours", W, H)); n = len(fr)
        out = [vstack([hud(im, lab, f, meta, j == n - 1, 1.6), bar(W, meta, [(f["x"], BLUE, None)], 1.6)]) for j, (im, f) in enumerate(fr)]
        write_gif(out, f"s11_{k}.gif")

if __name__ == "__main__":
    which = sys.argv[1:] or ["3", "5", "10", "11"]
    SZ = {"3": (960, 480), "5": (1040, 560), "10": (900, 210), "11": (1200, 330)}
    jobs = []
    if "3" in which: jobs += [(k, "ours", *SZ["3"]) for k, _ in SC3]
    if "5" in which: jobs += [("platoon", "ours", *SZ["5"])]
    res = asyncio.run(capture.capture_many(jobs, 0, 0, STEP, CAM)) if jobs else {}
    if "10" in which:
        res.update(asyncio.run(capture.capture_many([(k, r, *SZ["10"]) for k, _ in CMP for r in ("ctrl", "ours")], 0, 0, STEP, TOP_CAM)))
    if "11" in which:
        res.update(asyncio.run(capture.capture_many([(k, "ours", *SZ["11"]) for k, _ in FAIL], 0, 0, STEP, [-13, 13, 22, 27, 22])))
    if "3" in which: slide3(res, *SZ["3"])
    if "5" in which: slide5(res, *SZ["5"])
    if "10" in which: slide10(res, *SZ["10"])
    if "11" in which: slide11(res, *SZ["11"])
