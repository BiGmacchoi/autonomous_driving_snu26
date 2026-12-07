"""Render 3D frames of a REAL_TRAJ run from slides/index.html via headless Chrome (playwright, channel=chrome)."""
import asyncio, base64, io, json, os, sys
from playwright.async_api import async_playwright
HTML = os.path.abspath(os.path.join(os.path.dirname(__file__), "../index.html"))
JS = r"""
window.__cap = {
  setup(scKey, runKey, W, H, cam) {
    this.cam = cam || [-30, 22, 12, 44];
    const sc = window.REAL_TRAJ.scenarios[scKey], run = sc[runKey];
    const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
    renderer.setPixelRatio(1); renderer.setSize(W, H);
    const scene = new THREE.Scene();
    createRoadWorld(scene, sc.x_exit);
    const dyn = new THREE.Group(); scene.add(dyn);
    const built = buildRealActors(dyn, sc, run);
    const ego = createVehicleMesh('ego', 0x1d4ed8); scene.add(ego);
    let camera;
    if (this.cam[0] === 'top') {
      const vw = this.cam[1], vh = vw * H / W;
      camera = new THREE.OrthographicCamera(-vw / 2, vw / 2, vh / 2, -vh / 2, 1, 400);
      camera.up.set(0, 0, -1);
    } else camera = new THREE.PerspectiveCamera(44, W / H, 0.1, 600);
    this.s = {sc, run, renderer, scene, built, ego, camera};
    const f0 = run.frames[0], sx = [];
    run.cars.forEach((m, i) => { if (m[2] === 2) sx.push(f0.c[i][0]); });
    return {stopped: sx.length ? [Math.min(...sx) - 3, Math.max(...sx) + 3] : null, safety: run.safety || null, n: run.frames.length, dt: window.REAL_TRAJ.dt, out: run.out, score: run.score,
            x_exit: sc.x_exit, x_cctv: sc.x_cctv, x_notice: sc.x_notice};
  },
  frame(t) {
    const {run, renderer, scene, built, ego, camera} = this.s;
    const st = interpRunFrame(run, t);
    applyRealFrame(ego, built.meshes, st);
    const blink = Math.floor(t * 2.5) % 2 === 0;
    built.hazards.forEach(h => h.visible = blink);
    const ex = st.ego[0];
    const c = this.cam;
    if (c[0] === 'top') { camera.position.set(ex + c[2], 80, 0); camera.lookAt(ex + c[2], 0, 0); }
    else { camera.fov = c[3]; camera.updateProjectionMatrix(); camera.position.set(ex + c[0], c[1], c[4] || 0); camera.lookAt(ex + c[2], 0, 0); }
    renderer.render(scene, camera);
    return {png: renderer.domElement.toDataURL('image/png'), x: st.ego[0], y: st.ego[1], v: st.ego[3], i0: st.i0, fin: st.finished};
  },
  dispose() { this.s.renderer.dispose(); this.s = null; }
};
"""
async def capture_many(jobs, W, H, step, cam=None):
    """jobs: list of (scKey, runKey). returns {(sc,run): (meta, [frames])}; frames = (PIL png bytes, info)"""
    res = {}
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=True,
              args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = await b.new_page()
        await pg.goto("file://" + HTML); await pg.wait_for_timeout(1200)
        await pg.evaluate(JS)
        for job in jobs:
            sc, rk = job[0], job[1]
            w, h = (job[2], job[3]) if len(job) > 2 else (W, H)
            meta = await pg.evaluate(f"window.__cap.setup('{sc}','{rk}',{w},{h},{json.dumps(cam)})")
            T = (meta["n"] - 1) * meta["dt"]
            frames = []; t = 0.0
            while True:
                tt = min(t, T)
                f = await pg.evaluate(f"window.__cap.frame({tt})")
                f["t"] = tt
                f["png"] = base64.b64decode(f["png"].split(",", 1)[1])
                frames.append(f)
                if tt >= T: break
                t += step
            await pg.evaluate("window.__cap.dispose()")
            res[(sc, rk, w, h)] = (meta, frames)
            print(f"captured {sc}/{rk}: {len(frames)} frames", flush=True)
        await b.close()
    return res
