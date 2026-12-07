# Slide GIF builder

Renders the auto-looping GIFs in `slides/assets/gifs/` from the real 0.1 s trajectories embedded in
`slides/index.html` (`window.REAL_TRAJ`), using the same Three.js road/vehicle code as the deck.

```bash
pip install playwright pillow      # uses the system Google Chrome (channel="chrome") + ffmpeg
cd slides/gif_tools
python build_gifs.py               # all slides; or: python build_gifs.py 3 5 10 11
```

- 2x playback (12.5 fps, 0.16 s of sim per frame), last frame held ~1.6 s, loops forever.
- Bar under each view: ego position from 0 m to the 200 m exit (red = accident / CCTV zone, blue = CCTV notice line).
- Slide 5 GIF adds the 9-action mask panel driven by the logged `safety[i].r / raw / act`.
