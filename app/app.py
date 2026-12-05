"""
app.py
Streamlit front end for the VLAForge deepfake video detector.
Run from the repo root:
    streamlit run app/app.py
"""
import base64
import datetime as dt
import hashlib
import html as htmllib
import os
import tempfile

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import inference as inf

st.set_page_config(page_title="VLAForge Forensics Lab", page_icon="🔬", layout="wide")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FRAME_BUDGETS = {"Fast": 4, "Standard": 8, "Thorough": 16}
DEFAULT_SEC_PER_FRAME = 7.0  # measured 6 to 8 s per frame on the target CPU

# Palette: warm paper, ink, one cobalt accent, three verdict colours
PAPER, CARD, INK, MUTED, LINE = "#F4F1EA", "#FFFDF8", "#1B1F2A", "#6E6A60", "#E2DCCF"
ACCENT, REAL, UNCERTAIN, FAKE = "#2340D6", "#1F8A4C", "#C98A06", "#D23B2E"
TRACK = "#ECE6D9"

DISCLAIMER = (
    "<b>Academic research model.</b> VLAForge (CVPR 2026) was trained on FaceForensics++ (c23). "
    "It can be wrong, especially on unseen generators and on low-quality, compressed or heavily edited video. "
    "The paper reports weaker results on diffusion-generated faces (frame-level AUROC about 77 on SiT and 71 on DiT). "
    "The number shown is a model score, not proof. Do not use it for real-world decisions about people. "
    "<b>Videos are processed locally</b> on this machine and are not uploaded anywhere."
)

# Written to .streamlit/config.toml in the repo root if that file is missing.
THEME_TOML = """[theme]
base = "light"
primaryColor = "#2340D6"
backgroundColor = "#F4F1EA"
secondaryBackgroundColor = "#EAE5D9"
textColor = "#1B1F2A"

[server]
address = "localhost"
maxUploadSize = 500

[client]
toolbarMode = "minimal"

[browser]
gatherUsageStats = false
"""

# ---------------------------------------------------------------------------
# Styling (static colours only: Streamlit strips CSS variables from inline styles)
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700;9..144,800&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.stApp { background-color:#F4F1EA; color:#1B1F2A; font-family:'IBM Plex Sans', 'Segoe UI', sans-serif;
         background-image:radial-gradient(#DDD6C6 0.9px, transparent 0.9px); background-size:20px 20px; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"] { display:none; }
.block-container { padding-top:2.6rem; padding-bottom:3rem; max-width:1240px; }
[data-testid="stSidebar"] { background:#EAE5D9; border-right:1px solid #DDD6C6; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-family:'IBM Plex Mono', monospace; font-size:.72rem;
         letter-spacing:.12em; text-transform:uppercase; color:#6E6A60; }
[data-testid="stFileUploaderDropzone"] { background:#FFFDF8; border:1.5px dashed #B9B09C; border-radius:14px; padding:1.4rem; }
button[kind="primary"], [data-testid="stBaseButton-primary"] { background:#1B1F2A; border:1px solid #1B1F2A;
         border-radius:10px; font-family:'IBM Plex Mono', monospace; letter-spacing:.06em; padding:.7rem 1rem; }
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { background:#2340D6; border-color:#2340D6; }
[data-testid="stExpander"] details { background:#FFFDF8; border:1px solid #E2DCCF; border-radius:12px; }
[data-testid="stVideo"], video { border-radius:12px; }

/* top bar */
.topbar { display:flex; justify-content:space-between; align-items:center; font-family:'IBM Plex Mono', monospace;
          font-size:.72rem; letter-spacing:.16em; color:#6E6A60; padding-bottom:.8rem; border-bottom:2px solid #1B1F2A; }
.topbar b { color:#1B1F2A; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#2340D6; margin-right:8px;
       box-shadow:0 0 0 4px rgba(35,64,214,.15); }
.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:2rem; flex-wrap:wrap; margin:1.6rem 0 1.4rem; }
.hero h1 { font-family:'Fraunces', Georgia, serif; font-weight:800; font-size:3.4rem; line-height:1.02; margin:0;
           color:#1B1F2A; letter-spacing:-.02em; padding:0; }
.hero h1 em { font-style:italic; color:#2340D6; }
.hero p { color:#6E6A60; max-width:420px; margin:0; font-size:.98rem; }

/* section headers */
.sec { display:flex; align-items:baseline; gap:.8rem; margin:1.8rem 0 .8rem; }
.sec .n { font-family:'IBM Plex Mono', monospace; font-size:.75rem; color:#2340D6; font-weight:600; }
.sec .t { font-family:'Fraunces', Georgia, serif; font-size:1.35rem; font-weight:700; color:#1B1F2A; }
.sec .r { flex:1; border-bottom:1px solid #D6CFBF; transform:translateY(-4px); }

/* verdict */
.card { background:#FFFDF8; border:1px solid #E2DCCF; border-radius:18px; padding:26px 28px;
        box-shadow:0 1px 0 #E2DCCF, 0 18px 40px -28px rgba(27,31,42,.35); position:relative; overflow:hidden; }
.verdict { display:flex; flex-wrap:wrap; gap:30px; align-items:center; }
.ring { width:190px; height:190px; border-radius:50%; flex:0 0 auto; display:grid; place-items:center; }
.ring-inner { width:150px; height:150px; border-radius:50%; background:#FFFDF8; display:flex; flex-direction:column;
              align-items:center; justify-content:center; box-shadow:inset 0 0 0 1px #E2DCCF; }
.ring-num { font-family:'Fraunces', Georgia, serif; font-size:3rem; font-weight:800; line-height:1; color:#1B1F2A; }
.ring-cap { font-family:'IBM Plex Mono', monospace; font-size:.6rem; letter-spacing:.18em; color:#6E6A60; margin-top:6px; }
.v-body { flex:1; min-width:260px; }
.stamp { display:inline-block; font-family:'IBM Plex Mono', monospace; font-weight:600; font-size:1.55rem;
         letter-spacing:.14em; padding:6px 16px; border:3px solid; border-radius:8px; transform:rotate(-4deg);
         outline:1px solid; outline-offset:3px; margin:4px 0 12px 4px; opacity:.92; }
.v-note { color:#6E6A60; font-size:.9rem; margin:0 0 16px; }
.scale { position:relative; height:12px; border-radius:7px; overflow:visible; }
.scale-ptr { position:absolute; top:-7px; width:4px; height:26px; border-radius:3px; background:#1B1F2A;
             transform:translateX(-50%); box-shadow:0 0 0 3px #FFFDF8; }
.scale-legend { display:flex; justify-content:space-between; font-family:'IBM Plex Mono', monospace;
                font-size:.66rem; color:#6E6A60; margin-top:7px; }
.tags { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }
.tag { font-family:'IBM Plex Mono', monospace; font-size:.72rem; color:#1B1F2A; background:#F4F1EA;
       border:1px solid #E2DCCF; border-radius:6px; padding:4px 9px; }
.tag span { color:#6E6A60; }

/* evidence strip: photo-style tiles */
.strip { display:flex; gap:16px; overflow-x:auto; padding:8px 4px 16px; }
.tile { flex:0 0 auto; width:156px; background:#FFFFFF; padding:8px 8px 10px; border-radius:6px;
        box-shadow:0 1px 2px rgba(27,31,42,.12), 0 10px 22px -16px rgba(27,31,42,.5); position:relative; }
.tile:nth-child(odd) { transform:rotate(-1.2deg); }
.tile:nth-child(even) { transform:rotate(1deg); }
.tile img { width:100%; aspect-ratio:1/1; object-fit:cover; display:block; border-radius:3px; border:3px solid; }
.tile-bar { height:5px; background:#ECE6D9; border-radius:3px; margin-top:8px; overflow:hidden; }
.tile-bar i { display:block; height:100%; border-radius:3px; }
.tile-meta { display:flex; justify-content:space-between; align-items:baseline; margin-top:6px;
             font-family:'IBM Plex Mono', monospace; font-size:.68rem; color:#6E6A60; }
.tile-meta b { font-size:.95rem; }
.tile.off { opacity:.5; filter:grayscale(.7); }
.badge { position:absolute; top:14px; left:14px; font-family:'IBM Plex Mono', monospace; font-size:.58rem;
         letter-spacing:.12em; background:#1B1F2A; color:#FFFDF8; padding:3px 7px; border-radius:4px; }

/* empty state */
.steps { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:16px; margin-top:1.2rem; }
.step { background:#FFFDF8; border:1px solid #E2DCCF; border-radius:16px; padding:20px; }
.step .n { font-family:'IBM Plex Mono', monospace; color:#2340D6; font-size:.78rem; font-weight:600; }
.step .t { font-family:'Fraunces', Georgia, serif; font-weight:700; color:#1B1F2A; font-size:1.3rem; margin:.3rem 0; }
.step p { color:#6E6A60; font-size:.88rem; margin:0; }
.disclaimer { font-size:.8rem; color:#6E6A60; border-top:2px solid #1B1F2A; padding-top:14px; margin-top:2.6rem; }
.disclaimer b { color:#1B1F2A; }
</style>
"""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def html(markup: str) -> None:
    """Render raw HTML. Lines are stripped so Markdown never turns them into code blocks."""
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def section(num: str, title: str) -> None:
    html(f'<div class="sec"><span class="n">{num}</span><span class="t">{title}</span><span class="r"></span></div>')


def ensure_theme_file() -> bool:
    """Create .streamlit/config.toml in the working directory if missing. True if created now."""
    path = os.path.join(os.getcwd(), ".streamlit", "config.toml")
    if os.path.exists(path):
        return False
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(THEME_TOML)
        return True
    except OSError:
        return False


def _rgb(hex_color: str):
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))


def score_color(p: float) -> str:
    """Green (0) -> amber (0.5) -> red (1)."""
    p = float(np.clip(p, 0.0, 1.0))
    a, b, t = (REAL, UNCERTAIN, p / 0.5) if p <= 0.5 else (UNCERTAIN, FAKE, (p - 0.5) / 0.5)
    ca, cb = _rgb(a), _rgb(b)
    return "#%02X%02X%02X" % tuple(int(round(x + (y - x) * t)) for x, y in zip(ca, cb))


def verdict(score: float, lo: float, hi: float):
    if score >= hi:
        return "Likely fake", FAKE
    if score <= lo:
        return "Likely real", REAL
    return "Uncertain", UNCERTAIN


def to_b64_jpeg(img_rgb: np.ndarray, size: int = 180) -> str:
    small = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def fmt_clock(sec: float) -> str:
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def fmt_dur(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.1f} min"


def used_frames(result, skip_noface: bool):
    """Frames that count toward the verdict."""
    faces = [f for f in result.frames if f.face_found]
    return faces if (skip_noface and faces) else list(result.frames)


def video_score(result, skip_noface: bool) -> float:
    return float(np.mean([f.prob for f in used_frames(result, skip_noface)]))


@st.cache_resource(show_spinner=False)
def get_bundle(model_name: str):
    return inf.load_model(model_name)


@st.cache_resource(show_spinner=False)
def get_cropper():
    return inf.FaceCropper()


# ---------------------------------------------------------------------------
# Render blocks
# ---------------------------------------------------------------------------
def render_header(case_id: str) -> None:
    today = dt.date.today().strftime("%d %b %Y").upper()
    html(f"""
    <div class="topbar"><span><span class="dot"></span><b>VLAFORGE</b> · FORENSICS LAB</span>
    <span>CASE <b>{case_id}</b> · {today}</span></div>
    <div class="hero"><h1>Is this face<br><em>real?</em></h1>
    <p>Upload a clip. The detector samples frames across it, finds the face in each one and scores every crop for signs of manipulation.</p></div>
    """)


def render_empty_state() -> None:
    html("""
    <div class="steps">
    <div class="step"><div class="n">01</div><div class="t">Upload</div><p>An mp4, mov or avi clip. It never leaves this machine.</p></div>
    <div class="step"><div class="n">02</div><div class="t">Sample</div><p>Frames spread across the clip, with the face located and cropped in each.</p></div>
    <div class="step"><div class="n">03</div><div class="t">Score</div><p>VLAForge rates every crop. The verdict is the mean fake probability.</p></div>
    </div>
    """)


def render_disclaimer() -> None:
    html(f'<div class="disclaimer">{DISCLAIMER}</div>')


def ring_html(score_pct: float, color: str, number: str) -> str:
    bg = f"conic-gradient({color} 0% {score_pct:.1f}%, {TRACK} {score_pct:.1f}% 100%)"
    return (f'<div class="ring" style="background:{bg};"><div class="ring-inner">'
            f'<div class="ring-num">{number}</div><div class="ring-cap">MODEL SCORE</div></div></div>')


def render_placeholder() -> None:
    html(f"""
    <div class="card verdict">
    {ring_html(0, TRACK, "--")}
    <div class="v-body">
    <div class="stamp" style="color:{MUTED};border-color:{MUTED};outline-color:{MUTED};transform:none;">PENDING</div>
    <div class="v-note">Choose a frame budget in the sidebar, then press Analyze.</div>
    </div></div>
    """)


def render_verdict(score, label, color, lo, hi, tags) -> None:
    lo_p, hi_p, s_p = lo * 100, hi * 100, score * 100
    grad = (f"linear-gradient(90deg, {REAL} 0%, {REAL} {lo_p:.1f}%, {UNCERTAIN} {lo_p:.1f}%, "
            f"{UNCERTAIN} {hi_p:.1f}%, {FAKE} {hi_p:.1f}%, {FAKE} 100%)")
    tag_html = "".join(f'<div class="tag"><span>{htmllib.escape(k)}</span> {htmllib.escape(v)}</div>' for k, v in tags)
    html(f"""
    <div class="card verdict" style="border-top:6px solid {color};">
    {ring_html(s_p, color, f"{score:.2f}")}
    <div class="v-body">
    <div class="stamp" style="color:{color};border-color:{color};outline-color:{color};">{label.upper()}</div>
    <div class="v-note">Mean fake probability across the scored frames. A model score, not proof.</div>
    <div class="scale" style="background:{grad};opacity:.85;"><div class="scale-ptr" style="left:{s_p:.1f}%;"></div></div>
    <div class="scale-legend"><span>0 · real</span><span>{lo:.2f}</span><span>{hi:.2f}</span><span>1 · fake</span></div>
    <div class="tags">{tag_html}</div>
    </div></div>
    """)


def render_strip(result, used_ids) -> None:
    tiles = []
    for k, f in enumerate(result.frames):
        c = score_color(f.prob)
        off = "" if f.index in used_ids else " off"
        badge = "" if f.face_found else '<div class="badge">NO FACE</div>'
        tiles.append(
            f'<div class="tile{off}">{badge}'
            f'<img style="border-color:{c};" src="data:image/jpeg;base64,{to_b64_jpeg(f.image)}"/>'
            f'<div class="tile-bar"><i style="width:{f.prob * 100:.0f}%;background:{c};"></i></div>'
            f'<div class="tile-meta"><span>#{k + 1:02d} · {fmt_clock(f.time_s)}</span>'
            f'<b style="color:{c};">{f.prob:.2f}</b></div></div>'
        )
    html(f'<div class="strip">{"".join(tiles)}</div>')


def render_timeline(result, score, lo, hi, clean=None) -> None:
    df = pd.DataFrame({
        "t": [f.time_s for f in result.frames],
        "frame": [f.index for f in result.frames],
        "prob": [f.prob for f in result.frames],
        "face": ["yes" if f.face_found else "no" for f in result.frames],
        "hex": [score_color(f.prob) for f in result.frames],
    })
    title = "fake probability"
    x = alt.X("t:Q", title="time (s)")
    y = alt.Y("prob:Q", title=title, scale=alt.Scale(domain=[0, 1]))
    layers = [
        # coloured zones: real, uncertain, fake
        alt.Chart(pd.DataFrame({"y": [0, lo, hi], "y2": [lo, hi, 1], "c": [REAL, UNCERTAIN, FAKE]}))
        .mark_rect(opacity=0.07).encode(y=alt.Y("y:Q", title=title), y2="y2:Q", color=alt.Color("c:N", scale=None)),
        alt.Chart(pd.DataFrame({"y": [lo, hi], "c": [REAL, FAKE]})).mark_rule(strokeDash=[4, 4], opacity=0.7)
        .encode(y=alt.Y("y:Q", title=title), color=alt.Color("c:N", scale=None)),
        alt.Chart(pd.DataFrame({"y": [score]})).mark_rule(color=INK, opacity=0.35, strokeWidth=1.5)
        .encode(y=alt.Y("y:Q", title=title)),
    ]
    if clean is not None:  # dashed grey: same frames without degradation
        cdf = pd.DataFrame({"t": [f.time_s for f in clean.frames], "prob": [f.prob for f in clean.frames]})
        layers.append(alt.Chart(cdf).mark_line(color=MUTED, strokeDash=[3, 3], strokeWidth=1.6).encode(x=x, y=y))
    layers.append(alt.Chart(df).mark_line(color=ACCENT, strokeWidth=2.2, interpolate="monotone").encode(x=x, y=y))
    layers.append(alt.Chart(df).mark_circle(size=110, opacity=1, stroke=CARD, strokeWidth=2).encode(
        x=x, y=y, color=alt.Color("hex:N", scale=None),
        tooltip=[alt.Tooltip("frame:Q", title="frame"), alt.Tooltip("t:Q", title="time (s)", format=".2f"),
                 alt.Tooltip("prob:Q", title="fake prob", format=".3f"), alt.Tooltip("face:N", title="face found")],
    ))
    chart = (
        alt.layer(*layers).properties(height=260, background=CARD, padding={"left": 16, "right": 16, "top": 16, "bottom": 16})
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#EFEAE0", domainColor=LINE, tickColor=LINE,
                        labelFont="IBM Plex Mono", titleFont="IBM Plex Mono", titleFontWeight="normal")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True, theme=None)
    if clean is not None:
        st.caption("Dashed grey line: the same frames without degradation (clean run).")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("runs", {})        # run key -> AnalysisResult
ss.setdefault("last_key", {})    # video hash -> most recent run key
ss.setdefault("model_info", {})  # model name -> info after loading
ss.setdefault("sec_per_frame", DEFAULT_SEC_PER_FRAME)
if "theme_created" not in ss:
    ss.theme_created = ensure_theme_file()

html(CSS)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    html('<div class="sec" style="margin-top:.4rem;"><span class="n">//</span>'
         '<span class="t">Controls</span><span class="r"></span></div>')
    model_name = st.selectbox("Model", list(inf.MODELS))
    budget = st.radio("Frame budget", list(FRAME_BUDGETS), index=1,
                      format_func=lambda k: f"{k} · {FRAME_BUDGETS[k]} frames")
    n_frames = FRAME_BUDGETS[budget]
    st.caption(f"About {fmt_dur(n_frames * ss.sec_per_frame)} at {ss.sec_per_frame:.1f} s per frame on this machine.")

    lo, hi = st.slider("Decision thresholds", 0.0, 1.0, (0.35, 0.65), 0.01,
                       help="Score at or below the left handle reads as real, at or above the right handle as fake.")
    skip_noface = st.toggle("Ignore no-face frames", value=True,
                            help="Frames where no face was found are scored on the whole frame, which the model never saw in training.")

    with st.expander("Stress test", expanded=False):
        stress_on = st.toggle("Degrade frames before scoring", value=False)
        stress_kind = st.selectbox("Degradation", list(inf.DEGRADATIONS), disabled=not stress_on)
        spec = inf.DEGRADATIONS[stress_kind]
        stress_value = st.slider(spec["label"], min_value=spec["min"], max_value=spec["max"], value=spec["default"],
                                 step=spec["step"], disabled=not stress_on, key=f"stress_{stress_kind}")
        st.caption("Applied to each face crop at model resolution. Run once clean first to see the change.")

    with st.expander("Model info", expanded=False):
        m = inf.MODELS[model_name]
        st.markdown(f"**{model_name}**  \n{m['description']}")
        st.caption(f"Weights: {m['weights']}  \nDevice: {inf.DEVICE}  \nBatch size: {inf.BATCH_SIZE}")
        info = ss.model_info.get(model_name)
        if info:
            st.caption(f"Input {info['resolution']} px · loaded in {info['load_seconds']:.0f} s")


def browser_preview(video_bytes: bytes, vhash: str, suffix: str) -> bytes:
    """Return an H.264/AAC MP4 that browsers can play. Falls back to the original bytes."""
    cache = st.session_state.setdefault("preview_cache", {})
    if vhash in cache:
        return cache[vhash]
    out = video_bytes
    try:
        import shutil
        import subprocess
        exe = shutil.which("ffmpeg")
        if exe is None:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        src = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        src.write(video_bytes)
        src.close()
        dst = src.name + "_preview.mp4"
        cmd = [exe, "-y", "-i", src.name,
               "-vf", "scale='min(960,iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", dst]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        with open(dst, "rb") as fh:
            out = fh.read()
        for pth in (src.name, dst):
            try:
                os.unlink(pth)
            except OSError:
                pass
    except Exception:
        pass
    cache[vhash] = out
    return out


deg = (stress_kind, float(stress_value)) if stress_on else None

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# The header shows a case id taken from the upload, so reserve its spot above the uploader
header_slot = st.container()
uploaded = st.file_uploader("Drop the evidence clip here (mp4, mov, avi)", type=["mp4", "mov", "avi"])
video_bytes = uploaded.getvalue() if uploaded is not None else None
vhash = hashlib.md5(video_bytes).hexdigest() if video_bytes else None
with header_slot:
    render_header(vhash[:6].upper() if vhash else "AWAITING EVIDENCE")
    if ss.theme_created:
        st.info("Theme file created at .streamlit/config.toml. Restart the app once (Ctrl+C, then run it again) "
                "to apply the full colour theme and the 500 MB upload limit.")

if uploaded is None:
    render_empty_state()
    render_disclaimer()
    st.stop()

run_key = (vhash, model_name, n_frames, deg)
left, right = st.columns([5, 7], gap="large")

with left:
    section("01", "Exhibit")
    st.video(browser_preview(video_bytes, vhash, os.path.splitext(uploaded.name)[1] or ".mp4"), format="video/mp4")
    if uploaded.name.lower().endswith(".avi"):
        st.caption("Browsers often cannot preview AVI. Analysis still works.")
    run = st.button(f"Analyze  ·  {n_frames} frames  ·  about {fmt_dur(n_frames * ss.sec_per_frame)}",
                    type="primary", use_container_width=True)
    progress_slot = st.empty()

    if run:
        try:
            with st.spinner("Loading model (first run only, can take a minute on CPU)..."):
                bundle = get_bundle(model_name)
            cropper = get_cropper()
        except Exception as e:  # show the reason instead of a stack trace during a demo
            st.error(f"Could not load the model: {e}")
            st.stop()
        ss.model_info[model_name] = {"resolution": bundle.resolution, "load_seconds": bundle.load_seconds}
        if not bundle.config_found:
            st.warning("config/test.yaml not found, using built-in defaults.")

        suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(video_bytes)
            tmp.close()  # Windows: OpenCV cannot open a file that is still open
            bar = progress_slot.progress(0.0, text="Starting")
            result = inf.analyze_video(
                tmp.name, bundle, cropper, n_frames, deg,
                progress=lambda f, t: bar.progress(min(max(f, 0.0), 1.0), text=t),
            )
        except Exception as e:
            progress_slot.empty()
            st.error(f"Analysis failed: {e}")
            st.stop()
        finally:
            try:
                os.remove(tmp.name)
            except OSError:
                pass
        progress_slot.empty()
        ss.runs[run_key] = result
        ss.last_key[vhash] = run_key
        ss.sec_per_frame = result.sec_per_frame

# Pick the result to show: current settings, else the last run on this video
result = ss.runs.get(run_key)
stale = False
if result is None and vhash in ss.last_key:
    result = ss.runs.get(ss.last_key[vhash])
    stale = result is not None

clean = None
if result is not None and result.degradation is not None:
    clean = ss.runs.get((vhash, result.model_name, result.n_requested, None))

with right:
    section("02", "Verdict")
    if result is None:
        render_placeholder()
    else:
        used = used_frames(result, skip_noface)
        score = video_score(result, skip_noface)
        label, color = verdict(score, lo, hi)
        probs = [f.prob for f in used]
        tags = [
            ("frames", f"{len(used)} of {len(result.frames)} scored"),
            ("faces", f"{sum(f.face_found for f in result.frames)}/{len(result.frames)}"),
            ("above fake line", f"{sum(p >= hi for p in probs)}/{len(probs)}"),
            ("range", f"{min(probs):.2f} to {max(probs):.2f}"),
            ("condition", inf.degradation_label(result.degradation)),
            ("runtime", fmt_dur(result.total_seconds)),
            ("model", result.model_name),
        ]
        if clean is not None:
            delta = score - video_score(clean, skip_noface)
            tags.insert(5, ("vs clean", f"{delta:+.2f}"))
        render_verdict(score, label, color, lo, hi, tags)
        if stale:
            st.caption(f"Showing your previous run ({result.n_requested} frames, "
                       f"{inf.degradation_label(result.degradation)}). Settings changed: press Analyze to update.")
        if deg is not None and ss.runs.get((vhash, model_name, n_frames, None)) is None:
            st.caption("Tip: run once with the stress test off to get a clean baseline for comparison.")

if result is not None:
    n_total = len(result.frames)
    n_faces = sum(f.face_found for f in result.frames)
    if n_faces == 0:
        st.warning("No face was detected in any sampled frame. Scores come from the whole frame, which the model "
                   "was not trained on, so treat this verdict with extra caution.")
    elif n_faces < n_total:
        st.info(f"{n_total - n_faces} of {n_total} frames had no detectable face. They are "
                f"{'excluded from' if skip_noface else 'included in'} the verdict and marked NO FACE below.")
    if n_total < result.n_requested:
        st.info(f"The video is short, so only {n_total} frames were available.")
    if result.info.fps_estimated:
        st.caption("Frame rate could not be read; timestamps assume 25 fps.")

    used_ids = {f.index for f in used_frames(result, skip_noface)}
    section("03", "Evidence strip")
    render_strip(result, used_ids)

    section("04", "Timeline")
    render_timeline(result, video_score(result, skip_noface), lo, hi, clean)

    with st.expander("Frame data"):
        table = pd.DataFrame({
            "frame": [f.index for f in result.frames],
            "time_s": [round(f.time_s, 2) for f in result.frames],
            "fake_prob": [round(f.prob, 4) for f in result.frames],
            "face_found": [f.face_found for f in result.frames],
            "in_verdict": [f.index in used_ids for f in result.frames],
        })
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                           file_name=f"vlaforge_{os.path.splitext(uploaded.name)[0]}.csv", mime="text/csv")

render_disclaimer()
