# ============================================================
# ENVIRONMENTAL & CLIMATE ANALYTICS DASHBOARD
# Python 3.12 | Open this file in IDLE and press F5.
# The dashboard opens automatically in your web browser (Streamlit).
#
# One-time install (Command Prompt):
#   py -3.12 -m pip install streamlit pandas numpy plotly pillow
#
# Images: created by this program on the first run and saved in the
# folder "climate_images" (next to this file). No internet is needed.
# ============================================================

import os
import sys
import time
import socket
import subprocess
import importlib.util
import webbrowser

APP_FLAG = "CLIMATE_DASHBOARD_STREAMLIT"
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(HERE, "climate_images")
REQUIRED = ["streamlit", "pandas", "numpy", "plotly", "PIL"]


# ------------------------------------------------------------
# PART 1 - LOCAL IMAGE GENERATION (Pillow + NumPy, no internet)
# ------------------------------------------------------------
def _font(size):
    from PIL import ImageFont
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf",
                 "Arial Bold.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _grad(w, h, stops):
    import numpy as np
    from PIL import Image
    ys = np.linspace(0, 1, h)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        col = np.interp(ys, [p for p, _ in stops], [rgb[c] for _, rgb in stops])
        arr[:, :, c] = col[:, None]
    return Image.fromarray(arr.astype("uint8")).convert("RGBA")


def _glow(img, cx, cy, radius, color, alpha=200, blur=None):
    from PIL import Image, ImageDraw, ImageFilter
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=color + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(blur or radius * 0.6))
    return Image.alpha_composite(img, layer)


def _fog(img, y0, y1, alpha=110, color=(255, 255, 255)):
    import numpy as np
    from PIL import Image
    w, h = img.size
    a = np.zeros((h, w), dtype=np.float32)
    ys = np.arange(h)
    prof = np.clip(1 - np.abs(ys - (y0 + y1) / 2) / max((y1 - y0) / 2, 1), 0, 1)
    a[:, :] = (prof * alpha)[:, None]
    layer = np.zeros((h, w, 4), dtype=np.uint8)
    layer[:, :, 0], layer[:, :, 1], layer[:, :, 2] = color
    layer[:, :, 3] = a.astype("uint8")
    return Image.alpha_composite(img, Image.fromarray(layer, "RGBA"))


def _ridge(d, w, h, base, amp, color, seed, detail=3):
    import numpy as np
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, detail)
    fr = rng.uniform(0.8, 3.0, detail)
    xs = np.arange(0, w + 8, 8)
    ys = base + sum(amp / (i + 1) * np.sin(xs / w * 2 * np.pi * fr[i] + ph[i])
                    for i in range(detail))
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)] + [(w, h), (0, h)]
    d.polygon(pts, fill=color)
    return xs, ys


def _pine(d, x, y, hgt, color):
    wd = hgt * 0.42
    d.rectangle((x - hgt * 0.03, y - hgt * 0.1, x + hgt * 0.03, y + hgt * 0.04),
                fill=color)
    for i in range(4):
        top = y - hgt + i * hgt * 0.2
        bot = y - hgt * 0.1 - (3 - i) * hgt * 0.08
        half = wd * (0.35 + 0.22 * i) / 1.0
        d.polygon([(x, top), (x - half, bot), (x + half, bot)], fill=color)


def _finish(img, w, h, seed, grain=4.0, vignette=0.22):
    import numpy as np
    from PIL import Image
    img = img.convert("RGB").resize((w, h), Image.LANCZOS)
    a = np.asarray(img).astype(np.float32)
    rng = np.random.default_rng(seed)
    a += rng.normal(0, grain, a.shape)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    a *= (1 - vignette * np.clip(dist - 0.5, 0, 1))[:, :, None]
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def _scene_forest(W, H):
    import numpy as np
    from PIL import ImageDraw
    img = _grad(W, H, [(0, (210, 232, 205)), (0.55, (245, 248, 225)), (1, (190, 215, 190))])
    img = _glow(img, W * 0.72, H * 0.18, H * 0.16, (255, 247, 200), 230)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(7)
    layers = [(0.46, (168, 200, 184)), (0.54, (120, 165, 140)),
              (0.64, (70, 128, 100)), (0.76, (34, 92, 66)), (0.92, (12, 52, 36))]
    for i, (base, col) in enumerate(layers):
        xs, ys = _ridge(d, W, H, H * base, H * 0.03, col, 10 + i)
        size = H * (0.16 + 0.10 * i)
        n = int(W / (size * 0.38))
        for k in range(n):
            x = (k + rng.uniform(0, 1)) * W / n
            y = float(np.interp(x, xs, ys)) + H * 0.01
            _pine(d, x, y, size * rng.uniform(0.8, 1.25), col)
        if i < 4:
            img = _fog(img, H * (base - 0.02), H * (base + 0.14), 90)
            d = ImageDraw.Draw(img)
    return img


def _scene_solar(W, H):
    from PIL import ImageDraw
    img = _grad(W, H, [(0, (70, 140, 215)), (0.5, (160, 205, 240)), (1, (225, 240, 250))])
    img = _glow(img, W * 0.8, H * 0.14, H * 0.12, (255, 250, 215), 255)
    d = ImageDraw.Draw(img)
    horizon = H * 0.50
    _ridge(d, W, H, horizon - H * 0.02, H * 0.025, (96, 140, 130), 3)
    g = _grad(W, int(H - horizon), [(0, (120, 160, 90)), (1, (70, 110, 55))])
    img.paste(g, (0, int(horizon)))
    d = ImageDraw.Draw(img)
    rows = 9
    for r in range(rows):
        t = (r + 1) / rows
        y = horizon + (H - horizon) * (t ** 1.7)
        ph = 14 + 150 * t ** 1.5
        pw = 46 + 300 * t ** 1.3
        gap = pw * 0.07
        x = -pw * 0.5 + (r % 2) * pw * 0.5
        while x < W + pw:
            tilt = ph * 0.35
            quad = [(x + tilt, y - ph), (x + pw + tilt, y - ph),
                    (x + pw, y), (x, y)]
            d.polygon(quad, fill=(22, 52, 112), outline=(190, 215, 240))
            for c in range(1, 5):
                fx = x + pw * c / 5
                d.line([(fx + tilt, y - ph), (fx, y)], fill=(95, 135, 195), width=max(1, int(t * 3)))
            d.line([(x + tilt / 2, y - ph / 2), (x + pw + tilt / 2, y - ph / 2)],
                   fill=(95, 135, 195), width=max(1, int(t * 3)))
            d.line([(x + tilt, y - ph), (x + pw * 0.55 + tilt, y - ph)],
                   fill=(170, 205, 245), width=max(1, int(t * 4)))
            x += pw + gap
    return img


def _turbine(d, x, y, height, angle, col=(245, 247, 250)):
    import math
    top = y - height
    d.polygon([(x - height * 0.014, y), (x + height * 0.014, y),
               (x + height * 0.006, top), (x - height * 0.006, top)], fill=col)
    d.ellipse((x - height * 0.026, top - height * 0.026, x + height * 0.026,
               top + height * 0.026), fill=col)
    L = height * 0.62
    for k in range(3):
        a = math.radians(angle + k * 120)
        tx, ty = x + L * math.cos(a), top + L * math.sin(a)
        px, py = -math.sin(a) * height * 0.018, math.cos(a) * height * 0.018
        d.polygon([(x + px, top + py), (x - px, top - py), (tx, ty)], fill=col)


def _scene_wind(W, H):
    from PIL import ImageDraw
    img = _grad(W, H, [(0, (95, 160, 225)), (0.55, (190, 225, 245)), (1, (235, 245, 235))])
    img = _glow(img, W * 0.2, H * 0.2, H * 0.1, (255, 250, 220), 240)
    d = ImageDraw.Draw(img)
    spec = [(0.58, (150, 195, 150), 0.30, [0.18, 0.42, 0.66, 0.9]),
            (0.68, (98, 160, 100), 0.46, [0.08, 0.34, 0.6, 0.83]),
            (0.80, (52, 118, 70), 0.70, [0.22, 0.72])]
    for i, (base, col, th, xs_) in enumerate(spec):
        xs, ys = _ridge(d, W, H, H * base, H * 0.035, col, 20 + i)
        import numpy as np
        for k, fx in enumerate(xs_):
            x = fx * W
            y = float(np.interp(x, xs, ys))
            _turbine(d, x, y, H * th, 20 + 37 * k + 11 * i)
    return img


def _scene_pollution(W, H):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    img = _grad(W, H, [(0, (92, 84, 82)), (0.45, (178, 136, 100)), (0.75, (214, 170, 120)), (1, (120, 100, 88))])
    img = _glow(img, W * 0.7, H * 0.52, H * 0.18, (255, 190, 110), 200)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(5)
    x = 0
    while x < W:  # distant skyline
        bw = rng.uniform(W * 0.03, W * 0.07)
        bh = rng.uniform(H * 0.12, H * 0.30)
        d.rectangle((x, H * 0.80 - bh, x + bw, H), fill=(88, 74, 70))
        x += bw * 1.05
    d.rectangle((0, H * 0.80, W, H), fill=(48, 40, 38))
    fx = W * 0.18  # factory
    d.rectangle((fx, H * 0.62, fx + W * 0.34, H * 0.84), fill=(60, 50, 48))
    stacks = [fx + W * 0.04, fx + W * 0.13, fx + W * 0.23]
    for i, sx in enumerate(stacks):
        top = H * (0.30 + 0.05 * i)
        d.polygon([(sx, H * 0.62), (sx + W * 0.04, H * 0.62),
                   (sx + W * 0.035, top), (sx + W * 0.005, top)], fill=(70, 58, 55))
        d.rectangle((sx + W * 0.003, top, sx + W * 0.037, top + H * 0.02), fill=(150, 60, 50))
    for k in range(10):
        wx = fx + W * 0.02 + k * W * 0.033
        d.rectangle((wx, H * 0.70, wx + W * 0.016, H * 0.75), fill=(235, 190, 90))
    smoke = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(smoke)
    for i, sx in enumerate(stacks):
        top = H * (0.30 + 0.05 * i)
        for k in range(26):
            px = sx + W * 0.02 + k * W * 0.011 + rng.normal(0, W * 0.008)
            py = top - k * H * 0.018 + rng.normal(0, H * 0.01)
            r = H * (0.03 + 0.0075 * k)
            g = int(rng.uniform(70, 125))
            sd.ellipse((px - r, py - r, px + r, py + r), fill=(g, g - 4, g - 8, 150))
    smoke = smoke.filter(ImageFilter.GaussianBlur(H * 0.018))
    img = Image.alpha_composite(img, smoke)
    return _fog(img, H * 0.55, H * 0.95, 60, (150, 125, 105))


def _scene_climate(W, H):
    import numpy as np
    from PIL import ImageDraw
    img = _grad(W, H, [(0, (150, 48, 38)), (0.45, (232, 120, 60)), (0.62, (250, 190, 110)), (1, (170, 110, 64))])
    img = _glow(img, W * 0.68, H * 0.40, H * 0.30, (255, 225, 150), 230)
    d = ImageDraw.Draw(img)
    d.ellipse((W * 0.68 - H * 0.13, H * 0.40 - H * 0.13, W * 0.68 + H * 0.13, H * 0.40 + H * 0.13), fill=(255, 238, 190))
    horizon = H * 0.60
    ground = _grad(W, int(H - horizon), [(0, (176, 120, 70)), (1, (110, 70, 42))])
    img.paste(ground, (0, int(horizon)))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(11)
    for _ in range(70):  # cracked earth
        x, y = rng.uniform(0, W), rng.uniform(horizon + 10, H)
        ang = rng.uniform(0, 6.28)
        sc = (y - horizon) / (H - horizon) + 0.2
        pts = [(x, y)]
        for _k in range(8):
            ang += rng.normal(0, 0.5)
            x += np.cos(ang) * 40 * sc
            y += np.sin(ang) * 14 * sc
            pts.append((x, y))
        d.line(pts, fill=(52, 30, 20), width=max(2, int(5 * sc)))
    tx = W * 0.30  # dead tree
    d.polygon([(tx - 14, H * 0.78), (tx + 14, H * 0.78), (tx + 6, H * 0.42), (tx - 6, H * 0.42)], fill=(40, 26, 20))
    for ang, ln in [(-0.9, 0.16), (-0.5, 0.2), (0.7, 0.15), (0.35, 0.18)]:
        bx, by = tx, H * (0.50 + abs(ang) * 0.05)
        d.line([(bx, by), (bx + np.sin(ang) * ln * H * 1.6, by - ln * H * 0.9)], fill=(40, 26, 20), width=8)
    mx, my = W * 0.08, H * 0.16  # thermometer
    d.rounded_rectangle((mx, my, mx + W * 0.04, my + H * 0.52), radius=int(W * 0.02), fill=(245, 245, 245))
    d.rectangle((mx + W * 0.015, my + H * 0.14, mx + W * 0.025, my + H * 0.52), fill=(205, 40, 40))
    d.ellipse((mx - W * 0.006, my + H * 0.46, mx + W * 0.046, my + H * 0.46 + W * 0.052), fill=(205, 40, 40))
    for k in range(6):
        yy = my + H * (0.10 + 0.07 * k)
        d.line([(mx + W * 0.044, yy), (mx + W * 0.06, yy)], fill=(245, 245, 245), width=4)
    return img


def _scene_banner(W, H):
    import numpy as np
    from PIL import ImageDraw
    img = _grad(W, H, [(0, (150, 205, 235)), (0.55, (226, 244, 232)), (1, (210, 235, 205))])
    img = _glow(img, W * 0.80, H * 0.30, H * 0.22, (255, 250, 210), 255)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(3)
    layers = [(0.62, (160, 205, 170)), (0.72, (96, 165, 120)), (0.84, (46, 120, 84))]
    for i, (base, col) in enumerate(layers):
        xs, ys = _ridge(d, W, H, H * base, H * 0.045, col, 30 + i)
        if i == 0:
            for fx in (0.58, 0.68, 0.78, 0.88, 0.96):
                x = fx * W
                _turbine(d, x, float(np.interp(x, xs, ys)), H * 0.30, 30 + fx * 200, (250, 252, 252))
        else:
            n = 26 if i == 1 else 18
            for k in range(n):
                x = (k + rng.uniform(0, 1)) * W / n
                if x < W * 0.52 and rng.random() < 0.9:
                    continue
                y = float(np.interp(x, xs, ys)) + H * 0.01
                _pine(d, x, y, H * (0.13 + 0.07 * i) * rng.uniform(0.8, 1.2), col)
    for k in range(7):  # birds
        bx, by = W * (0.50 + 0.04 * k), H * (0.16 + 0.03 * ((k * 5) % 4))
        d.arc((bx, by, bx + 40, by + 22), 200, 340, fill=(40, 70, 60), width=4)
        d.arc((bx + 36, by, bx + 76, by + 22), 200, 340, fill=(40, 70, 60), width=4)
    dark = (14, 76, 58)
    d.text((W * 0.045, H * 0.20), "Protect Our Planet", font=_font(int(H * 0.19)), fill=dark)
    d.text((W * 0.048, H * 0.52), "Clean air   |   Clean energy   |   A healthy climate",
           font=_font(int(H * 0.07)), fill=(30, 100, 78))
    return img


SCENES = {
    "banner": (_scene_banner, 1600, 520, 1),
    "forest": (_scene_forest, 900, 600, 2),
    "solar": (_scene_solar, 900, 600, 3),
    "wind": (_scene_wind, 900, 600, 4),
    "pollution": (_scene_pollution, 900, 600, 5),
    "climate_change": (_scene_climate, 900, 600, 6),
}


def find_image(name):
    """Return the path of an image: your own photo (jpg/jpeg) first, then the generated PNG."""
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(IMAGE_DIR, name + ext)
        if os.path.exists(p):
            return p
    return None


def ensure_images():
    """Create the climate_images folder and any missing image. Existing files are never overwritten."""
    os.makedirs(IMAGE_DIR, exist_ok=True)
    for name, (fn, w, h, seed) in SCENES.items():
        if find_image(name) is None:
            try:
                big = fn(w * 2, h * 2)
                out = _finish(big, w, h, seed)
                out.save(os.path.join(IMAGE_DIR, name + ".png"))
            except Exception as err:  # never stop the dashboard because of one picture
                print("Could not create image", name, "-", err)


# ------------------------------------------------------------
# PART 2 - THE STREAMLIT DASHBOARD
# ------------------------------------------------------------
def run_dashboard():
    import inspect
    import numpy as np
    import pandas as pd
    import streamlit as st
    import plotly.express as px

    st.set_page_config(page_title="Environmental & Climate Analytics",
                       page_icon=None, layout="wide")

    GREENS = ["#14532d", "#2e8b6d", "#5fb49c", "#a8d5ba", "#e9c46a", "#8d6e63"]
    MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    PAGES = ["Overview", "Air Quality", "Climate Trends",
             "Environment Gallery", "Data Explorer"]

    # ---------- helpers that work on old and new Streamlit versions ----------
    def show_chart(fig):
        fig.update_layout(template="plotly_white", paper_bgcolor="white",
                          plot_bgcolor="white", font=dict(family="Segoe UI, Arial", size=13),
                          margin=dict(l=20, r=20, t=60, b=20),
                          title=dict(font=dict(size=17, color="#14532d")))
        try:
            has_width = "width" in inspect.signature(st.plotly_chart).parameters
        except (TypeError, ValueError):
            has_width = False
        if has_width:
            st.plotly_chart(fig, width="stretch")
        else:
            st.plotly_chart(fig, use_container_width=True)

    def show_image(name, caption=None):
        path = find_image(name)
        if path:
            st.image(path, caption=caption)

    def kpi(label, value, unit=""):
        return ('<div class="kpi"><div class="kpi-label">%s</div>'
                '<div class="kpi-value">%s<span> %s</span></div></div>' % (label, value, unit))

    # ---------- images (created once, then reused) ----------
    with st.spinner("Preparing local images (first run only)..."):
        ensure_images()

    # ---------- sample data ----------
    @st.cache_data
    def create_sample_data():
        rng = np.random.default_rng(42)
        count = 600
        cities = ["Chennai", "Delhi", "Mumbai", "Bengaluru", "Hyderabad",
                  "Kolkata", "Pune", "Jaipur", "Ahmedabad"]
        dates = pd.date_range("2024-01-01", "2025-12-31", periods=count).normalize()
        city = rng.choice(cities, count)
        month = dates.month.to_numpy()
        temperature = 27 + 7 * np.sin((month - 3) * 2 * np.pi / 12) + rng.normal(0, 3, count)
        aqi = np.clip(rng.normal(115, 42, count), 20, 350)
        rainfall = rng.gamma(1.5, 18, count)
        rainfall = np.where(np.isin(month, [6, 7, 8, 9]), rainfall * 2.1, rainfall * 0.45)
        humidity = np.clip(rng.normal(62, 13, count), 20, 100)
        co2 = np.clip(rng.normal(415, 18, count), 370, 480)
        out = pd.DataFrame({
            "Date": dates, "City": city,
            "Temperature (°C)": np.round(temperature, 1),
            "AQI": np.round(aqi).astype(int),
            "Rainfall (mm)": np.round(rainfall, 1),
            "Humidity (%)": np.round(humidity).astype(int),
            "CO2 (ppm)": np.round(co2, 1)})

        def quality(v):
            if v <= 50:
                return "Good"
            if v <= 100:
                return "Moderate"
            if v <= 150:
                return "Unhealthy for Sensitive Groups"
            if v <= 200:
                return "Unhealthy"
            if v <= 300:
                return "Very Unhealthy"
            return "Hazardous"

        out["Air Quality"] = out["AQI"].apply(quality)
        out["Year"] = out["Date"].dt.year
        out["Month"] = out["Date"].dt.strftime("%b")
        return out

    df = create_sample_data()

    # ---------- styling ----------
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #eaf5ee 0%, #f8fbf9 100%); }
    [data-testid="stSidebar"] { background-color: #0f3d2e; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    .block-container { padding-top: 1.4rem; max-width: 1280px; }
    .main-title { color:#14532d; font-size:34px; font-weight:800; margin:0; }
    .sub-title { color:#4d6b5f; font-size:15px; margin:2px 0 14px 0; }
    .section { color:#14532d; font-size:21px; font-weight:700; margin:22px 0 8px 0; }
    .kpi { background:#ffffff; border:1px solid #d6e8de; border-left:6px solid #2e8b6d;
           border-radius:14px; padding:14px 16px; box-shadow:0 3px 10px rgba(20,83,45,0.08);
           margin-bottom:10px; }
    .kpi-label { color:#4d6b5f; font-size:13px; font-weight:600; }
    .kpi-value { color:#14532d; font-size:27px; font-weight:800; line-height:1.25; }
    .kpi-value span { color:#6c8a7c; font-size:13px; font-weight:600; }
    .note { background:#ffffff; border:1px solid #d6e8de; border-radius:12px;
            padding:12px 16px; color:#355e4d; font-size:14px; }
    [data-testid="stImage"] img { border-radius:14px; }
    </style>
    """, unsafe_allow_html=True)

    # ---------- sidebar ----------
    st.sidebar.markdown("## Climate Dashboard")
    st.sidebar.caption("Environmental indicators explorer")
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Filters**")
    cities = sorted(df["City"].unique())
    chosen_cities = st.sidebar.multiselect("City", cities, default=cities)
    years = sorted(df["Year"].unique())
    chosen_years = st.sidebar.multiselect("Year", years, default=years)
    metric = st.sidebar.selectbox(
        "Indicator", ["AQI", "Temperature (°C)", "Rainfall (mm)", "Humidity (%)", "CO2 (ppm)"])
    st.sidebar.markdown("---")
    st.sidebar.caption("Sample dataset: 2024-2025")
    st.sidebar.caption("Illustrative data, not live measurements.")

    data = df[df["City"].isin(chosen_cities) & df["Year"].isin(chosen_years)].copy()

    # ---------- header ----------
    st.markdown('<div class="main-title">Environmental & Climate Analytics</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Air quality, climate patterns, rainfall and '
                'environmental indicators.</div>', unsafe_allow_html=True)

    if data.empty:
        st.warning("No records found. Select at least one city and one year in the sidebar.")
        st.stop()

    def kpi_row():
        cols = st.columns(6)
        items = [
            ("Total Records", f"{len(data):,}", ""),
            ("Average AQI", f"{data['AQI'].mean():.0f}", ""),
            ("Average Temperature", f"{data['Temperature (°C)'].mean():.1f}", "°C"),
            ("Total Rainfall", f"{data['Rainfall (mm)'].sum():,.0f}", "mm"),
            ("Average Humidity", f"{data['Humidity (%)'].mean():.1f}", "%"),
            ("Average CO2", f"{data['CO2 (ppm)'].mean():.1f}", "ppm"),
        ]
        for col, (label, value, unit) in zip(cols, items):
            col.markdown(kpi(label, value, unit), unsafe_allow_html=True)

    def monthly_order(frame, column):
        out = frame.groupby("Month", as_index=False)[column].mean()
        out["Month"] = pd.Categorical(out["Month"], categories=MONTHS, ordered=True)
        return out.sort_values("Month")

    # ================= PAGE: OVERVIEW =================
    if page == "Overview":
        show_image("banner")
        st.markdown('<div class="section">Environmental Overview</div>', unsafe_allow_html=True)
        kpi_row()

        left, right = st.columns(2)
        with left:
            yearly = data.groupby("Year", as_index=False)["Temperature (°C)"].mean()
            fig = px.line(yearly, x="Year", y="Temperature (°C)", markers=True,
                          title="Average Temperature by Year")
            fig.update_traces(line=dict(color="#2e8b6d", width=4))
            fig.update_xaxes(type="category")
            show_chart(fig)
        with right:
            city_aqi = data.groupby("City", as_index=False)["AQI"].mean().sort_values("AQI", ascending=False)
            fig = px.bar(city_aqi, x="City", y="AQI", text_auto=".0f",
                         title="Average Air Quality Index by City")
            fig.update_traces(marker_color="#3c9b7c")
            show_chart(fig)

        left, right = st.columns(2)
        with left:
            counts = (data["Air Quality"].value_counts().rename_axis("Air Quality")
                      .reset_index(name="Records"))
            fig = px.pie(counts, names="Air Quality", values="Records", hole=0.5,
                         title="Air Quality Category Distribution",
                         color_discrete_sequence=GREENS)
            show_chart(fig)
        with right:
            fig = px.bar(monthly_order(data, "Rainfall (mm)"), x="Month", y="Rainfall (mm)",
                         title="Average Monthly Rainfall")
            fig.update_traces(marker_color="#69a994")
            show_chart(fig)

        st.markdown('<div class="section">Indicator Trend</div>', unsafe_allow_html=True)
        trend = data.groupby("Date", as_index=False)[metric].mean().sort_values("Date")
        fig = px.area(trend, x="Date", y=metric, title=f"{metric} Over Time")
        fig.update_traces(line_color="#176b56", fillcolor="rgba(46,139,109,0.18)")
        show_chart(fig)

    # ================= PAGE: AIR QUALITY =================
    elif page == "Air Quality":
        st.markdown('<div class="section">Air Quality</div>', unsafe_allow_html=True)
        kpi_row()
        col_img, col_txt = st.columns([1, 1])
        with col_img:
            show_image("pollution", "Industrial emissions")
        with col_txt:
            worst = data.groupby("City")["AQI"].mean().sort_values(ascending=False)
            best = worst.index[-1]
            st.markdown(
                '<div class="note"><b>Highest average AQI:</b> %s (%.0f)<br>'
                '<b>Lowest average AQI:</b> %s (%.0f)<br><br>'
                'AQI categories used: Good (0-50), Moderate (51-100), Unhealthy for Sensitive '
                'Groups (101-150), Unhealthy (151-200), Very Unhealthy (201-300), '
                'Hazardous (above 300).</div>' % (worst.index[0], worst.iloc[0], best, worst.iloc[-1]),
                unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            trend = data.groupby("Date", as_index=False)["AQI"].mean().sort_values("Date")
            fig = px.line(trend, x="Date", y="AQI", title="AQI Over Time")
            fig.update_traces(line=dict(color="#2e8b6d", width=2))
            show_chart(fig)
        with right:
            counts = (data["Air Quality"].value_counts().rename_axis("Air Quality")
                      .reset_index(name="Records"))
            fig = px.bar(counts, x="Records", y="Air Quality", orientation="h",
                         title="Records by Air Quality Category", text_auto=True)
            fig.update_traces(marker_color="#3c9b7c")
            show_chart(fig)

        pivot = data.pivot_table(index="City", columns="Month", values="AQI", aggfunc="mean")
        pivot = pivot[[m for m in MONTHS if m in pivot.columns]]
        fig = px.imshow(pivot, text_auto=".0f", aspect="auto",
                        color_continuous_scale="YlGn_r", title="Average AQI by City and Month")
        show_chart(fig)

    # ================= PAGE: CLIMATE TRENDS =================
    elif page == "Climate Trends":
        st.markdown('<div class="section">Climate Trends</div>', unsafe_allow_html=True)
        kpi_row()
        left, right = st.columns(2)
        with left:
            fig = px.line(monthly_order(data, "Temperature (°C)"), x="Month", y="Temperature (°C)",
                          markers=True, title="Average Temperature by Month")
            fig.update_traces(line=dict(color="#e07a2f", width=4))
            show_chart(fig)
        with right:
            fig = px.line(monthly_order(data, "Humidity (%)"), x="Month", y="Humidity (%)",
                          markers=True, title="Average Humidity by Month")
            fig.update_traces(line=dict(color="#2e8b6d", width=4))
            show_chart(fig)
        left, right = st.columns(2)
        with left:
            by_city = data.groupby("City", as_index=False)["CO2 (ppm)"].mean().sort_values("CO2 (ppm)")
            fig = px.bar(by_city, x="CO2 (ppm)", y="City", orientation="h",
                         title="Average CO2 by City", text_auto=".1f")
            fig.update_traces(marker_color="#5fb49c")
            fig.update_xaxes(range=[by_city["CO2 (ppm)"].min() - 5, by_city["CO2 (ppm)"].max() + 5])
            show_chart(fig)
        with right:
            fig = px.scatter(data, x="Temperature (°C)", y="AQI", color="City",
                             title="Temperature vs AQI", opacity=0.7,
                             color_discrete_sequence=px.colors.qualitative.Safe)
            show_chart(fig)
        numeric = ["AQI", "Temperature (°C)", "Rainfall (mm)", "Humidity (%)", "CO2 (ppm)"]
        fig = px.imshow(data[numeric].corr(), text_auto=".2f", zmin=-1, zmax=1,
                        color_continuous_scale="RdYlGn", aspect="auto",
                        title="Correlation Between Indicators")
        show_chart(fig)
        show_image("climate_change", "Rising temperatures and drought")

    # ================= PAGE: GALLERY =================
    elif page == "Environment Gallery":
        st.markdown('<div class="section">Environment in Focus</div>', unsafe_allow_html=True)
        show_image("banner")
        row1 = st.columns(3)
        row2 = st.columns(3)
        items = [
            (row1[0], "forest", "Forest and nature conservation"),
            (row1[1], "solar", "Solar energy"),
            (row1[2], "wind", "Wind energy"),
            (row2[0], "pollution", "Air pollution"),
            (row2[1], "climate_change", "Climate change"),
        ]
        for col, name, caption in items:
            with col:
                show_image(name, caption)
        with row2[2]:
            st.markdown(
                '<div class="note"><b>About these images</b><br>They are created by this '
                'program and saved in the folder <code>climate_images</code>, so they work '
                'without internet. To use your own photographs, copy them into that folder '
                'as <code>forest.jpg</code>, <code>solar.jpg</code>, <code>wind.jpg</code>, '
                '<code>pollution.jpg</code>, <code>climate_change.jpg</code> or '
                '<code>banner.jpg</code>. A .jpg file is used before the generated .png.</div>',
                unsafe_allow_html=True)

    # ================= PAGE: DATA EXPLORER =================
    else:
        st.markdown('<div class="section">Environmental Records</div>', unsafe_allow_html=True)
        kpi_row()
        st.dataframe(data.sort_values("Date", ascending=False), hide_index=True)
        csv_data = data.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered data (CSV)", data=csv_data,
                           file_name="environmental_climate_data.csv", mime="text/csv")

    st.markdown("---")
    st.caption("Environmental & Climate Analytics | Python, Pandas, NumPy, Plotly, Streamlit")


# ------------------------------------------------------------
# PART 3 - LAUNCHER (IDLE: press F5) / STREAMLIT ENTRY POINT
# ------------------------------------------------------------
def _port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def launch():
    missing = [m for m in REQUIRED if importlib.util.find_spec(m) is None]
    if missing:
        print("Required libraries are not installed:", ", ".join(missing))
        print("Run this command in Command Prompt, then press F5 again:")
        print("py -3.12 -m pip install streamlit pandas numpy plotly pillow")
        return

    print("Creating images in:", IMAGE_DIR)
    ensure_images()

    port = 8501
    while _port_in_use(port) and port < 8600:
        port += 1
    url = "http://localhost:%d" % port

    exe = sys.executable
    if exe.lower().endswith("pythonw.exe"):
        exe = exe[:-len("pythonw.exe")] + "python.exe"

    env = os.environ.copy()
    env[APP_FLAG] = "1"
    command = [exe, "-m", "streamlit", "run", os.path.abspath(__file__),
               "--server.headless", "true", "--server.port", str(port),
               "--browser.gatherUsageStats", "false"]
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)

    print("Starting Environmental & Climate Analytics Dashboard...")
    subprocess.Popen(command, env=env, **kwargs)

    for _ in range(60):  # wait until the server answers (max about 30 seconds)
        if _port_in_use(port):
            break
        time.sleep(0.5)
    webbrowser.open(url)
    print("Dashboard opened at", url)
    print("To stop it, close the black server window (or press Ctrl+C in it).")


if os.environ.get(APP_FLAG) == "1":
    run_dashboard()
elif __name__ == "__main__":
    launch()
