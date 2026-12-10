import asyncio
import gzip
import io
import json
import logging
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from PIL import Image, ImageDraw, ImageFont

BOT_TOKEN = os.getenv("BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
PORT = int(os.getenv("PORT", "8080"))

ALLOWED_USERS = set()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("png_anim_bot")


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        return


def start_health_server():
    try:
        server = HTTPServer(("0.0.0.0", PORT), HealthHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info("Health server started on port %s", PORT)
    except Exception as exc:
        logger.warning("Health server failed to start: %s", exc)


class BotStates(StatesGroup):
    waiting_text = State()


USER_DATA: Dict[int, Dict[str, Any]] = {}
USER_LOCKS: Dict[int, asyncio.Lock] = {}
LAST_GEN_TS: Dict[int, float] = {}


def get_user_lock(user_id: int) -> asyncio.Lock:
    if user_id not in USER_LOCKS:
        USER_LOCKS[user_id] = asyncio.Lock()
    return USER_LOCKS[user_id]


def get_default_settings() -> Dict[str, Any]:
    return {
        "image_bytes": None,
        "effect": "pendulum",
        "page": 1,
        "speed": "norm",
        "amp": "med",
        "render": "smooth",
        "custom_text": "",
    }


def get_user_state(user_id: int) -> Dict[str, Any]:
    if user_id not in USER_DATA:
        USER_DATA[user_id] = get_default_settings()
    return USER_DATA[user_id]


EFFECTS_PAGE_1 = [
    ("jump", "🦘 Прыжок"),
    ("shake", "🫨 Тряска"),
    ("rot_cw", "🔄 Вращение ↻"),
    ("rot_ccw", "🔃 Вращение ↺"),
    ("pendulum", "🔔 Маятник"),
    ("float", "☁️ Парение"),
]

EFFECTS_PAGE_2 = [
    ("pulse", "💓 Пульс"),
    ("jelly", "🍮 Желе"),
    ("swing", "🎪 Качели"),
    ("heartbeat", "❤️ Стук"),
    ("spin_stop", "🎡 Юла"),
    ("wave", "🌊 Волна"),
]


def build_keyboard(state: Dict[str, Any]) -> InlineKeyboardMarkup:
    eff = state["effect"]
    page = state["page"]
    speed = state["speed"]
    amp = state["amp"]
    render = state["render"]

    effects = EFFECTS_PAGE_1 if page == 1 else EFFECTS_PAGE_2
    rows: List[List[InlineKeyboardButton]] = []

    for i in range(0, len(effects), 2):
        row = []
        for code, label in effects[i : i + 2]:
            prefix = "✅ " if eff == code else ""
            row.append(
                InlineKeyboardButton(
                    text=f"{prefix}{label}",
                    callback_data=f"eff:{code}",
                )
            )
        rows.append(row)

    nav_label = "Вперёд ➡️" if page == 1 else "⬅️ Назад"
    next_page = 2 if page == 1 else 1
    rows.append(
        [
            InlineKeyboardButton(text=f"📄 {page}/2", callback_data="noop"),
            InlineKeyboardButton(text=nav_label, callback_data=f"page:{next_page}"),
        ]
    )

    speeds = [
        ("slow", "🐢 Медленно"),
        ("norm", "▶️ Норма"),
        ("fast", "⚡ Быстро"),
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'🔘 ' if speed == k else ''}{v}",
                callback_data=f"spd:{k}",
            )
            for k, v in speeds
        ]
    )

    amps = [
        ("weak", "🔹 Слабо"),
        ("med", "🔸 Средне"),
        ("strong", "🔺 Сильно"),
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'🔘 ' if amp == k else ''}{v}",
                callback_data=f"amp:{k}",
            )
            for k, v in amps
        ]
    )

    renders = [
        ("smooth", "✨ Гладкий"),
        ("pixel", "👾 Пиксель"),
        ("hd", "🖼️ HD"),
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if render == k else ''}{v}",
                callback_data=f"rnd:{k}",
            )
            for k, v in renders
        ]
    )

    txt_mark = " ✅" if state.get("custom_text") else ""
    rows.append(
        [
            InlineKeyboardButton(
                text=f"✍️ Свой текст{txt_mark}",
                callback_data="set_text",
            ),
            InlineKeyboardButton(
                text="🚀 Сгенерировать TGS",
                callback_data="generate",
            ),
        ]
    )

    return InlineKeyboardMarkup(inline_keyboard=rows)


def is_allowed(user_id: int) -> bool:
    if not ALLOWED_USERS:
        return True
    return user_id in ALLOWED_USERS


def extract_distinct_palette(img_rgba: Image.Image, max_colors: int = 36) -> List[Tuple[int, int, int]]:
    pixels = [
        (r, g, b)
        for r, g, b, a in img_rgba.getdata()
        if a >= 128
    ]
    if not pixels:
        return [(0, 0, 0)]

    hist: Dict[Tuple[int, int, int], int] = {}
    for rgb in pixels:
        q = (rgb[0] // 8 * 8, rgb[1] // 8 * 8, rgb[2] // 8 * 8)
        hist[q] = hist.get(q, 0) + 1

    sorted_bins = sorted(hist.items(), key=lambda x: x[1], reverse=True)
    palette: List[Tuple[int, int, int]] = []
    min_dist_sq = 26 * 26

    for color, _ in sorted_bins:
        if all(
            (color[0] - p[0]) ** 2 + (color[1] - p[1]) ** 2 + (color[2] - p[2]) ** 2 >= min_dist_sq
            for p in palette
        ):
            palette.append(color)
            if len(palette) >= max_colors:
                break

    for color, _ in sorted_bins:
        if len(palette) >= max_colors:
            break
        if color not in palette:
            palette.append(color)

    return palette


def build_color_runs(
    img_rgba: Image.Image,
    grid_size: int,
    max_colors: int = 36,
    overlap_margin: float = 0.08,
) -> List[Tuple[Tuple[int, int, int], List[Tuple[float, float, float, float]]]]:
    resized = img_rgba.resize((grid_size, grid_size), Image.Resampling.NEAREST)
    palette = extract_distinct_palette(resized, max_colors=max_colors)

    color_grid: List[List[int]] = [[-1] * grid_size for _ in range(grid_size)]
    counts: Dict[int, int] = {i: 0 for i in range(len(palette))}

    for y in range(grid_size):
        for x in range(grid_size):
            r, g, b, a = resized.getpixel((x, y))
            if a < 128:
                continue
            best_idx = 0
            best_d = 10**9
            for idx, (pr, pg, pb) in enumerate(palette):
                d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                if d < best_d:
                    best_d = d
                    best_idx = idx
            color_grid[y][x] = best_idx
            counts[best_idx] += 1

    # Рисуем от самых крупных цветовых массивов (фон) к самым мелким деталям (глаза, блики, контуры)
    ordered_indices = sorted(
        [idx for idx, cnt in counts.items() if cnt > 0],
        key=lambda idx: counts[idx],
        reverse=True,
    )

    cell = 512.0 / grid_size
    pad = cell * overlap_margin
    layers: List[Tuple[Tuple[int, int, int], List[Tuple[float, float, float, float]]]] = []

    for c_idx in ordered_indices:
        rects: List[Tuple[float, float, float, float]] = []
        active: Dict[Tuple[int, int], Tuple[int, int]] = {}

        for y in range(grid_size):
            runs: List[Tuple[int, int]] = []
            x = 0
            while x < grid_size:
                if color_grid[y][x] == c_idx:
                    start = x
                    while x < grid_size and color_grid[y][x] == c_idx:
                        x += 1
                    runs.append((start, x))
                else:
                    x += 1

            next_active: Dict[Tuple[int, int], Tuple[int, int]] = {}
            for run in runs:
                if run in active:
                    y0, _ = active[run]
                    next_active[run] = (y0, y + 1)
                else:
                    next_active[run] = (y, y + 1)

            for run, (y0, y1) in active.items():
                if run not in next_active:
                    x0, x1 = run
                    rects.append(
                        (
                            x0 * cell - pad,
                            y0 * cell - pad,
                            (x1 - x0) * cell + pad * 2,
                            (y1 - y0) * cell + pad * 2,
                        )
                    )
            active = next_active

        for run, (y0, y1) in active.items():
            x0, x1 = run
            rects.append(
                (
                    x0 * cell - pad,
                    y0 * cell - pad,
                    (x1 - x0) * cell + pad * 2,
                    (y1 - y0) * cell + pad * 2,
                )
            )

        if rects:
            layers.append((palette[c_idx], rects))

    return layers


def make_kf(t: int, s: Any, e: Any, linear: bool = False) -> Dict[str, Any]:
    if linear:
        return {
            "t": t,
            "s": s,
            "e": e,
            "i": {"x": [0.5], "y": [0.5]},
            "o": {"x": [0.5], "y": [0.5]},
        }
    return {
        "t": t,
        "s": s,
        "e": e,
        "i": {"x": [0.42], "y": [1.0]},
        "o": {"x": [0.58], "y": [0.0]},
    }


def make_kf_vec(t: int, s: List[float], e: List[float], linear: bool = False) -> Dict[str, Any]:
    dims = len(s)
    if linear:
        return {
            "t": t,
            "s": s,
            "e": e,
            "i": {"x": [0.5] * dims, "y": [0.5] * dims},
            "o": {"x": [0.5] * dims, "y": [0.5] * dims},
        }
    return {
        "t": t,
        "s": s,
        "e": e,
        "i": {"x": [0.42] * dims, "y": [1.0] * dims},
        "o": {"x": [0.58] * dims, "y": [0.0] * dims},
    }


def build_transform(effect: str, speed: str, amp: str, frames: int) -> Dict[str, Any]:
    amp_mult = {"weak": 0.55, "med": 1.0, "strong": 1.55}.get(amp, 1.0)
    cycles = {"slow": 1, "norm": 1, "fast": 2}.get(speed, 1)

    # Строго центрируем вокруг [256, 256], уменьшаем базовый масштаб для непрерывного вращения,
    # чтобы углы квадрата 512x512 не обрезались при повороте на 45°
    base_scale = 70.0 if effect in ("rot_cw", "rot_ccw", "spin_stop") else 82.0

    pos: Any = {"a": 0, "k": [256.0, 256.0, 0.0]}
    scale: Any = {"a": 0, "k": [base_scale, base_scale, 100.0]}
    rot: Any = {"a": 0, "k": 0.0}

    if effect == "rot_cw":
        # Непрерывное линейное вращение по часовой стрелке без скачков
        total_deg = 360.0 * cycles
        rot = {
            "a": 1,
            "k": [
                make_kf(0, [0.0], [total_deg], linear=True),
                {"t": frames, "s": [total_deg]},
            ],
        }

    elif effect == "rot_ccw":
        # Непрерывное линейное вращение против часовой стрелки без скачков
        total_deg = -360.0 * cycles
        rot = {
            "a": 1,
            "k": [
                make_kf(0, [0.0], [total_deg], linear=True),
                {"t": frames, "s": [total_deg]},
            ],
        }

    elif effect == "spin_stop":
        # Плавный разгон -> 1-2 полных оборота -> мягкая остановка в 0°
        total_deg = 360.0 * cycles
        t_mid = frames // 2
        rot = {
            "a": 1,
            "k": [
                make_kf(0, [0.0], [total_deg * 0.5], linear=False),
                make_kf(t_mid, [total_deg * 0.5], [total_deg], linear=False),
                {"t": frames, "s": [total_deg]},
            ],
        }

    elif effect == "pendulum":
        deg = 16.0 * amp_mult
        step = max(1, frames // (4 * cycles))
        kfs = []
        t = 0
        seq = [0.0, deg, 0.0, -deg]
        idx = 0
        while t < frames:
            nxt = min(frames, t + step)
            s_val = seq[idx % 4]
            e_val = 0.0 if nxt == frames else seq[(idx + 1) % 4]
            kfs.append(make_kf(t, [s_val], [e_val], linear=False))
            t = nxt
            idx += 1
        kfs.append({"t": frames, "s": [0.0]})
        rot = {"a": 1, "k": kfs}

    elif effect == "swing":
        deg = 22.0 * amp_mult
        dx = 26.0 * amp_mult
        step = max(1, frames // (4 * cycles))
        r_kfs, p_kfs = [], []
        t = 0
        r_seq = [0.0, deg, 0.0, -deg]
        p_seq = [0.0, dx, 0.0, -dx]
        idx = 0
        while t < frames:
            nxt = min(frames, t + step)
            rs = r_seq[idx % 4]
            re = 0.0 if nxt == frames else r_seq[(idx + 1) % 4]
            ps = p_seq[idx % 4]
            pe = 0.0 if nxt == frames else p_seq[(idx + 1) % 4]
            r_kfs.append(make_kf(t, [rs], [re]))
            p_kfs.append(make_kf_vec(t, [256.0 + ps, 256.0, 0.0], [256.0 + pe, 256.0, 0.0]))
            t = nxt
            idx += 1
        r_kfs.append({"t": frames, "s": [0.0]})
        p_kfs.append({"t": frames, "s": [256.0, 256.0, 0.0]})
        rot = {"a": 1, "k": r_kfs}
        pos = {"a": 1, "k": p_kfs}

    elif effect == "jump":
        dy = 48.0 * amp_mult
        step = max(1, frames // (2 * cycles))
        p_kfs = []
        s_kfs = []
        t = 0
        up = True
        while t < frames:
            nxt = min(frames, t + step)
            if up:
                p_kfs.append(make_kf_vec(t, [256.0, 268.0, 0.0], [256.0, 268.0 - dy, 0.0]))
                s_kfs.append(make_kf_vec(t, [86.0, 76.0, 100.0], [78.0, 88.0, 100.0]))
            else:
                p_kfs.append(make_kf_vec(t, [256.0, 268.0 - dy, 0.0], [256.0, 268.0, 0.0]))
                s_kfs.append(make_kf_vec(t, [78.0, 88.0, 100.0], [86.0, 76.0, 100.0]))
            up = not up
            t = nxt
        p_kfs.append({"t": frames, "s": [256.0, 268.0, 0.0]})
        s_kfs.append({"t": frames, "s": [86.0, 76.0, 100.0]})
        pos = {"a": 1, "k": p_kfs}
        scale = {"a": 1, "k": s_kfs}

    elif effect == "float":
        dy = 24.0 * amp_mult
        step = max(1, frames // (2 * cycles))
        p_kfs = []
        t = 0
        up = True
        while t < frames:
            nxt = min(frames, t + step)
            y0 = 256.0 + (dy if up else -dy)
            y1 = 256.0 + (-dy if up else dy)
            p_kfs.append(make_kf_vec(t, [256.0, y0, 0.0], [256.0, y1, 0.0]))
            up = not up
            t = nxt
        p_kfs.append({"t": frames, "s": [256.0, 256.0 + dy, 0.0]})
        pos = {"a": 1, "k": p_kfs}

    elif effect == "shake":
        dx = 16.0 * amp_mult
        step = max(2, frames // (8 * cycles))
        p_kfs = []
        t = 0
        offsets = [0.0, dx, -dx, dx * 0.7, -dx * 0.7]
        idx = 0
        while t < frames:
            nxt = min(frames, t + step)
            ox0 = offsets[idx % len(offsets)]
            ox1 = 0.0 if nxt == frames else offsets[(idx + 1) % len(offsets)]
            p_kfs.append(make_kf_vec(t, [256.0 + ox0, 256.0, 0.0], [256.0 + ox1, 256.0, 0.0], linear=True))
            t = nxt
            idx += 1
        p_kfs.append({"t": frames, "s": [256.0, 256.0, 0.0]})
        pos = {"a": 1, "k": p_kfs}

    elif effect == "pulse":
        ds = 12.0 * amp_mult
        step = max(1, frames // (2 * cycles))
        s_kfs = []
        t = 0
        grow = True
        while t < frames:
            nxt = min(frames, t + step)
            s0 = base_scale - ds * 0.4 if grow else base_scale + ds
            s1 = base_scale + ds if grow else base_scale - ds * 0.4
            s_kfs.append(make_kf_vec(t, [s0, s0, 100.0], [s1, s1, 100.0]))
            grow = not grow
            t = nxt
        s_kfs.append({"t": frames, "s": [base_scale - ds * 0.4, base_scale - ds * 0.4, 100.0]})
        scale = {"a": 1, "k": s_kfs}

    elif effect == "jelly":
        ds = 14.0 * amp_mult
        step = max(1, frames // (4 * cycles))
        s_kfs = []
        t = 0
        states = [
            (base_scale, base_scale),
            (base_scale + ds, base_scale - ds),
            (base_scale, base_scale),
            (base_scale - ds, base_scale + ds),
        ]
        idx = 0
        while t < frames:
            nxt = min(frames, t + step)
            sx0, sy0 = states[idx % 4]
            sx1, sy1 = (base_scale, base_scale) if nxt == frames else states[(idx + 1) % 4]
            s_kfs.append(make_kf_vec(t, [sx0, sy0, 100.0], [sx1, sy1, 100.0]))
            t = nxt
            idx += 1
        s_kfs.append({"t": frames, "s": [base_scale, base_scale, 100.0]})
        scale = {"a": 1, "k": s_kfs}

    elif effect == "heartbeat":
        ds = 15.0 * amp_mult
        t1 = max(1, int(frames * 0.14))
        t2 = max(t1 + 1, int(frames * 0.28))
        t3 = max(t2 + 1, int(frames * 0.42))
        t4 = max(t3 + 1, int(frames * 0.62))
        s_kfs = [
            make_kf_vec(0, [base_scale, base_scale, 100.0], [base_scale + ds, base_scale + ds, 100.0]),
            make_kf_vec(t1, [base_scale + ds, base_scale + ds, 100.0], [base_scale - 2.0, base_scale - 2.0, 100.0]),
            make_kf_vec(t2, [base_scale - 2.0, base_scale - 2.0, 100.0], [base_scale + ds * 0.85, base_scale + ds * 0.85, 100.0]),
            make_kf_vec(t3, [base_scale + ds * 0.85, base_scale + ds * 0.85, 100.0], [base_scale, base_scale, 100.0]),
            make_kf_vec(t4, [base_scale, base_scale, 100.0], [base_scale, base_scale, 100.0]),
            {"t": frames, "s": [base_scale, base_scale, 100.0]},
        ]
        scale = {"a": 1, "k": s_kfs}

    elif effect == "wave":
        deg = 12.0 * amp_mult
        dy = 18.0 * amp_mult
        step = max(1, frames // (4 * cycles))
        r_kfs, p_kfs = [], []
        t = 0
        r_seq = [0.0, deg, 0.0, -deg]
        y_seq = [0.0, -dy, 0.0, dy]
        idx = 0
        while t < frames:
            nxt = min(frames, t + step)
            rs = r_seq[idx % 4]
            re = 0.0 if nxt == frames else r_seq[(idx + 1) % 4]
            ys = y_seq[idx % 4]
            ye = 0.0 if nxt == frames else y_seq[(idx + 1) % 4]
            r_kfs.append(make_kf(t, [rs], [re]))
            p_kfs.append(make_kf_vec(t, [256.0, 256.0 + ys, 0.0], [256.0, 256.0 + ye, 0.0]))
            t = nxt
            idx += 1
        r_kfs.append({"t": frames, "s": [0.0]})
        p_kfs.append({"t": frames, "s": [256.0, 256.0, 0.0]})
        rot = {"a": 1, "k": r_kfs}
        pos = {"a": 1, "k": p_kfs}

    return {
        "o": {"a": 0, "k": 100},
        "r": rot,
        "p": pos,
        "a": {"a": 0, "k": [256.0, 256.0, 0.0]},
        "s": scale,
    }


def overlay_custom_text(img: Image.Image, text: str) -> Image.Image:
    if not text:
        return img
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    font_size = max(24, w // 10)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = max(8, (w - tw) // 2)
    ty = max(8, h - th - int(h * 0.08))

    for ox in (-2, -1, 0, 1, 2):
        for oy in (-2, -1, 0, 1, 2):
            if ox != 0 or oy != 0:
                draw.text((tx + ox, ty + oy), text, font=font, fill=(0, 0, 0, 255))
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
    return canvas


def generate_tgs_bytes(state: Dict[str, Any]) -> bytes:
    raw = state["image_bytes"]
    img = Image.open(io.BytesIO(raw)).convert("RGBA")

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    max_side = max(img.width, img.height)
    square = Image.new("RGBA", (max_side, max_side), (0, 0, 0, 0))
    square.paste(img, ((max_side - img.width) // 2, (max_side - img.height) // 2))

    if state.get("custom_text"):
        square = square.resize((256, 256), Image.Resampling.NEAREST)
        square = overlay_custom_text(square, state["custom_text"])

    render_mode = state["render"]
    if render_mode == "pixel":
        grid_size = 32
        max_colors = 32
        overlap = 0.02
    elif render_mode == "hd":
        grid_size = 64
        max_colors = 44
        overlap = 0.08
    else:
        grid_size = 48
        max_colors = 36
        overlap = 0.08

    layers_data = build_color_runs(
        square,
        grid_size=grid_size,
        max_colors=max_colors,
        overlap_margin=overlap,
    )

    # Все слои внутри единого Null-контроллера (ind=1), чтобы вся картинка вращалась как цельный объект
    shapes: List[Dict[str, Any]] = []
    for idx, ((r, g, b), rects) in enumerate(layers_data):
        items: List[Dict[str, Any]] = []
        for rx, ry, rw, rh in rects:
            items.append(
                {
                    "ty": "rc",
                    "d": 1,
                    "s": {"a": 0, "k": [round(rw, 2), round(rh, 2)]},
                    "p": {"a": 0, "k": [round(rx + rw / 2.0, 2), round(ry + rh / 2.0, 2)]},
                    "r": {"a": 0, "k": 0},
                    "nm": "R",
                }
            )
        items.append(
            {
                "ty": "fl",
                "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1.0]},
                "o": {"a": 0, "k": 100},
                "r": 1,
                "bm": 0,
                "nm": "F",
            }
        )
        items.append(
            {
                "ty": "tr",
                "p": {"a": 0, "k": [0, 0]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [100, 100]},
                "r": {"a": 0, "k": 0},
                "o": {"a": 0, "k": 100},
            }
        )
        shapes.append(
            {
                "ty": "gr",
                "it": items,
                "nm": f"Color_{idx}",
                "bm": 0,
            }
        )

    # 60 FPS и 120 кадров (2.0 сек) — идеально плавное вращение в Telegram без рывков
    fps = 60
    frames = 120
    ks = build_transform(state["effect"], state["speed"], state["amp"], frames)

    lottie = {
        "v": "5.5.2",
        "fr": fps,
        "ip": 0,
        "op": frames,
        "w": 512,
        "h": 512,
        "nm": "Sticker",
        "ddd": 0,
        "assets": [],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "Sprite",
                "sr": 1,
                "ks": ks,
                "ao": 0,
                "shapes": shapes,
                "ip": 0,
                "op": frames,
                "st": 0,
                "bm": 0,
            }
        ],
    }

    json_bytes = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    return gzip.compress(json_bytes, compresslevel=9)


router = Router()


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    if not is_allowed(message.from_user.id):
        return
    await state.clear()
    await message.answer(
        "👋 Отправь мне **PNG / WebP / фото** (лучше без фона), и я сделаю из него плавный анимированный **.tgs** стикер!"
    )


@router.message(BotStates.waiting_text, F.text)
async def handle_custom_text(message: Message, state: FSMContext):
    if not is_allowed(message.from_user.id):
        return
    user_state = get_user_state(message.from_user.id)
    txt = message.text.strip()
    user_state["custom_text"] = "" if txt == "-" else txt[:24]
    await state.clear()

    if user_state.get("image_bytes"):
        await message.answer(
            "✅ Текст сохранён! Выбери настройки и нажми **🚀 Сгенерировать TGS**:",
            reply_markup=build_keyboard(user_state),
        )
    else:
        await message.answer("✅ Текст сохранён! Теперь отправь картинку.")


@router.message(F.photo | F.document | F.sticker)
async def handle_image(message: Message, bot: Bot, state: FSMContext):
    if not is_allowed(message.from_user.id):
        return
    await state.clear()

    file_id = None
    if message.photo:
        file_id = message.photo[-1].file_id
    elif message.document:
        mime = message.document.mime_type or ""
        if mime.startswith("image/"):
            file_id = message.document.file_id
    elif message.sticker and not message.sticker.is_animated and not message.sticker.is_video:
        file_id = message.sticker.file_id

    if not file_id:
        await message.answer("⚠️ Пожалуйста, отправь изображение (PNG, WebP или JPG).")
        return

    tg_file = await bot.get_file(file_id)
    buf = io.BytesIO()
    await bot.download_file(tg_file.file_path, destination=buf)

    user_state = get_user_state(message.from_user.id)
    user_state["image_bytes"] = buf.getvalue()

    await message.answer(
        "✅ Картинка загружена! Выбери настройки и нажми **🚀 Сгенерировать TGS**:",
        reply_markup=build_keyboard(user_state),
    )


@router.callback_query(F.data == "noop")
async def cb_noop(callback: CallbackQuery):
    await callback.answer()


@router.callback_query(F.data.startswith(("eff:", "page:", "spd:", "amp:", "rnd:")))
async def cb_settings(callback: CallbackQuery):
    if not is_allowed(callback.from_user.id):
        await callback.answer()
        return

    user_state = get_user_state(callback.from_user.id)
    key, val = callback.data.split(":", 1)

    if key == "eff":
        user_state["effect"] = val
    elif key == "page":
        user_state["page"] = int(val)
    elif key == "spd":
        user_state["speed"] = val
    elif key == "amp":
        user_state["amp"] = val
    elif key == "rnd":
        user_state["render"] = val

    try:
        await callback.message.edit_reply_markup(reply_markup=build_keyboard(user_state))
    except Exception:
        pass
    await callback.answer()


@router.callback_query(F.data == "set_text")
async def cb_set_text(callback: CallbackQuery, state: FSMContext):
    if not is_allowed(callback.from_user.id):
        await callback.answer()
        return
    await state.set_state(BotStates.waiting_text)
    await callback.message.answer("✍️ Введи текст для стикера (до 24 символов) или `-`, чтобы убрать:")
    await callback.answer()


@router.callback_query(F.data == "generate")
async def cb_generate(callback: CallbackQuery):
    user_id = callback.from_user.id
    if not is_allowed(user_id):
        await callback.answer()
        return

    lock = get_user_lock(user_id)
    if lock.locked():
        await callback.answer("⏳ Стикер уже собирается, подожди секунду...", show_alert=False)
        return

    now = time.monotonic()
    if now - LAST_GEN_TS.get(user_id, 0.0) < 2.0:
        await callback.answer()
        return

    async with lock:
        LAST_GEN_TS[user_id] = time.monotonic()
        user_state = get_user_state(user_id)

        if not user_state.get("image_bytes"):
            await callback.answer("⚠️ Сначала отправь картинку!", show_alert=True)
            return

        await callback.answer("⚙️ Генерирую плавный TGS...")

        try:
            tgs_bytes = await asyncio.to_thread(generate_tgs_bytes, dict(user_state))
            if len(tgs_bytes) > 63 * 1024:
                fallback_state = dict(user_state)
                fallback_state["render"] = "pixel"
                tgs_bytes = await asyncio.to_thread(generate_tgs_bytes, fallback_state)

            doc = BufferedInputFile(tgs_bytes, filename="sticker.tgs")
            await callback.message.answer_sticker(sticker=doc)
        except Exception as exc:
            logger.exception("TGS generation error: %s", exc)
            await callback.message.answer(f"❌ Ошибка генерации: {exc}")


async def main():
    start_health_server()
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    logger.info("Bot polling started")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
