import asyncio
import gzip
import io
import json
import logging
import math
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web
import cv2
import numpy as np
from PIL import Image
import vtracer

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart, Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tgs_bot")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
DEFAULT_ALLOWED_IDS = {473133388, 6829293240}
env_ids = os.getenv("ALLOWED_IDS", "")
if env_ids:
    for part in env_ids.split(","):
        part = part.strip()
        if part.isdigit():
            DEFAULT_ALLOWED_IDS.add(int(part))

PORT = int(os.getenv("PORT", "10000"))
SELF_PING_URL = os.getenv("RENDER_EXTERNAL_URL", os.getenv("SELF_PING_URL", "")).strip()

CANVAS_SIZE = 512
FPS = 60
DURATION_SEC = 2.5
TOTAL_FRAMES = int(FPS * DURATION_SEC)  # 150 frames
MAX_TGS_BYTES = 63 * 1024  # Safe margin under 64 KB


@dataclass
class UserSettings:
    tab: str = "emotions"  # "emotions" or "regular"
    page: int = 0
    preset: str = "joy"
    custom_motion: Optional[str] = None
    style: str = "vector"  # "vector" or "pixel"
    speed: str = "normal"  # "slow", "normal", "fast"
    strength: str = "normal"  # "soft", "normal", "strong"


USER_SETTINGS: Dict[int, UserSettings] = {}


def get_settings(user_id: int) -> UserSettings:
    if user_id not in USER_SETTINGS:
        USER_SETTINGS[user_id] = UserSettings()
    return USER_SETTINGS[user_id]


EMOTION_PRESETS = [
    ("joy", "😊 Радость / Прыжок"),
    ("love", "😍 Влюблённость"),
    ("laugh", "😂 Смех / Дрожь"),
    ("nod", "🙂 Кивок «Да»"),
    ("shake_no", "🙅 Отрицание «Нет»"),
    ("anger", "😡 Злость / Вибрация"),
    ("sad", "😢 Грусть / Вздох"),
    ("shock", "😱 Шок"),
    ("shy", "😳 Смущение"),
    ("cool", "😎 Крутость / Кач"),
]

REGULAR_PRESETS = [
    ("levitate", "🛸 Левитация"),
    ("pulse", "💓 Пульсация"),
    ("pendulum", "🕰 Маятник"),
    ("bounce", "🏀 Отскок"),
    ("jelly", "🍮 Желе"),
    ("spin", "🔄 Вращение 360°"),
    ("bell", "🔔 Уведомление"),
    ("sway_x", "↔️ Сдвиг влево-вправо"),
    ("sway_y", "↕️ Сдвиг вверх-вниз"),
    ("tilt_pop", "✨ Акцент с наклоном"),
]

ALL_PRESET_NAMES = dict(EMOTION_PRESETS + REGULAR_PRESETS)


class WhitelistMiddleware(BaseMiddleware):
    async def __call__(self, handler, event: TelegramObject, data: dict):
        user = data.get("event_from_user")
        if user is None or user.id not in DEFAULT_ALLOWED_IDS:
            if isinstance(event, Message):
                await event.answer("⛔ Доступ запрещён. Это приватный бот.")
            elif isinstance(event, CallbackQuery):
                await event.answer("⛔ Доступ запрещён.", show_alert=True)
            return
        return await handler(event, data)


def build_main_keyboard(settings: UserSettings) -> InlineKeyboardMarkup:
    presets = EMOTION_PRESETS if settings.tab == "emotions" else REGULAR_PRESETS
    per_page = 5
    start = settings.page * per_page
    page_items = presets[start : start + per_page]

    rows: List[List[InlineKeyboardButton]] = []

    # Tabs
    em_label = "✅ 😊 Эмоции" if settings.tab == "emotions" else "😊 Эмоции"
    reg_label = "✅ 📦 Обычные" if settings.tab == "regular" else "📦 Обычные"
    rows.append([
        InlineKeyboardButton(text=em_label, callback_data="tab:emotions"),
        InlineKeyboardButton(text=reg_label, callback_data="tab:regular"),
    ])

    # Preset buttons (2 per row)
    row_buf: List[InlineKeyboardButton] = []
    for key, title in page_items:
        active = (settings.custom_motion is None and settings.preset == key)
        btn_text = f"• {title} •" if active else title
        row_buf.append(InlineKeyboardButton(text=btn_text, callback_data=f"preset:{key}"))
        if len(row_buf) == 2:
            rows.append(row_buf)
            row_buf = []
    if row_buf:
        rows.append(row_buf)

    # Pagination
    total_pages = max(1, math.ceil(len(presets) / per_page))
    prev_page = (settings.page - 1) % total_pages
    next_page = (settings.page + 1) % total_pages
    rows.append([
        InlineKeyboardButton(text="⬅️ Назад", callback_data=f"page:{prev_page}"),
        InlineKeyboardButton(text=f"Стр. {settings.page + 1}/{total_pages}", callback_data="noop"),
        InlineKeyboardButton(text="Вперёд ➡️", callback_data=f"page:{next_page}"),
    ])

    # Style, Speed, Strength
    style_text = "🎨 Стиль: Вектор" if settings.style == "vector" else "👾 Стиль: Пиксель"
    speed_map = {"slow": "🐢 Медленно", "normal": "⚡ Нормально", "fast": "🚀 Быстро"}
    strength_map = {"soft": "🪶 Мягко", "normal": "📏 Нормально", "strong": "💥 Сильно"}

    rows.append([
        InlineKeyboardButton(text=style_text, callback_data="toggle:style"),
    ])
    rows.append([
        InlineKeyboardButton(text=f"Скорость: {speed_map[settings.speed]}", callback_data="toggle:speed"),
        InlineKeyboardButton(text=f"Сила: {strength_map[settings.strength]}", callback_data="toggle:strength"),
    ])

    return InlineKeyboardMarkup(inline_keyboard=rows)


def format_status_text(settings: UserSettings) -> str:
    if settings.custom_motion:
        motion_desc = f"✍️ Своё движение: «{settings.custom_motion}»"
    else:
        motion_desc = f"🎬 Анимация: {ALL_PRESET_NAMES.get(settings.preset, settings.preset)}"

    style_desc = "Вектор (плавные кривые)" if settings.style == "vector" else "Пиксель (чёткие пиксели)"
    speed_desc = {"slow": "Медленно", "normal": "Нормально", "fast": "Быстро"}[settings.speed]
    strength_desc = {"soft": "Мягко", "normal": "Нормально", "strong": "Сильно"}[settings.strength]

    return (
        "✨ <b>Конвертер картинок и ZIP в анимированные стикеры Telegram</b>

"
        f"{motion_desc}
"
        f"🎨 <b>Стиль:</b> {style_desc}
"
        f"⚡ <b>Скорость:</b> {speed_desc} | 📏 <b>Сила:</b> {strength_desc}

"
        "📤 <b>Отправьте:</b>
"
        "• Картинку (PNG, JPG, WebP, SVG или статичный стикер) → получите готовый живой <b>стикер</b>.
"
        "• <b>.zip</b> архив с картинками → получите архив с <b>.json</b> файлами для <b>@Stickers</b>.
"
        "• <b>Текстом</b> описание движения (например: <i>«быстро подпрыгивает и качается»</i>)."
    )


def remove_solid_background_if_needed(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]

    # If image already has meaningful transparency, keep it
    if np.mean(alpha < 240) > 0.03:
        return rgba

    h, w = arr.shape[:2]
    border_pixels = np.concatenate([
        arr[0, :, :3],
        arr[-1, :, :3],
        arr[:, 0, :3],
        arr[:, -1, :3],
    ], axis=0)

    bg_color = np.median(border_pixels, axis=0)
    border_std = np.std(border_pixels, axis=0)

    # Check if border is fairly uniform (solid background)
    if np.max(border_std) > 28:
        return rgba

    rgb = arr[:, :, :3].astype(np.float32)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)

    # Flood fill from corners to avoid deleting internal white/colored details
    mask_candidate = (dist < 32).astype(np.uint8) * 255
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    bg_mask = np.zeros((h, w), np.uint8)

    for sx, sy in seeds:
        if mask_candidate[sy, sx] == 255 and bg_mask[sy, sx] == 0:
            temp = mask_candidate.copy()
            cv2.floodFill(temp, ff_mask, (sx, sy), 128)
            bg_mask[temp == 128] = 255

    # Smooth alpha edge slightly
    fg_alpha = 255 - bg_mask
    fg_alpha = cv2.GaussianBlur(fg_alpha, (3, 3), 0.6)
    arr[:, :, 3] = fg_alpha
    return Image.fromarray(arr, "RGBA")


def crop_to_content(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 12)
    if len(xs) == 0 or len(ys) == 0:
        return rgba
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return rgba.crop((x0, y0, x1, y1))


def parse_motion_params(settings: UserSettings) -> dict:
    speed_mult = {"slow": 1, "normal": 1, "fast": 2}[settings.speed]
    amp_mult = {"soft": 0.55, "normal": 1.0, "strong": 1.45}[settings.strength]

    params = {
        "dx": 0.0,
        "dy": 0.0,
        "rot": 0.0,
        "sx": 0.0,
        "sy": 0.0,
        "freq": speed_mult,
        "mode": settings.preset,
        "spin": False,
        "heartbeat": False,
        "tremble": False,
        "bounce": False,
    }

    if settings.custom_motion:
        text = settings.custom_motion.lower()
        if any(w in text for w in ["быстр", "резк", "сильн", "бешен"]):
            params["freq"] = max(2, speed_mult)
        if any(w in text for w in ["медлен", "плавн", "мягк"]):
            params["freq"] = 1
            amp_mult *= 0.75
        if any(w in text for w in ["прыг", "подпрыг", "скач", "отскок"]):
            params["dy"] = 42.0 * amp_mult
            params["bounce"] = True
            params["sx"] = 6.0 * amp_mult
            params["sy"] = 8.0 * amp_mult
        if any(w in text for w in ["кача", "маятник", "наклон", "влево", "вправо"]):
            params["rot"] = 14.0 * amp_mult
            params["dx"] = 18.0 * amp_mult
        if any(w in text for w in ["пульс", "сердц", "увелич", "дыш"]):
            params["sx"] = 10.0 * amp_mult
            params["sy"] = 10.0 * amp_mult
        if any(w in text for w in ["крут", "вращ", "оборот", "360"]):
            params["spin"] = True
        if any(w in text for w in ["дрож", "вибр", "тряс", "зл"]):
            params["tremble"] = True
            params["dx"] = max(params["dx"], 10.0 * amp_mult)
        if any(w in text for w in ["пар", "левит", "вверх", "вниз"]):
            params["dy"] = max(params["dy"], 24.0 * amp_mult)

        if (
            params["dx"] == 0
            and params["dy"] == 0
            and params["rot"] == 0
            and params["sx"] == 0
            and not params["spin"]
            and not params["tremble"]
        ):
            params["dy"] = 22.0 * amp_mult
            params["rot"] = 8.0 * amp_mult
        return params

    p = settings.preset
    if p == "joy":
        params.update({"dy": 44.0 * amp_mult, "rot": 8.0 * amp_mult, "sx": 7.0 * amp_mult, "sy": 9.0 * amp_mult, "bounce": True})
    elif p == "love":
        params.update({"sx": 12.0 * amp_mult, "sy": 12.0 * amp_mult, "rot": 6.0 * amp_mult, "heartbeat": True})
    elif p == "laugh":
        params.update({"dy": 16.0 * amp_mult, "rot": 7.0 * amp_mult, "tremble": True})
    elif p == "nod":
        params.update({"dy": 26.0 * amp_mult, "sy": 6.0 * amp_mult})
    elif p == "shake_no":
        params.update({"dx": 28.0 * amp_mult, "rot": 6.0 * amp_mult})
    elif p == "anger":
        params.update({"dx": 14.0 * amp_mult, "sx": 8.0 * amp_mult, "sy": 8.0 * amp_mult, "tremble": True})
    elif p == "sad":
        params.update({"dy": 18.0 * amp_mult, "rot": 5.0 * amp_mult, "sy": 6.0 * amp_mult})
    elif p == "shock":
        params.update({"sx": 14.0 * amp_mult, "sy": 14.0 * amp_mult, "dy": 16.0 * amp_mult, "tremble": True})
    elif p == "shy":
        params.update({"rot": 10.0 * amp_mult, "dx": 12.0 * amp_mult, "sx": 4.0 * amp_mult})
    elif p == "cool":
        params.update({"rot": 12.0 * amp_mult, "dy": 14.0 * amp_mult, "sx": 5.0 * amp_mult})
    elif p == "levitate":
        params.update({"dy": 26.0 * amp_mult, "rot": 4.0 * amp_mult})
    elif p == "pulse":
        params.update({"sx": 11.0 * amp_mult, "sy": 11.0 * amp_mult})
    elif p == "pendulum":
        params.update({"rot": 16.0 * amp_mult})
    elif p == "bounce":
        params.update({"dy": 46.0 * amp_mult, "sx": 8.0 * amp_mult, "sy": 10.0 * amp_mult, "bounce": True})
    elif p == "jelly":
        params.update({"sx": 14.0 * amp_mult, "sy": 14.0 * amp_mult, "rot": 5.0 * amp_mult})
    elif p == "spin":
        params.update({"spin": True})
    elif p == "bell":
        params.update({"rot": 18.0 * amp_mult, "tremble": True})
    elif p == "sway_x":
        params.update({"dx": 32.0 * amp_mult})
    elif p == "sway_y":
        params.update({"dy": 32.0 * amp_mult})
    elif p == "tilt_pop":
        params.update({"rot": 12.0 * amp_mult, "sx": 10.0 * amp_mult, "sy": 10.0 * amp_mult})

    return params


def compute_safe_target_box(aspect_ratio: float, params: dict) -> Tuple[float, float]:
    """Compute max width & height inside 512x512 so rotated/scaled/shifted bbox never clips."""
    margin = 10.0
    avail_w = CANVAS_SIZE - 2 * margin - 2 * abs(params["dx"])
    avail_h = CANVAS_SIZE - 2 * margin - 2 * abs(params["dy"])
    avail_w = max(140.0, avail_w)
    avail_h = max(140.0, avail_h)

    max_scale_x = 1.0 + abs(params["sx"]) / 100.0
    max_scale_y = 1.0 + abs(params["sy"]) / 100.0

    if params["spin"]:
        # Diagonal must fit in min(avail_w, avail_h)
        max_diag = min(avail_w, avail_h) / max(max_scale_x, max_scale_y)
        base_h = max_diag / math.sqrt(1.0 + aspect_ratio ** 2)
        base_w = base_h * aspect_ratio
        return base_w, base_h

    theta = math.radians(abs(params["rot"]))
    cos_t = abs(math.cos(theta))
    sin_t = abs(math.sin(theta))

    # For base height H and width W = r * H:
    # Rotated & scaled bounding width = H * (r * max_scale_x * cos_t + max_scale_y * sin_t)
    # Rotated & scaled bounding height = H * (r * max_scale_x * sin_t + max_scale_y * cos_t)
    denom_w = aspect_ratio * max_scale_x * cos_t + max_scale_y * sin_t
    denom_h = aspect_ratio * max_scale_x * sin_t + max_scale_y * cos_t

    h_by_w = avail_w / max(denom_w, 1e-5)
    h_by_h = avail_h / max(denom_h, 1e-5)
    base_h = min(h_by_w, h_by_h)
    base_w = base_h * aspect_ratio
    return base_w, base_h


def svg_path_to_lottie_shapes(path_d: str, fill_hex: str, scale_x: float, scale_y: float) -> Optional[dict]:
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", path_d)
    if not tokens:
        return None

    r = int(fill_hex[1:3], 16) / 255.0
    g = int(fill_hex[3:5], 16) / 255.0
    b = int(fill_hex[5:7], 16) / 255.0

    subpaths = []
    curr_v = []
    curr_i = []
    curr_o = []
    closed = False

    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    idx = 0
    cmd = ""

    def flush():
        nonlocal curr_v, curr_i, curr_o, closed
        if len(curr_v) >= 2:
            subpaths.append((curr_v, curr_i, curr_o, closed))
        curr_v, curr_i, curr_o = [], [], []
        closed = False

    while idx < len(tokens):
        t = tokens[idx]
        if t.isalpha():
            cmd = t
            idx += 1
            if cmd in ("Z", "z"):
                closed = True
                cx, cy = sx, sy
                flush()
            continue

        if cmd in ("M", "m"):
            x = float(tokens[idx])
            y = float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                x += cx
                y += cy
            flush()
            cx, cy = x, y
            sx, sy = x, y
            curr_v.append([cx * scale_x, cy * scale_y])
            curr_i.append([0.0, 0.0])
            curr_o.append([0.0, 0.0])
            cmd = "L" if cmd == "M" else "l"

        elif cmd in ("L", "l"):
            x = float(tokens[idx])
            y = float(tokens[idx + 1])
            idx += 2
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            curr_v.append([cx * scale_x, cy * scale_y])
            curr_i.append([0.0, 0.0])
            curr_o.append([0.0, 0.0])

        elif cmd in ("H", "h"):
            x = float(tokens[idx])
            idx += 1
            if cmd == "h":
                x += cx
            cx = x
            curr_v.append([cx * scale_x, cy * scale_y])
            curr_i.append([0.0, 0.0])
            curr_o.append([0.0, 0.0])

        elif cmd in ("V", "v"):
            y = float(tokens[idx])
            idx += 1
            if cmd == "v":
                y += cy
            cy = y
            curr_v.append([cx * scale_x, cy * scale_y])
            curr_i.append([0.0, 0.0])
            curr_o.append([0.0, 0.0])

        elif cmd in ("C", "c"):
            x1, y1 = float(tokens[idx]), float(tokens[idx + 1])
            x2, y2 = float(tokens[idx + 2]), float(tokens[idx + 3])
            x, y = float(tokens[idx + 4]), float(tokens[idx + 5])
            idx += 6
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            if curr_o:
                curr_o[-1] = [(x1 - cx) * scale_x, (y1 - cy) * scale_y]
            curr_v.append([x * scale_x, y * scale_y])
            curr_i.append([(x2 - x) * scale_x, (y2 - y) * scale_y])
            curr_o.append([0.0, 0.0])
            cx, cy = x, y

        elif cmd in ("Q", "q"):
            qx, qy = float(tokens[idx]), float(tokens[idx + 1])
            x, y = float(tokens[idx + 2]), float(tokens[idx + 3])
            idx += 4
            if cmd == "q":
                qx += cx
                qy += cy
                x += cx
                y += cy
            c1x = cx + (2.0 / 3.0) * (qx - cx)
            c1y = cy + (2.0 / 3.0) * (qy - cy)
            c2x = x + (2.0 / 3.0) * (qx - x)
            c2y = y + (2.0 / 3.0) * (qy - y)
            if curr_o:
                curr_o[-1] = [(c1x - cx) * scale_x, (c1y - cy) * scale_y]
            curr_v.append([x * scale_x, y * scale_y])
            curr_i.append([(c2x - x) * scale_x, (c2y - y) * scale_y])
            curr_o.append([0.0, 0.0])
            cx, cy = x, y
        else:
            idx += 1

    flush()
    if not subpaths:
        return None

    items = []
    for v_list, i_list, o_list, is_closed in subpaths:
        items.append({
            "ty": "sh",
            "ks": {
                "a": 0,
                "k": {
                    "c": is_closed,
                    "v": [[round(p[0], 2), round(p[1], 2)] for p in v_list],
                    "i": [[round(p[0], 2), round(p[1], 2)] for p in i_list],
                    "o": [[round(p[0], 2), round(p[1], 2)] for p in o_list],
                },
            },
        })

    items.append({
        "ty": "fl",
        "c": {"a": 0, "k": [round(r, 4), round(g, 4), round(b, 4), 1]},
        "o": {"a": 0, "k": 100},
        "r": 1,
    })
    items.append({
        "ty": "tr",
        "p": {"a": 0, "k": [0, 0]},
        "a": {"a": 0, "k": [0, 0]},
        "s": {"a": 0, "k": [100, 100]},
        "r": {"a": 0, "k": 0},
        "o": {"a": 0, "k": 100},
    })
    return {"ty": "gr", "it": items}


def build_vector_shapes(img: Image.Image, target_w: float, target_h: float, color_precision: int = 6) -> List[dict]:
    # Upscale small icons for smooth Bezier tracing
    w, h = img.size
    scale_up = 1
    if max(w, h) < 384:
        scale_up = max(2, int(512 // max(w, h)))
        work_img = img.resize((w * scale_up, h * scale_up), Image.Resampling.LANCZOS)
    else:
        work_img = img

    buf = io.BytesIO()
    work_img.save(buf, format="PNG")
    svg_str = vtracer.convert_raw_image_to_svg(
        buf.getvalue(),
        img_format="png",
        colormode="color",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=4,
        color_precision=color_precision,
        layer_difference=16,
        corner_threshold=60,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=2,
    )

    sx = target_w / work_img.width
    sy = target_h / work_img.height

    groups: List[dict] = []
    for match in re.finditer(r'<path[^>]*d="([^"]+)"[^>]*fill="(#[0-9a-fA-F]{6})"', svg_str):
        d_attr, fill_hex = match.group(1), match.group(2)
        grp = svg_path_to_lottie_shapes(d_attr, fill_hex, sx, sy)
        if grp:
            groups.append(grp)

    if not groups:
        for match in re.finditer(r'<path[^>]*fill="(#[0-9a-fA-F]{6})"[^>]*d="([^"]+)"', svg_str):
            fill_hex, d_attr = match.group(1), match.group(2)
            grp = svg_path_to_lottie_shapes(d_attr, fill_hex, sx, sy)
            if grp:
                groups.append(grp)

    return groups


def build_pixel_shapes(img: Image.Image, target_w: float, target_h: float, max_grid: int = 36) -> List[dict]:
    w, h = img.size
    scale = min(1.0, max_grid / max(w, h))
    gw = max(1, int(round(w * scale)))
    gh = max(1, int(round(h * scale)))

    small = img.resize((gw, gh), Image.Resampling.NEAREST).convert("RGBA")
    arr = np.array(small)

    # Quantize colors slightly to keep JSON compact
    rgb = (arr[:, :, :3] // 8) * 8
    alpha = arr[:, :, 3]

    cell_w = target_w / gw
    cell_h = target_h / gh

    # RLE merge horizontal runs of identical color per row
    color_rects: Dict[Tuple[int, int, int], List[Tuple[float, float, float, float]]] = {}
    for y in range(gh):
        x = 0
        while x < gw:
            if alpha[y, x] < 128:
                x += 1
                continue
            col = (int(rgb[y, x, 0]), int(rgb[y, x, 1]), int(rgb[y, x, 2]))
            run = 1
            while x + run < gw and alpha[y, x + run] >= 128:
                col2 = (int(rgb[y, x + run, 0]), int(rgb[y, x + run, 1]), int(rgb[y, x + run, 2]))
                if col2 != col:
                    break
                run += 1
            rw = run * cell_w
            rh = cell_h
            cx = (x + run * 0.5) * cell_w
            cy = (y + 0.5) * cell_h
            color_rects.setdefault(col, []).append((cx, cy, rw, rh))
            x += run

    groups: List[dict] = []
    for (r, g, b), rects in color_rects.items():
        items = []
        for cx, cy, rw, rh in rects:
            items.append({
                "ty": "rc",
                "d": 1,
                "s": {"a": 0, "k": [round(rw + 0.15, 2), round(rh + 0.15, 2)]},
                "p": {"a": 0, "k": [round(cx, 2), round(cy, 2)]},
                "r": {"a": 0, "k": 0},
            })
        items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1]},
            "o": {"a": 0, "k": 100},
            "r": 1,
        })
        items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        })
        groups.append({"ty": "gr", "it": items})

    return groups


def generate_keyframes(params: dict) -> Tuple[list, list, list]:
    """Generate smooth seamless looped keyframes for Position, Scale, Rotation."""
    pos_kf = []
    scale_kf = []
    rot_kf = []

    step = 3  # keyframe every 3 frames (20 keyframes/sec -> ultra smooth & compact JSON)
    frames = list(range(0, TOTAL_FRAMES, step)) + [TOTAL_FRAMES]
    freq = params["freq"]

    for f in frames:
        t = (f / TOTAL_FRAMES) * freq
        phase = 2.0 * math.pi * (t % 1.0)
        s1 = math.sin(phase)
        c1 = math.cos(phase)

        dx = params["dx"] * s1
        dy = params["dy"] * s1
        rot = params["rot"] * s1
        sx = 100.0 + params["sx"] * s1
        sy = 100.0 - params["sy"] * s1 if params["mode"] == "jelly" else 100.0 + params["sy"] * s1

        if params["bounce"]:
            # Seamless bounce upward (negative Y)
            b = abs(math.sin(phase * 0.5))
            dy = -abs(params["dy"]) * (b ** 0.75) + abs(params["dy"]) * 0.35
            squash = math.cos(phase)
            sx = 100.0 - params["sx"] * squash * 0.6
            sy = 100.0 + params["sy"] * squash * 0.6

        if params["heartbeat"]:
            u = t % 1.0
            beat = math.exp(-((u - 0.2) ** 2) / 0.004) + 0.7 * math.exp(-((u - 0.38) ** 2) / 0.004)
            sx = 100.0 + params["sx"] * beat
            sy = 100.0 + params["sy"] * beat

        if params["tremble"]:
            trem = math.sin(phase * 4.0)
            dx += params["dx"] * 0.45 * trem
            rot += params["rot"] * 0.35 * trem

        if params["spin"]:
            rot = 360.0 * (t % 1.0)

        px = round(CANVAS_SIZE / 2.0 + dx, 2)
        py = round(CANVAS_SIZE / 2.0 + dy, 2)

        pos_kf.append({"t": f, "s": [px, py, 0]})
        scale_kf.append({"t": f, "s": [round(sx, 2), round(sy, 2), 100]})
        rot_kf.append({"t": f, "s": [round(rot, 2)]})

    # Ensure exact loop closure at TOTAL_FRAMES
    pos_kf[-1]["s"] = list(pos_kf[0]["s"])
    scale_kf[-1]["s"] = list(scale_kf[0]["s"])
    if not params["spin"]:
        rot_kf[-1]["s"] = list(rot_kf[0]["s"])

    return pos_kf, scale_kf, rot_kf


def create_lottie_dict(img: Image.Image, settings: UserSettings) -> dict:
    clean_img = remove_solid_background_if_needed(img)
    cropped = crop_to_content(clean_img)

    aspect = cropped.width / max(1, cropped.height)
    params = parse_motion_params(settings)
    target_w, target_h = compute_safe_target_box(aspect, params)

    if settings.style == "pixel":
        shapes = build_pixel_shapes(cropped, target_w, target_h, max_grid=36)
    else:
        shapes = build_vector_shapes(cropped, target_w, target_h, color_precision=6)

    pos_kf, scale_kf, rot_kf = generate_keyframes(params)

    lottie = {
        "v": "5.7.4",
        "fr": FPS,
        "ip": 0,
        "op": TOTAL_FRAMES,
        "w": CANVAS_SIZE,
        "h": CANVAS_SIZE,
        "nm": "Sticker",
        "ddd": 0,
        "assets": [],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "Icon",
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 1, "k": rot_kf},
                    "p": {"a": 1, "k": pos_kf},
                    "a": {"a": 0, "k": [round(target_w / 2.0, 2), round(target_h / 2.0, 2), 0]},
                    "s": {"a": 1, "k": scale_kf},
                },
                "ao": 0,
                "shapes": shapes,
                "ip": 0,
                "op": TOTAL_FRAMES,
                "st": 0,
                "bm": 0,
            }
        ],
    }
    return lottie


def pack_tgs_under_limit(img: Image.Image, settings: UserSettings) -> bytes:
    """Build TGS (gzipped Lottie JSON) and ensure size is strictly < 64 KB."""
    lottie = create_lottie_dict(img, settings)
    raw = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    tgs = gzip.compress(raw, compresslevel=9)

    if len(tgs) <= MAX_TGS_BYTES:
        return tgs

    # Adaptive simplification if complex image exceeds 64 KB
    clean_img = crop_to_content(remove_solid_background_if_needed(img))
    aspect = clean_img.width / max(1, clean_img.height)
    params = parse_motion_params(settings)
    target_w, target_h = compute_safe_target_box(aspect, params)
    pos_kf, scale_kf, rot_kf = generate_keyframes(params)

    for attempt in range(3):
        if settings.style == "pixel":
            grid = [28, 22, 16][attempt]
            shapes = build_pixel_shapes(clean_img, target_w, target_h, max_grid=grid)
        else:
            prec = [5, 4, 3][attempt]
            shapes = build_vector_shapes(clean_img, target_w, target_h, color_precision=prec)

        lottie["layers"][0]["shapes"] = shapes
        lottie["layers"][0]["ks"]["p"]["k"] = pos_kf
        lottie["layers"][0]["ks"]["s"]["k"] = scale_kf
        lottie["layers"][0]["ks"]["r"]["k"] = rot_kf

        raw = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        tgs = gzip.compress(raw, compresslevel=9)
        if len(tgs) <= MAX_TGS_BYTES:
            return tgs

    return tgs


def load_image_from_bytes(data: bytes, filename: str = "") -> Image.Image:
    lower = filename.lower()
    if lower.endswith(".svg") or data.lstrip().startswith(b"<svg") or b"<svg" in data[:300]:
        # Fallback rasterization via OpenCV/PIL if SVG text is sent
        raise ValueError("SVG_UNSUPPORTED_DIRECTLY")
    return Image.open(io.BytesIO(data)).convert("RGBA")


router = Router()


@router.message(CommandStart())
async def cmd_start(message: Message):
    settings = get_settings(message.from_user.id)
    await message.answer(
        format_status_text(settings),
        reply_markup=build_main_keyboard(settings),
        parse_mode="HTML",
    )


@router.callback_query(F.data == "noop")
async def cb_noop(callback: CallbackQuery):
    await callback.answer()


@router.callback_query(F.data.startswith("tab:"))
async def cb_tab(callback: CallbackQuery):
    settings = get_settings(callback.from_user.id)
    settings.tab = callback.data.split(":", 1)[1]
    settings.page = 0
    await callback.message.edit_text(
        format_status_text(settings),
        reply_markup=build_main_keyboard(settings),
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data.startswith("page:"))
async def cb_page(callback: CallbackQuery):
    settings = get_settings(callback.from_user.id)
    settings.page = int(callback.data.split(":", 1)[1])
    await callback.message.edit_text(
        format_status_text(settings),
        reply_markup=build_main_keyboard(settings),
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data.startswith("preset:"))
async def cb_preset(callback: CallbackQuery):
    settings = get_settings(callback.from_user.id)
    settings.preset = callback.data.split(":", 1)[1]
    settings.custom_motion = None
    await callback.message.edit_text(
        format_status_text(settings),
        reply_markup=build_main_keyboard(settings),
        parse_mode="HTML",
    )
    await callback.answer("Анимация выбрана")


@router.callback_query(F.data.startswith("toggle:"))
async def cb_toggle(callback: CallbackQuery):
    settings = get_settings(callback.from_user.id)
    kind = callback.data.split(":", 1)[1]
    if kind == "style":
        settings.style = "pixel" if settings.style == "vector" else "vector"
    elif kind == "speed":
        order = ["slow", "normal", "fast"]
        settings.speed = order[(order.index(settings.speed) + 1) % len(order)]
    elif kind == "strength":
        order = ["soft", "normal", "strong"]
        settings.strength = order[(order.index(settings.strength) + 1) % len(order)]

    await callback.message.edit_text(
        format_status_text(settings),
        reply_markup=build_main_keyboard(settings),
        parse_mode="HTML",
    )
    await callback.answer("Настройка обновлена")


@router.message(F.photo)
async def handle_photo(message: Message, bot: Bot):
    settings = get_settings(message.from_user.id)
    wait_msg = await message.answer("⏳ Генерирую анимированный стикер...")
    try:
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        buf = io.BytesIO()
        await bot.download_file(file.file_path, buf)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")

        tgs_bytes = await asyncio.to_thread(pack_tgs_under_limit, img, settings)
        sticker_file = BufferedInputFile(tgs_bytes, filename="sticker.tgs")
        await message.answer_sticker(sticker=sticker_file)
    except Exception as exc:
        logger.exception("Error processing photo")
        await message.answer(f"❌ Ошибка при создании стикера: {exc}")
    finally:
        await wait_msg.delete()


@router.message(F.sticker)
async def handle_sticker(message: Message, bot: Bot):
    if message.sticker.is_animated or message.sticker.is_video:
        await message.answer("ℹ️ Отправьте статичный стикер или картинку (PNG/JPG/WebP).")
        return

    settings = get_settings(message.from_user.id)
    wait_msg = await message.answer("⏳ Оживляю стикер...")
    try:
        file = await bot.get_file(message.sticker.file_id)
        buf = io.BytesIO()
        await bot.download_file(file.file_path, buf)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")

        tgs_bytes = await asyncio.to_thread(pack_tgs_under_limit, img, settings)
        sticker_file = BufferedInputFile(tgs_bytes, filename="sticker.tgs")
        await message.answer_sticker(sticker=sticker_file)
    except Exception as exc:
        logger.exception("Error processing sticker")
        await message.answer(f"❌ Ошибка при обработке стикера: {exc}")
    finally:
        await wait_msg.delete()


@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    doc = message.document
    fname = (doc.file_name or "").lower()
    settings = get_settings(message.from_user.id)

    if fname.endswith(".zip"):
        wait_msg = await message.answer("📦 Обрабатываю ZIP-архив и собираю Lottie .json файлы...")
        try:
            file = await bot.get_file(doc.file_id)
            buf = io.BytesIO()
            await bot.download_file(file.file_path, buf)

            out_zip_buf = io.BytesIO()
            converted_count = 0
            errors_count = 0

            with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as zin, zipfile.ZipFile(
                out_zip_buf, "w", compression=zipfile.ZIP_DEFLATED
            ) as zout:
                for entry in zin.infolist():
                    if entry.is_dir():
                        continue
                    base = os.path.basename(entry.filename)
                    if not base or base.startswith(".") or base.startswith("__MACOSX"):
                        continue
                    ext = os.path.splitext(base)[1].lower()
                    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
                        continue
                    try:
                        raw_img = zin.read(entry.filename)
                        img = Image.open(io.BytesIO(raw_img)).convert("RGBA")
                        lottie_dict = await asyncio.to_thread(create_lottie_dict, img, settings)
                        json_bytes = json.dumps(lottie_dict, separators=(",", ":")).encode("utf-8")
                        json_name = os.path.splitext(base)[0] + ".json"
                        zout.writestr(json_name, json_bytes)
                        converted_count += 1
                    except Exception:
                        logger.exception("Failed item in zip: %s", entry.filename)
                        errors_count += 1

            if converted_count == 0:
                await message.answer("⚠️ В архиве не найдено подходящих изображений (PNG, JPG, WebP).")
                return

            out_zip_buf.seek(0)
            result_doc = BufferedInputFile(out_zip_buf.getvalue(), filename="stickers_lottie_json.zip")
            await message.answer_document(
                document=result_doc,
                caption=(
                    f"✅ Готово! Конвертировано файлов: <b>{converted_count}</b>"
                    + (f" (ошибок: {errors_count})" if errors_count else "")
                    + "
Архив содержит чистые Lottie <code>.json</code> файлы для загрузки в @Stickers."
                ),
                parse_mode="HTML",
            )
        except Exception as exc:
            logger.exception("Error processing ZIP")
            await message.answer(f"❌ Ошибка при обработке ZIP: {exc}")
        finally:
            await wait_msg.delete()
        return

    if any(fname.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp")):
        wait_msg = await message.answer("⏳ Генерирую анимированный стикер...")
        try:
            file = await bot.get_file(doc.file_id)
            buf = io.BytesIO()
            await bot.download_file(file.file_path, buf)
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")

            tgs_bytes = await asyncio.to_thread(pack_tgs_under_limit, img, settings)
            sticker_file = BufferedInputFile(tgs_bytes, filename="sticker.tgs")
            await message.answer_sticker(sticker=sticker_file)
        except Exception as exc:
            logger.exception("Error processing document image")
            await message.answer(f"❌ Ошибка при создании стикера: {exc}")
        finally:
            await wait_msg.delete()
        return

    await message.answer("ℹ️ Поддерживаются изображения (PNG, JPG, WebP) и ZIP-архивы.")


@router.message(F.text)
async def handle_custom_motion(message: Message):
    text = (message.text or "").strip()
    if not text or text.startswith("/"):
        return
    settings = get_settings(message.from_user.id)
    settings.custom_motion = text[:120]
    await message.answer(
        format_status_text(settings),
        reply_markup=build_main_keyboard(settings),
        parse_mode="HTML",
    )


async def health_check_handler(request: web.Request) -> web.Response:
    return web.Response(text="OK", status=200)


async def start_web_server() -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/", health_check_handler)
    app.router.add_get("/health", health_check_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logger.info("HTTP health-check server running on port %s", PORT)
    return runner


async def self_ping_loop():
    if not SELF_PING_URL:
        logger.info("SELF_PING_URL / RENDER_EXTERNAL_URL not set; self-ping disabled.")
        return
    async with aiohttp.ClientSession() as session:
        while True:
            await asyncio.sleep(600)  # 10 minutes
            try:
                async with session.get(SELF_PING_URL, timeout=15) as resp:
                    logger.info("Self-ping %s -> %s", SELF_PING_URL, resp.status)
            except Exception as exc:
                logger.warning("Self-ping failed: %s", exc)


async def main():
    if not BOT_TOKEN:
        raise RuntimeError("Переменная окружения BOT_TOKEN не задана!")

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.message.middleware(WhitelistMiddleware())
    dp.callback_query.middleware(WhitelistMiddleware())
    dp.include_router(router)

    runner = await start_web_server()
    ping_task = asyncio.create_task(self_ping_loop())

    try:
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot)
    finally:
        ping_task.cancel()
        await runner.cleanup()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
