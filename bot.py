import asyncio
import gzip
import io
import json
import logging
import math
import os
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web
import cv2
import numpy as np
from PIL import Image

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
MAX_TGS_BYTES = 63 * 1024  # Strictly under 64 KB


@dataclass
class UserSettings:
    category: str = "emotions"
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


CATEGORIES = [
    ("emotions", "😊 Эмоции (20)"),
    ("basic", "📦 Обычные (20)"),
    ("physics", "⚡ Динамика (15)"),
    ("reactions", "🎭 Реакции (15)"),
]

PRESETS_BY_CAT: Dict[str, List[Tuple[str, str]]] = {
    "emotions": [
        ("joy", "😊 Радость"),
        ("love", "😍 Влюблённость"),
        ("laugh", "😂 Смех"),
        ("nod", "🙂 Кивок Да"),
        ("shake_no", "🙅 Нет-нет"),
        ("anger", "😡 Злость"),
        ("sad", "😢 Грусть"),
        ("shock", "😱 Шок"),
        ("shy", "😳 Смущение"),
        ("cool", "😎 Крутость"),
        ("cry_sob", "😭 Рыдание"),
        ("wink", "😉 Подмигивание"),
        ("yawn", "🥱 Зевок"),
        ("dizzy", "😵 Головокружение"),
        ("party", "🥳 Праздник"),
        ("evil", "😈 Коварство"),
        ("freeze", "🥶 Озноб"),
        ("hot", "🥵 Жара"),
        ("think", "🤔 Раздумье"),
        ("plead", "🥺 Умиление"),
    ],
    "basic": [
        ("levitate", "🛸 Левитация"),
        ("pulse", "💓 Пульс"),
        ("pendulum", "🕰 Маятник"),
        ("bounce", "🏀 Отскок"),
        ("jelly", "🍮 Желе"),
        ("spin", "🔄 Вращение 360°"),
        ("bell", "🔔 Звонок"),
        ("sway_x", "↔️ Влево-вправо"),
        ("sway_y", "↕️ Вверх-вниз"),
        ("tilt_pop", "✨ Наклон-поп"),
        ("breathe", "🌬 Дыхание"),
        ("wobble", "〰️ Покачивание"),
        ("float_diag", "↗️ Диагональ"),
        ("rock_boat", "⛵ Лодочка"),
        ("tick_tock", "⏱ Тик-так"),
        ("zoom_in_out", "🔍 Зум"),
        ("stretch_h", "↔️ Растяжка шир."),
        ("stretch_v", "↕️ Растяжка выс."),
        ("orbit_small", "🪐 Орбита"),
        ("gentle_wave", "🌊 Волна"),
    ],
    "physics": [
        ("spring_up", "🦘 Пружина вверх"),
        ("spring_side", "🪀 Пружина вбок"),
        ("recoil", "💥 Отдача"),
        ("vibrate_fast", "📳 Вибрация"),
        ("quiver", "⚡ Мелкая дрожь"),
        ("squash_drop", "💧 Капля"),
        ("rubber_band", "🎗 Резинка"),
        ("flip_swing", "🔄 Размах"),
        ("earthquake", "🌋 Землетрясение"),
        ("piston", "⚙️ Поршень"),
        ("trampoline", "🤸 Батут"),
        ("gyro", "🧭 Гироскоп"),
        ("slingshot", "🏹 Рогатка"),
        ("hammer", "🔨 Удар сверху"),
        ("kick_right", "👟 Пинок вбок"),
    ],
    "reactions": [
        ("applause", "👏 Аплодисменты"),
        ("alert", "🚨 Тревога"),
        ("cheer", "🙌 Ура!"),
        ("panic", "😱 Паника"),
        ("hypno", "🌀 Гипноз"),
        ("sneak", "👀 Выглядывание"),
        ("bow", "🙇 Поклон"),
        ("salute", "🫡 Салют"),
        ("dance_groove", "💃 Танец грув"),
        ("dance_hop", "🕺 Танец прыг"),
        ("drunk_sway", "🥴 Пьяный кач"),
        ("hiccup", "🤭 Икота"),
        ("sneeze", "🤧 Чих"),
        ("heartbeat_fast", "💗 Частый пульс"),
        ("celebrate_pop", "🎉 Салют-поп"),
    ],
}

ALL_PRESET_NAMES: Dict[str, str] = {}
for _cat_items in PRESETS_BY_CAT.values():
    for _k, _v in _cat_items:
        ALL_PRESET_NAMES[_k] = _v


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
    presets = PRESETS_BY_CAT.get(settings.category, PRESETS_BY_CAT["emotions"])
    per_page = 6
    total_pages = max(1, math.ceil(len(presets) / per_page))
    settings.page = max(0, min(settings.page, total_pages - 1))

    start = settings.page * per_page
    page_items = presets[start : start + per_page]

    rows: List[List[InlineKeyboardButton]] = []

    cat_buttons = []
    for cat_key, cat_title in CATEGORIES:
        label = f"✅ {cat_title}" if settings.category == cat_key else cat_title
        cat_buttons.append(InlineKeyboardButton(text=label, callback_data=f"cat:{cat_key}"))
    rows.append(cat_buttons[:2])
    rows.append(cat_buttons[2:])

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

    prev_page = (settings.page - 1) % total_pages
    next_page = (settings.page + 1) % total_pages
    rows.append([
        InlineKeyboardButton(text="⬅️ Назад", callback_data=f"page:{prev_page}"),
        InlineKeyboardButton(text=f"Стр. {settings.page + 1}/{total_pages}", callback_data="noop"),
        InlineKeyboardButton(text="Вперёд ➡️", callback_data=f"page:{next_page}"),
    ])

    style_text = "🎨 Стиль: Вектор HD" if settings.style == "vector" else "👾 Стиль: Пиксель"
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
        motion_desc = f"🎬 Анимация: <b>{ALL_PRESET_NAMES.get(settings.preset, settings.preset)}</b>"

    style_desc = "Вектор HD (точные контуры и вырезы)" if settings.style == "vector" else "Пиксель (чёткие пиксели)"
    speed_desc = {"slow": "Медленно", "normal": "Нормально", "fast": "Быстро"}[settings.speed]
    strength_desc = {"soft": "Мягко", "normal": "Нормально", "strong": "Сильно"}[settings.strength]

    return (
        "✨ <b>Конвертер картинок и ZIP в стикеры Telegram (70 анимаций)</b>\n\n"
        f"{motion_desc}\n"
        f"🎨 <b>Стиль:</b> {style_desc}\n"
        f"⚡ <b>Скорость:</b> {speed_desc} | 📏 <b>Сила:</b> {strength_desc}\n\n"
        "📤 <b>Отправьте:</b>\n"
        "• Картинку (PNG, JPG, WebP или статичный стикер) → получите готовый живой <b>стикер</b>.\n"
        "• <b>.zip</b> архив с картинками → получите архив с <b>.json</b> файлами для <b>@Stickers</b>.\n"
        "• <b>Текстом</b> описание движения (например: <i>«быстро подпрыгивает и качается»</i>)."
    )


def remove_solid_background_if_needed(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]

    if np.mean(alpha < 240) > 0.03:
        fg = alpha >= 160
        if np.any(fg):
            rgb = arr[:, :, :3].copy()
            kernel = np.ones((3, 3), np.uint8)
            dilated_rgb = cv2.dilate(rgb, kernel, iterations=1)
            edge_mask = (alpha > 15) & (alpha < 180)
            rgb[edge_mask] = dilated_rgb[edge_mask]
            arr[:, :, :3] = rgb
        return Image.fromarray(arr, "RGBA")

    h, w = arr.shape[:2]
    border_pixels = np.concatenate([
        arr[0, :, :3],
        arr[-1, :, :3],
        arr[:, 0, :3],
        arr[:, -1, :3],
    ], axis=0)

    bg_color = np.median(border_pixels, axis=0)
    border_std = np.std(border_pixels, axis=0)

    if np.max(border_std) > 28:
        return rgba

    rgb = arr[:, :, :3].astype(np.float32)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)

    mask_candidate = (dist < 30).astype(np.uint8) * 255
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    bg_mask = np.zeros((h, w), np.uint8)

    for sx, sy in seeds:
        if mask_candidate[sy, sx] == 255 and bg_mask[sy, sx] == 0:
            temp = mask_candidate.copy()
            cv2.floodFill(temp, ff_mask, (sx, sy), 128)
            bg_mask[temp == 128] = 255

    fg_alpha = 255 - bg_mask
    eroded_fg = cv2.erode(fg_alpha, np.ones((3, 3), np.uint8), iterations=1)
    rim = (fg_alpha > 0) & (eroded_fg == 0)
    if np.any(rim):
        clean_rgb = cv2.dilate(arr[:, :, :3], np.ones((3, 3), np.uint8), iterations=1)
        arr[:, :, :3][rim] = clean_rgb[rim]

    arr[:, :, 3] = fg_alpha
    return Image.fromarray(arr, "RGBA")


def crop_to_content(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 20)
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
        "phase_shift": False,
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
        if any(w in text for w in ["пульс", "сердц", "увелич", "дыш", "вспуч"]):
            params["sx"] = 12.0 * amp_mult
            params["sy"] = 12.0 * amp_mult
        if any(w in text for w in ["волн"]):
            params["dx"] = 18.0 * amp_mult
            params["dy"] = 14.0 * amp_mult
            params["rot"] = 8.0 * amp_mult
            params["phase_shift"] = True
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
    mapping = {
        "joy": {"dy": 44.0, "rot": 8.0, "sx": 7.0, "sy": 9.0, "bounce": True},
        "love": {"sx": 12.0, "sy": 12.0, "rot": 6.0, "heartbeat": True},
        "laugh": {"dy": 16.0, "rot": 7.0, "tremble": True},
        "nod": {"dy": 26.0, "sy": 6.0},
        "shake_no": {"dx": 28.0, "rot": 6.0},
        "anger": {"dx": 14.0, "sx": 8.0, "sy": 8.0, "tremble": True},
        "sad": {"dy": 18.0, "rot": 5.0, "sy": 6.0},
        "shock": {"sx": 14.0, "sy": 14.0, "dy": 16.0, "tremble": True},
        "shy": {"rot": 10.0, "dx": 12.0, "sx": 4.0},
        "cool": {"rot": 12.0, "dy": 14.0, "sx": 5.0},
        "cry_sob": {"dy": 20.0, "sx": 5.0, "sy": 8.0, "tremble": True},
        "wink": {"rot": 9.0, "sx": 8.0, "sy": 4.0},
        "yawn": {"sy": 14.0, "sx": 6.0, "dy": 12.0},
        "dizzy": {"dx": 22.0, "dy": 14.0, "rot": 16.0, "phase_shift": True},
        "party": {"dy": 38.0, "rot": 14.0, "sx": 8.0, "sy": 8.0, "bounce": True},
        "evil": {"sx": 9.0, "sy": 9.0, "rot": 7.0},
        "freeze": {"dx": 12.0, "tremble": True},
        "hot": {"dy": 14.0, "sx": 9.0, "sy": 7.0, "mode": "jelly"},
        "think": {"rot": 11.0, "dy": 10.0},
        "plead": {"sx": 10.0, "sy": 10.0, "rot": 5.0},
        "levitate": {"dy": 26.0, "rot": 4.0},
        "pulse": {"sx": 11.0, "sy": 11.0},
        "pendulum": {"rot": 16.0},
        "bounce": {"dy": 46.0, "sx": 8.0, "sy": 10.0, "bounce": True},
        "jelly": {"sx": 14.0, "sy": 14.0, "rot": 5.0, "mode": "jelly"},
        "spin": {"spin": True},
        "bell": {"rot": 18.0, "tremble": True},
        "sway_x": {"dx": 32.0},
        "sway_y": {"dy": 32.0},
        "tilt_pop": {"rot": 12.0, "sx": 10.0, "sy": 10.0},
        "breathe": {"sx": 7.0, "sy": 7.0, "dy": 8.0},
        "wobble": {"rot": 12.0, "dx": 14.0},
        "float_diag": {"dx": 24.0, "dy": 24.0},
        "rock_boat": {"rot": 15.0, "dx": 16.0, "dy": 8.0, "phase_shift": True},
        "tick_tock": {"rot": 14.0, "freq": max(2, speed_mult)},
        "zoom_in_out": {"sx": 16.0, "sy": 16.0},
        "stretch_h": {"sx": 16.0, "sy": 4.0, "mode": "jelly"},
        "stretch_v": {"sx": 4.0, "sy": 16.0, "mode": "jelly"},
        "orbit_small": {"dx": 22.0, "dy": 22.0, "phase_shift": True},
        "gentle_wave": {"dx": 18.0, "dy": 14.0, "rot": 7.0, "phase_shift": True},
        "spring_up": {"dy": 48.0, "sy": 12.0, "sx": 8.0, "bounce": True},
        "spring_side": {"dx": 36.0, "sx": 10.0, "mode": "jelly"},
        "recoil": {"dx": 28.0, "rot": 12.0, "sx": 8.0},
        "vibrate_fast": {"dx": 10.0, "dy": 6.0, "tremble": True, "freq": max(2, speed_mult)},
        "quiver": {"dx": 7.0, "rot": 4.0, "tremble": True},
        "squash_drop": {"dy": 36.0, "sx": 12.0, "sy": 14.0, "bounce": True, "mode": "jelly"},
        "rubber_band": {"sx": 16.0, "sy": 14.0, "mode": "jelly", "freq": max(2, speed_mult)},
        "flip_swing": {"rot": 24.0, "dy": 16.0},
        "earthquake": {"dx": 18.0, "dy": 14.0, "rot": 8.0, "tremble": True},
        "piston": {"dy": 38.0, "freq": max(2, speed_mult)},
        "trampoline": {"dy": 50.0, "sx": 10.0, "sy": 12.0, "bounce": True},
        "gyro": {"spin": True, "sx": 6.0, "sy": 6.0},
        "slingshot": {"dx": 34.0, "sx": 12.0, "rot": 9.0},
        "hammer": {"dy": 40.0, "rot": 15.0, "bounce": True},
        "kick_right": {"dx": 34.0, "rot": 16.0, "dy": 12.0},
        "applause": {"dy": 20.0, "sx": 9.0, "sy": 9.0, "freq": max(2, speed_mult)},
        "alert": {"rot": 16.0, "sx": 12.0, "sy": 12.0, "tremble": True},
        "cheer": {"dy": 42.0, "rot": 10.0, "bounce": True},
        "panic": {"dx": 22.0, "rot": 14.0, "tremble": True, "freq": max(2, speed_mult)},
        "hypno": {"spin": True, "sx": 10.0, "sy": 10.0},
        "sneak": {"dx": 26.0, "rot": 8.0, "dy": 10.0},
        "bow": {"rot": 18.0, "dy": 22.0},
        "salute": {"dy": 24.0, "rot": 6.0, "sx": 6.0},
        "dance_groove": {"dx": 22.0, "dy": 16.0, "rot": 12.0, "sx": 7.0, "sy": 7.0},
        "dance_hop": {"dy": 36.0, "rot": 14.0, "bounce": True},
        "drunk_sway": {"dx": 26.0, "rot": 18.0, "dy": 12.0, "phase_shift": True},
        "hiccup": {"dy": 28.0, "sy": 11.0, "sx": 7.0, "bounce": True},
        "sneeze": {"dy": 32.0, "rot": 15.0, "sx": 12.0, "sy": 12.0, "tremble": True},
        "heartbeat_fast": {"sx": 14.0, "sy": 14.0, "heartbeat": True, "freq": max(2, speed_mult)},
        "celebrate_pop": {"sx": 15.0, "sy": 15.0, "rot": 12.0, "dy": 20.0},
    }

    cfg = mapping.get(p, {"dy": 26.0, "rot": 6.0})
    for k, v in cfg.items():
        if k in ("dx", "dy", "rot", "sx", "sy"):
            params[k] = float(v) * amp_mult
        else:
            params[k] = v

    return params


def compute_safe_target_box(aspect_ratio: float, params: dict) -> Tuple[float, float]:
    margin = 10.0
    avail_w = CANVAS_SIZE - 2 * margin - 2 * abs(params["dx"])
    avail_h = CANVAS_SIZE - 2 * margin - 2 * abs(params["dy"])
    avail_w = max(140.0, avail_w)
    avail_h = max(140.0, avail_h)

    max_scale_x = 1.0 + abs(params["sx"]) / 100.0
    max_scale_y = 1.0 + abs(params["sy"]) / 100.0

    if params["spin"]:
        max_diag = min(avail_w, avail_h) / max(max_scale_x, max_scale_y)
        base_h = max_diag / math.sqrt(1.0 + aspect_ratio ** 2)
        base_w = base_h * aspect_ratio
        return base_w, base_h

    theta = math.radians(abs(params["rot"]))
    cos_t = abs(math.cos(theta))
    sin_t = abs(math.sin(theta))

    denom_w = aspect_ratio * max_scale_x * cos_t + max_scale_y * sin_t
    denom_h = aspect_ratio * max_scale_x * sin_t + max_scale_y * cos_t

    h_by_w = avail_w / max(denom_w, 1e-5)
    h_by_h = avail_h / max(denom_h, 1e-5)
    base_h = min(h_by_w, h_by_h)
    base_w = base_h * aspect_ratio
    return base_w, base_h


def fit_catmull_rom_bezier(pts: np.ndarray, closed: bool = True, tension: float = 0.28) -> Tuple[list, list, list]:
    n = len(pts)
    v_list = []
    i_list = []
    o_list = []

    for idx in range(n):
        p_curr = pts[idx]
        p_prev = pts[(idx - 1) % n] if closed or idx > 0 else pts[idx]
        p_next = pts[(idx + 1) % n] if closed or idx < n - 1 else pts[idx]

        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        sharp = False
        if l1 > 1e-4 and l2 > 1e-4:
            cos_ang = np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0)
            if cos_ang < 0.62:
                sharp = True

        v_list.append([round(float(p_curr[0]), 2), round(float(p_curr[1]), 2)])
        if sharp:
            i_list.append([0.0, 0.0])
            o_list.append([0.0, 0.0])
        else:
            tangent = (p_next - p_prev) * (tension * 0.5)
            i_list.append([round(float(-tangent[0]), 2), round(float(-tangent[1]), 2)])
            o_list.append([round(float(tangent[0]), 2), round(float(tangent[1]), 2)])

    return v_list, i_list, o_list


def build_vector_shapes(
    img: Image.Image,
    target_w: float,
    target_h: float,
    num_colors: int = 26,
    eps_factor: float = 0.0011,
    max_dim: int = 512,
) -> List[dict]:
    w, h = img.size
    scale = min(1.0, max_dim / max(w, h))
    if scale < 1.0:
        work = img.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.LANCZOS)
    else:
        work = img.copy()

    arr = np.array(work.convert("RGBA"), dtype=np.uint8)
    alpha = arr[:, :, 3]
    fg_mask = alpha >= 120
    if not np.any(fg_mask):
        return []

    fg_pixels = arr[:, :, :3][fg_mask].astype(np.float32)
    unique_cols = np.unique(fg_pixels.reshape(-1, 3), axis=0)
    k = min(num_colors, max(2, len(unique_cols)))

    fg_bgr = arr[:, :, :3][:, :, ::-1]
    fg_lab = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_samples = fg_lab[fg_mask]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, _ = cv2.kmeans(
        lab_samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    label_map = np.full(alpha.shape, -1, dtype=np.int32)
    label_map[fg_mask] = labels.flatten()

    cluster_rgb = {}
    counts = []
    for idx in range(k):
        cmask = (label_map == idx)
        cnt = int(np.sum(cmask))
        if cnt > 0:
            med = np.median(arr[:, :, :3][cmask], axis=0)
            cluster_rgb[idx] = [int(round(c)) for c in med]
            counts.append((idx, cnt))

    counts.sort(key=lambda x: x[1], reverse=True)

    sx = target_w / work.width
    sy = target_h / work.height

    groups: List[dict] = []

    for cluster_idx, pix_count in counts:
        if pix_count < 3:
            continue

        mask = np.where(label_map == cluster_idx, 255, 0).astype(np.uint8)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours or hierarchy is None:
            continue

        hier = hierarchy[0]
        r, g, b = cluster_rgb[cluster_idx]

        depths = [0] * len(contours)
        for i in range(len(contours)):
            d = 0
            parent = hier[i][3]
            while parent != -1:
                d += 1
                parent = hier[parent][3]
            depths[i] = d

        shape_items = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            min_area = 1.5 if depths[i] > 0 else 2.5
            if area < min_area:
                continue

            peri = cv2.arcLength(cnt, True)
            epsilon = max(0.35, eps_factor * peri)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            if len(approx) < 3:
                continue

            pts = approx.reshape(-1, 2).astype(np.float32)
            pts[:, 0] *= sx
            pts[:, 1] *= sy

            v_list, i_list, o_list = fit_catmull_rom_bezier(pts, closed=True, tension=0.28)
            shape_items.append({
                "ty": "sh",
                "ks": {
                    "a": 0,
                    "k": {
                        "c": True,
                        "v": v_list,
                        "i": i_list,
                        "o": o_list,
                    },
                },
            })

        if not shape_items:
            continue

        shape_items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1]},
            "o": {"a": 0, "k": 100},
            "r": 2,
        })
        shape_items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        })
        groups.insert(0, {"ty": "gr", "it": shape_items})

    return groups


def build_pixel_shapes(img: Image.Image, target_w: float, target_h: float, max_grid: int = 36) -> List[dict]:
    w, h = img.size
    scale = min(1.0, max_grid / max(w, h))
    gw = max(1, int(round(w * scale)))
    gh = max(1, int(round(h * scale)))

    small = img.resize((gw, gh), Image.Resampling.NEAREST).convert("RGBA")
    arr = np.array(small)

    rgb = (arr[:, :, :3] // 8) * 8
    alpha = arr[:, :, 3]

    cell_w = target_w / gw
    cell_h = target_h / gh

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
    """
    Генерирует ключевые кадры в формате Lottie с 2D-векторами [x, y]
    и обязательными касательными i/o для полного соответствия спецификации Telegram TGS.
    """
    pos_kf = []
    scale_kf = []
    rot_kf = []

    step = 3
    frames = list(range(0, TOTAL_FRAMES, step)) + [TOTAL_FRAMES]
    freq = params["freq"]

    for i, f in enumerate(frames):
        t = (f / TOTAL_FRAMES) * freq
        phase = 2.0 * math.pi * (t % 1.0)
        s1 = math.sin(phase)
        c1 = math.cos(phase)

        dx = params["dx"] * s1
        dy = params["dy"] * (c1 if params["phase_shift"] else s1)
        rot = params["rot"] * s1
        sx = 100.0 + params["sx"] * s1
        sy = 100.0 - params["sy"] * s1 if params["mode"] == "jelly" else 100.0 + params["sy"] * s1

        if params["bounce"]:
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
        rsx = round(sx, 2)
        rsy = round(sy, 2)
        rrot = round(rot, 2)

        if i < len(frames) - 1:
            pos_kf.append({
                "t": f,
                "s": [px, py],
                "i": {"x": 0.667, "y": 1},
                "o": {"x": 0.333, "y": 0},
            })
            scale_kf.append({
                "t": f,
                "s": [rsx, rsy],
                "i": {"x": [0.667, 0.667], "y": [1, 1]},
                "o": {"x": [0.333, 0.333], "y": [0, 0]},
            })
            rot_kf.append({
                "t": f,
                "s": [rrot],
                "i": {"x": [0.667], "y": [1]},
                "o": {"x": [0.333], "y": [0]},
            })
        else:
            pos_kf.append({"t": f, "s": list(pos_kf[0]["s"])})
            scale_kf.append({"t": f, "s": list(scale_kf[0]["s"])})
            rot_kf.append({"t": f, "s": [rrot] if params["spin"] else list(rot_kf[0]["s"])})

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
        shapes = build_vector_shapes(
            cropped, target_w, target_h, num_colors=26, eps_factor=0.0011, max_dim=512
        )

    pos_kf, scale_kf, rot_kf = generate_keyframes(params)

    return {
        "tgs": 1,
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
                    "a": {"a": 0, "k": [round(target_w / 2.0, 2), round(target_h / 2.0, 2)]},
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


def pack_tgs_under_limit(img: Image.Image, settings: UserSettings) -> bytes:
    lottie = create_lottie_dict(img, settings)
    raw = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    tgs = gzip.compress(raw, compresslevel=9)

    if len(tgs) <= MAX_TGS_BYTES:
        return tgs

    clean_img = crop_to_content(remove_solid_background_if_needed(img))
    aspect = clean_img.width / max(1, clean_img.height)
    params = parse_motion_params(settings)
    target_w, target_h = compute_safe_target_box(aspect, params)
    pos_kf, scale_kf, rot_kf = generate_keyframes(params)

    fallback_levels = [
        (20, 0.0018, 420),
        (16, 0.0028, 360),
        (12, 0.0042, 320),
        (8, 0.0065, 280),
    ]

    for attempt, (colors, eps, mdim) in enumerate(fallback_levels):
        if settings.style == "pixel":
            grid = [30, 24, 18, 14][attempt]
            shapes = build_pixel_shapes(clean_img, target_w, target_h, max_grid=grid)
        else:
            shapes = build_vector_shapes(
                clean_img, target_w, target_h, num_colors=colors, eps_factor=eps, max_dim=mdim
            )

        lottie["layers"][0]["shapes"] = shapes
        lottie["layers"][0]["ks"]["p"]["k"] = pos_kf
        lottie["layers"][0]["ks"]["s"]["k"] = scale_kf
        lottie["layers"][0]["ks"]["r"]["k"] = rot_kf

        raw = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        tgs = gzip.compress(raw, compresslevel=9)
        if len(tgs) <= MAX_TGS_BYTES:
            return tgs

    return tgs


async def send_tgs_as_sticker(bot: Bot, chat_id: int, tgs_bytes: bytes):
    """
    Отправляет .tgs строго как анимированный стикер через прямой вызов Bot API sendSticker.
    """
    form = aiohttp.FormData()
    form.add_field("chat_id", str(chat_id))
    form.add_field(
        "sticker",
        tgs_bytes,
        filename="sticker.tgs",
        content_type="application/x-tgsticker",
    )
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendSticker"
    async with aiohttp.ClientSession() as session:
        async with session.post(url, data=form, timeout=30) as resp:
            res = await resp.json()
            if not res.get("ok"):
                raise RuntimeError(f"Telegram sendSticker error: {res}")


router = Router()


@router.message(CommandStart())
@router.message(Command("menu"))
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


@router.callback_query(F.data.startswith("cat:"))
async def cb_category(callback: CallbackQuery):
    settings = get_settings(callback.from_user.id)
    settings.category = callback.data.split(":", 1)[1]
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
    wait_msg = await message.answer("⏳ Генерирую HD стикер...")
    try:
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        buf = io.BytesIO()
        await bot.download_file(file.file_path, buf)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")

        tgs_bytes = await asyncio.to_thread(pack_tgs_under_limit, img, settings)
        await send_tgs_as_sticker(bot, message.chat.id, tgs_bytes)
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
        await send_tgs_as_sticker(bot, message.chat.id, tgs_bytes)
    except Exception as exc:
        logger.exception("Error processing sticker")
        await message.answer(f"❌ Ошибка при обработке стикера: {exc}")
    finally:
        await wait_msg.delete()


@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    doc = message.document
    fname = (doc.file_name or "").lower()
    mime = (doc.mime_type or "").lower()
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
                    + "\nАрхив содержит чистые Lottie <code>.json</code> файлы для загрузки в @Stickers."
                ),
                parse_mode="HTML",
            )
        except Exception as exc:
            logger.exception("Error processing ZIP")
            await message.answer(f"❌ Ошибка при обработке ZIP: {exc}")
        finally:
            await wait_msg.delete()
        return

    if any(fname.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp")) or mime.startswith("image/"):
        wait_msg = await message.answer("⏳ Генерирую HD стикер...")
        try:
            file = await bot.get_file(doc.file_id)
            buf = io.BytesIO()
            await bot.download_file(file.file_path, buf)
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")

            tgs_bytes = await asyncio.to_thread(pack_tgs_under_limit, img, settings)
            await send_tgs_as_sticker(bot, message.chat.id, tgs_bytes)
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
            await asyncio.sleep(600)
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
