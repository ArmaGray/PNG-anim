import asyncio
import gzip
import io
import json
import logging
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
ALLOWED_RAW = os.getenv("ALLOWED_USERS", "").strip()
ALLOWED_USERS = {int(x.strip()) for x in ALLOWED_RAW.split(",") if x.strip().isdigit()}

router = Router()

EFFECTS = [
    ("jump", "🦘 Прыжок"),
    ("shake", "🫨 Тряска"),
    ("spin_cw", "🔄 Вращение ↻"),
    ("spin_ccw", "🔃 Вращение ↺"),
    ("pendulum", "🔔 Маятник"),
    ("float", "☁️ Парение"),
    ("jelly", "🍮 Желе"),
    ("heartbeat", "💓 Сердце"),
    ("blink", "👁 Мигание"),
    ("fade", "👻 Исчезнов."),
    ("zoom", "🔍 Приближ."),
]

SPEEDS = [
    ("slow", "🐢 Медленно", 90),
    ("normal", "▶️ Норма", 60),
    ("fast", "⚡ Быстро", 36),
]

STRENGTHS = [
    ("weak", "🔹 Слабо", 0.55),
    ("medium", "🔸 Средне", 1.0),
    ("strong", "🔺 Сильно", 1.55),
]

MODES = [
    ("smooth", "✨ Гладкий"),
    ("pixel", "👾 Пиксель"),
    ("hd", "🖼 HD"),
]

USER_STATE: Dict[int, dict] = {}
USER_LOCKS: Dict[int, asyncio.Lock] = {}


def get_lock(user_id: int) -> asyncio.Lock:
    if user_id not in USER_LOCKS:
        USER_LOCKS[user_id] = asyncio.Lock()
    return USER_LOCKS[user_id]


def is_allowed(user_id: int) -> bool:
    if not ALLOWED_USERS:
        return True
    return user_id in ALLOWED_USERS


def get_state(user_id: int) -> dict:
    if user_id not in USER_STATE:
        USER_STATE[user_id] = {
            "effect": "jump",
            "speed": "normal",
            "strength": "medium",
            "mode": "smooth",
            "page": 0,
            "image_bytes": None,
            "waiting_text": False,
            "custom_text": "",
        }
    return USER_STATE[user_id]


def build_keyboard(state: dict) -> InlineKeyboardMarkup:
    rows: List[List[InlineKeyboardButton]] = []
    page = state["page"]
    per_page = 6
    start = page * per_page
    chunk = EFFECTS[start : start + per_page]
    for i in range(0, len(chunk), 2):
        row = []
        for code, title in chunk[i : i + 2]:
            mark = "✅ " if state["effect"] == code else ""
            row.append(InlineKeyboardButton(text=f"{mark}{title}", callback_data=f"eff:{code}"))
        rows.append(row)

    total_pages = math.ceil(len(EFFECTS) / per_page)
    nav_row = []
    if page > 0:
        nav_row.append(InlineKeyboardButton(text="⬅️ Назад", callback_data=f"page:{page - 1}"))
    nav_row.append(InlineKeyboardButton(text=f"📄 {page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav_row.append(InlineKeyboardButton(text="Вперёд ➡️", callback_data=f"page:{page + 1}"))
    rows.append(nav_row)

    speed_row = []
    for code, title, _ in SPEEDS:
        mark = "🔘 " if state["speed"] == code else ""
        speed_row.append(InlineKeyboardButton(text=f"{mark}{title}", callback_data=f"spd:{code}"))
    rows.append(speed_row)

    str_row = []
    for code, title, _ in STRENGTHS:
        mark = "🔘 " if state["strength"] == code else ""
        str_row.append(InlineKeyboardButton(text=f"{mark}{title}", callback_data=f"str:{code}"))
    rows.append(str_row)

    mode_row = []
    for code, title in MODES:
        mark = "✅ " if state["mode"] == code else ""
        mode_row.append(InlineKeyboardButton(text=f"{mark}{title}", callback_data=f"mod:{code}"))
    rows.append(mode_row)

    rows.append([
        InlineKeyboardButton(text="✍️ Свой текст", callback_data="ask_text"),
        InlineKeyboardButton(text="🚀 Сгенерировать TGS", callback_data="generate"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def bleed_alpha_rgb(img: Image.Image) -> Image.Image:
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    opaque = alpha >= 128
    if not np.any(opaque):
        return Image.fromarray(rgba, "RGBA")
    for _ in range(4):
        padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        pad_op = np.pad(opaque, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        acc = np.zeros_like(rgb, dtype=np.int32)
        cnt = np.zeros_like(opaque, dtype=np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                m = pad_op[1 + dy : 1 + dy + rgb.shape[0], 1 + dx : 1 + dx + rgb.shape[1]]
                acc[m] += padded[1 + dy : 1 + dy + rgb.shape[0], 1 + dx : 1 + dx + rgb.shape[1]][m]
                cnt[m] += 1
        fill = (~opaque) & (cnt > 0)
        if not np.any(fill):
            break
        rgb[fill] = (acc[fill] // cnt[fill, None]).astype(np.uint8)
        opaque = opaque | fill
    out = np.dstack([rgb, alpha])
    return Image.fromarray(out, "RGBA")


def extract_distinct_palette(rgb_pixels: np.ndarray, max_colors: int = 18) -> np.ndarray:
    if len(rgb_pixels) == 0:
        return np.array([[255, 200, 0]], dtype=np.uint8)
    quant = (rgb_pixels // 16) * 16 + 8
    uniq, counts = np.unique(quant, axis=0, return_counts=True)
    order = np.argsort(-counts)
    uniq = uniq[order]
    counts = counts[order]

    chosen_bins = []
    chosen_colors = []

    # Сначала берём самые частые цвета
    for idx in range(len(uniq)):
        c = uniq[idx].astype(np.float32)
        if len(chosen_colors) == 0:
            chosen_bins.append(uniq[idx])
            chosen_colors.append(c)
            continue
        dists = np.linalg.norm(np.array(chosen_colors) - c, axis=1)
        if np.min(dists) >= 34.0:
            chosen_bins.append(uniq[idx])
            chosen_colors.append(c)
        if len(chosen_colors) >= max_colors - 4:
            break

    # Добираем контрастные редкие детали (глаза, блики, рот, контур)
    for idx in range(len(uniq)):
        if len(chosen_colors) >= max_colors:
            break
        if counts[idx] < 2:
            continue
        c = uniq[idx].astype(np.float32)
        dists = np.linalg.norm(np.array(chosen_colors) - c, axis=1)
        if np.min(dists) >= 42.0:
            chosen_bins.append(uniq[idx])
            chosen_colors.append(c)

    # Уточняем каждый выбранный кластер по реальным пикселям
    bins_arr = np.array(chosen_bins, dtype=np.float32)
    pix_f = rgb_pixels.astype(np.float32)
    diff = pix_f[:, None, :] - bins_arr[None, :, :]
    labels = np.argmin(np.sum(diff * diff, axis=2), axis=1)

    refined = []
    for k in range(len(bins_arr)):
        pts = rgb_pixels[labels == k]
        if len(pts) > 0:
            refined.append(np.median(pts, axis=0).astype(np.uint8))
        else:
            refined.append(bins_arr[k].astype(np.uint8))
    return np.array(refined, dtype=np.uint8)


def trace_mask_loops(mask: np.ndarray) -> List[List[Tuple[float, float]]]:
    h, w = mask.shape
    edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def add_edge(p1: Tuple[int, int], p2: Tuple[int, int]):
        edges.setdefault(p1, []).append(p2)

    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            if y == 0 or not mask[y - 1, x]:
                add_edge((x, y), (x + 1, y))
            if x == w - 1 or not mask[y, x + 1]:
                add_edge((x + 1, y), (x + 1, y + 1))
            if y == h - 1 or not mask[y + 1, x]:
                add_edge((x + 1, y + 1), (x, y + 1))
            if x == 0 or not mask[y, x - 1]:
                add_edge((x, y + 1), (x, y))

    loops: List[List[Tuple[float, float]]] = []
    while edges:
        start = next(iter(edges))
        curr = start
        poly: List[Tuple[float, float]] = []
        guard = 0
        while guard < 10000:
            guard += 1
            poly.append((float(curr[0]), float(curr[1])))
            nxt_list = edges.get(curr)
            if not nxt_list:
                break
            nxt = nxt_list.pop(0)
            if not nxt_list:
                del edges[curr]
            curr = nxt
            if curr == start:
                break
        if len(poly) >= 4:
            loops.append(poly)
    return loops


def chaikin_smooth(pts: List[Tuple[float, float]], iterations: int = 2) -> List[Tuple[float, float]]:
    res = pts
    for _ in range(iterations):
        n = len(res)
        if n > 140:
            break
        nxt = []
        for i in range(n):
            p0 = res[i]
            p1 = res[(i + 1) % n]
            nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        res = nxt
    return res


def simplify_rdp_closed(pts: List[Tuple[float, float]], eps: float) -> List[Tuple[float, float]]:
    if len(pts) <= 6:
        return pts

    def rdp(arr: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if len(arr) < 3:
            return arr
        x1, y1 = arr[0]
        x2, y2 = arr[-1]
        dx, dy = x2 - x1, y2 - y1
        norm = math.hypot(dx, dy)
        max_d = -1.0
        idx = 0
        for i in range(1, len(arr) - 1):
            px, py = arr[i]
            if norm < 1e-6:
                d = math.hypot(px - x1, py - y1)
            else:
                d = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / norm
            if d > max_d:
                max_d = d
                idx = i
        if max_d > eps:
            left = rdp(arr[: idx + 1])
            right = rdp(arr[idx:])
            return left[:-1] + right
        return [arr[0], arr[-1]]

    half = len(pts) // 2
    p1 = rdp(pts[: half + 1])
    p2 = rdp(pts[half:] + [pts[0]])
    out = p1[:-1] + p2[:-1]
    return out if len(out) >= 4 else pts


def loop_to_bezier_path(
    pts: List[Tuple[float, float]],
    scale: float,
    ox: float,
    oy: float,
    smooth: bool,
) -> dict:
    n = len(pts)
    v = []
    i_tan = []
    o_tan = []
    tension = 0.28 if smooth else 0.0
    for k in range(n):
        px, py = pts[k]
        vx = round(px * scale + ox, 2)
        vy = round(py * scale + oy, 2)
        v.append([vx, vy])
        if smooth:
            prev_x, prev_y = pts[(k - 1) % n]
            next_x, next_y = pts[(k + 1) % n]
            tx = (next_x - prev_x) * scale * tension
            ty = (next_y - prev_y) * scale * tension
            i_tan.append([round(-tx, 2), round(-ty, 2)])
            o_tan.append([round(tx, 2), round(ty, 2)])
        else:
            i_tan.append([0, 0])
            o_tan.append([0, 0])
    return {"c": True, "v": v, "i": i_tan, "o": o_tan}


def vectorize_image_to_shapes(image_bytes: bytes, mode: str) -> Tuple[List[dict], float]:
    im = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)

    grid_map = {"pixel": 36, "smooth": 64, "hd": 84}
    max_side = grid_map.get(mode, 64)

    w, h = im.size
    ratio = max_side / float(max(w, h))
    nw = max(8, int(round(w * ratio)))
    nh = max(8, int(round(h * ratio)))

    im_clean = bleed_alpha_rgb(im)
    resample = Image.Resampling.NEAREST if mode == "pixel" else Image.Resampling.LANCZOS
    im_small = im_clean.resize((nw, nh), resample=resample)

    arr = np.array(im_small, dtype=np.uint8)
    alpha = arr[:, :, 3]
    valid = alpha >= 110
    if not np.any(valid):
        valid = alpha > 10

    rgb = arr[:, :, :3]
    palette = extract_distinct_palette(rgb[valid], max_colors=20 if mode == "hd" else 16)

    pix_f = rgb.reshape(-1, 3).astype(np.float32)
    pal_f = palette.astype(np.float32)
    dists = np.sum((pix_f[:, None, :] - pal_f[None, :, :]) ** 2, axis=2)
    idx_map = np.argmin(dists, axis=1).reshape(nh, nw)

    canvas_target = 468.0
    scale = canvas_target / float(max(nw, nh))
    ox = -(nw * scale) / 2.0
    oy = -(nh * scale) / 2.0

    # Сортируем цвета от самого крупного (фон/основа) к мелким деталям (глаза, блики)
    color_areas = []
    for ci in range(len(palette)):
        m = valid & (idx_map == ci)
        area = int(np.sum(m))
        if area > 0:
            color_areas.append((area, ci, m))
    color_areas.sort(key=lambda x: -x[0])

    shapes_list: List[dict] = []
    is_smooth = mode != "pixel"

    # В Lottie элементы выше в массиве рисуются ПОВЕРХ элементов ниже
    for area, ci, mask in reversed(color_areas):
        loops = trace_mask_loops(mask)
        c = palette[ci]
        rgb_norm = [round(int(c[0]) / 255.0, 4), round(int(c[1]) / 255.0, 4), round(int(c[2]) / 255.0, 4), 1]

        group_items = []
        for loop in loops:
            if len(loop) < 4:
                continue
            pts = loop
            if is_smooth:
                pts = chaikin_smooth(pts, iterations=2)
                pts = simplify_rdp_closed(pts, eps=0.22 if mode == "hd" else 0.30)
            path_data = loop_to_bezier_path(pts, scale, ox, oy, smooth=is_smooth)
            group_items.append({
                "ty": "sh",
                "ks": {"a": 0, "k": path_data},
            })

        if not group_items:
            continue

        group_items.append({
            "ty": "fl",
            "c": {"a": 0, "k": rgb_norm},
            "o": {"a": 0, "k": 100},
            "r": 1,
        })
        group_items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        })
        shapes_list.append({
            "ty": "gr",
            "it": group_items,
            "nm": f"layer_{ci}",
        })

    return shapes_list, scale


def build_lottie_animation(shapes: List[dict], effect: str, frames: int, mult: float) -> dict:
    p_kf = []
    s_kf = []
    r_kf = []
    o_kf = []

    steps = 12
    for step in range(steps + 1):
        t = int(round((step / steps) * frames))
        phase = (step / steps) * 2.0 * math.pi
        px, py = 256.0, 256.0
        sx, sy = 100.0, 100.0
        rot = 0.0
        op = 100.0

        if effect == "jump":
            bounce = abs(math.sin(phase))
            py = 256.0 - 34.0 * mult * bounce
            squash = math.cos(phase * 2.0) * 8.0 * mult
            sx = 100.0 + squash
            sy = 100.0 - squash
        elif effect == "shake":
            px = 256.0 + math.sin(phase * 3.0) * 18.0 * mult
            rot = math.sin(phase * 3.0) * 5.0 * mult
        elif effect == "spin_cw":
            rot = (step / steps) * 360.0
        elif effect == "spin_ccw":
            rot = -(step / steps) * 360.0
        elif effect == "pendulum":
            rot = math.sin(phase) * 22.0 * mult
        elif effect == "float":
            py = 256.0 + math.sin(phase) * 20.0 * mult
            rot = math.cos(phase) * 4.0 * mult
        elif effect == "jelly":
            wobble = math.sin(phase * 2.0) * 14.0 * mult
            sx = 100.0 + wobble
            sy = 100.0 - wobble
        elif effect == "heartbeat":
            beat = max(0.0, math.sin(phase)) ** 3
            s_val = 100.0 + 18.0 * mult * beat
            sx, sy = s_val, s_val
        elif effect == "blink":
            blink = max(0.0, math.sin(phase)) ** 6
            sy = max(12.0, 100.0 - 85.0 * blink)
        elif effect == "fade":
            op = 100.0 - 55.0 * mult * (0.5 - 0.5 * math.cos(phase))
        elif effect == "zoom":
            z = 100.0 + 16.0 * mult * math.sin(phase)
            sx, sy = z, z

        p_kf.append({"t": t, "s": [round(px, 2), round(py, 2), 0], "i": {"x": 0.42, "y": 1}, "o": {"x": 0.58, "y": 0}})
        s_kf.append({"t": t, "s": [round(sx, 2), round(sy, 2), 100], "i": {"x": 0.42, "y": 1}, "o": {"x": 0.58, "y": 0}})
        r_kf.append({"t": t, "s": [round(rot, 2)], "i": {"x": [0.42], "y": [1]}, "o": {"x": [0.58], "y": [0]}})
        o_kf.append({"t": t, "s": [round(op, 2)], "i": {"x": [0.42], "y": [1]}, "o": {"x": [0.58], "y": [0]}})

    p_kf[-1] = {"t": frames, "s": p_kf[0]["s"]}
    s_kf[-1] = {"t": frames, "s": s_kf[0]["s"]}
    r_kf[-1] = {"t": frames, "s": r_kf[0]["s"]}
    o_kf[-1] = {"t": frames, "s": o_kf[0]["s"]}

    return {
        "v": "5.5.2",
        "fr": 60,
        "ip": 0,
        "op": frames,
        "w": 512,
        "h": 512,
        "nm": "tgs_sticker",
        "ddd": 0,
        "assets": [],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "main",
                "sr": 1,
                "ks": {
                    "o": {"a": 1, "k": o_kf},
                    "r": {"a": 1, "k": r_kf},
                    "p": {"a": 1, "k": p_kf},
                    "a": {"a": 0, "k": [0, 0, 0]},
                    "s": {"a": 1, "k": s_kf},
                },
                "ao": 0,
                "shapes": shapes,
                "ip": 0,
                "op": frames,
                "st": 0,
                "bm": 0,
            }
        ],
    }


def make_tgs_bytes(image_bytes: bytes, state: dict) -> bytes:
    mode = state["mode"]
    frames = next(f for c, _, f in SPEEDS if c == state["speed"])
    mult = next(m for c, _, m in STRENGTHS if c == state["strength"])

    for try_mode in ([mode, "smooth", "pixel"] if mode == "hd" else [mode, "pixel"]):
        shapes, _ = vectorize_image_to_shapes(image_bytes, try_mode)
        lottie_obj = build_lottie_animation(shapes, state["effect"], frames, mult)
        raw_json = json.dumps(lottie_obj, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(raw_json, compresslevel=9)
        if len(gz) <= 63500:
            return gz
    return gz


@router.message(CommandStart())
async def cmd_start(message: Message):
    if not is_allowed(message.from_user.id):
        return
    st = get_state(message.from_user.id)
    await message.answer(
        "Отправьте PNG или изображение (лучше файлом без сжатия), выберите эффект и нажмите «Сгенерировать TGS».",
        reply_markup=build_keyboard(st),
    )


@router.message(F.photo | F.document)
async def handle_image(message: Message, bot: Bot):
    if not is_allowed(message.from_user.id):
        return
    st = get_state(message.from_user.id)
    file_id = None
    if message.document:
        mime = message.document.mime_type or ""
        if not mime.startswith("image/"):
            await message.answer("Отправьте изображение в формате PNG/WebP.")
            return
        file_id = message.document.file_id
    elif message.photo:
        file_id = message.photo[-1].file_id

    if not file_id:
        return

    tg_file = await bot.get_file(file_id)
    buf = io.BytesIO()
    await bot.download_file(tg_file.file_path, buf)
    st["image_bytes"] = buf.getvalue()
    st["waiting_text"] = False
    await message.answer("✅ Картинка загружена! Выберите настройки и нажмите «Сгенерировать TGS».", reply_markup=build_keyboard(st))


@router.message(F.text)
async def handle_text(message: Message):
    if not is_allowed(message.from_user.id):
        return
    st = get_state(message.from_user.id)
    if st.get("waiting_text"):
        st["custom_text"] = message.text.strip()[:30]
        st["waiting_text"] = False
        await message.answer(f"Текст сохранён: {st['custom_text']}", reply_markup=build_keyboard(st))


@router.callback_query()
async def handle_callbacks(call: CallbackQuery):
    if not is_allowed(call.from_user.id):
        await call.answer("Нет доступа", show_alert=True)
        return

    data = call.data or ""
    st = get_state(call.from_user.id)

    if data == "noop":
        await call.answer()
        return

    if data.startswith("eff:"):
        st["effect"] = data.split(":", 1)[1]
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=build_keyboard(st))
        return

    if data.startswith("page:"):
        st["page"] = int(data.split(":", 1)[1])
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=build_keyboard(st))
        return

    if data.startswith("spd:"):
        st["speed"] = data.split(":", 1)[1]
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=build_keyboard(st))
        return

    if data.startswith("str:"):
        st["strength"] = data.split(":", 1)[1]
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=build_keyboard(st))
        return

    if data.startswith("mod:"):
        st["mode"] = data.split(":", 1)[1]
        await call.answer()
        await call.message.edit_reply_markup(reply_markup=build_keyboard(st))
        return

    if data == "ask_text":
        st["waiting_text"] = True
        await call.answer()
        await call.message.answer("Введите короткий текст для подписи:")
        return

    if data == "generate":
        if not st.get("image_bytes"):
            await call.answer("Сначала отправьте картинку!", show_alert=True)
            return

        lock = get_lock(call.from_user.id)
        if lock.locked():
            await call.answer("⏳ Стикер уже собирается, подождите...", show_alert=False)
            return

        await call.answer("⏳ Генерирую стикер...")
        async with lock:
            try:
                tgs_data = await asyncio.to_thread(make_tgs_bytes, st["image_bytes"], dict(st))
                sticker_file = BufferedInputFile(tgs_data, filename="sticker.tgs")
                await call.message.answer_sticker(sticker=sticker_file)
            except Exception as exc:
                logger.exception("Ошибка генерации TGS")
                await call.message.answer(f"Ошибка при сборке TGS: {exc}")


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.getenv("PORT", "8080"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()


async def main():
    if not BOT_TOKEN:
        raise RuntimeError("Не задан BOT_TOKEN")
    start_health_server()
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
