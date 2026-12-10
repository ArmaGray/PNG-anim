import os
import re
import io
import math
import gzip
import json
import time
import asyncio
import logging
import zipfile
import threading
import xml.etree.ElementTree as ET
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import List, Tuple, Optional, Dict

import numpy as np
import cv2
import cairosvg
from PIL import Image, ImageSequence

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import CommandStart
from aiogram.types import (
    Message,
    CallbackQuery,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
    BufferedInputFile,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tgs_bot")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
ALLOWED_USERS_RAW = os.getenv("ALLOWED_USERS", "").strip()
ALLOWED_USERS = set()
if ALLOWED_USERS_RAW:
    for item in ALLOWED_USERS_RAW.split(","):
        item = item.strip()
        if item.isdigit():
            ALLOWED_USERS.add(int(item))

MAX_TGS_BYTES = 63 * 1024  # Telegram strict 64 KB limit (65536 bytes)

USER_SETTINGS: Dict[int, dict] = {}


def get_settings(user_id: int) -> dict:
    if user_id not in USER_SETTINGS:
        USER_SETTINGS[user_id] = {
            "mode": "sticker",      # "sticker" (512x512) | "emoji" (100x100)
            "detail": "high",       # "medium" | "high" | "ultra"
            "smooth": True,         # Catmull-Rom Bezier curve smoothing
            "outline": False,       # Stroke outline disabled by default
            "anim": "none",         # "none" | "pulse" | "bounce" | "spin" | "wiggle"
        }
    return USER_SETTINGS[user_id]


def is_allowed(user_id: int) -> bool:
    if not ALLOWED_USERS:
        return True
    return user_id in ALLOWED_USERS


# ---------------- Healthcheck Server for Docker/Render ----------------
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.getenv("PORT", "8080"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    logger.info(f"Healthcheck server running on port {port}")
    server.serve_forever()


# ---------------- SVG & Image Rendering via CairoSVG ----------------
def render_svg_to_pil(svg_bytes: bytes, target_size: int = 512) -> Image.Image:
    png_data = cairosvg.svg2png(
        bytestring=svg_bytes,
        output_width=target_size,
        output_height=target_size,
    )
    img = Image.open(io.BytesIO(png_data)).convert("RGBA")
    return img


def load_frames_from_bytes(
    data: bytes,
    filename: str,
    target_size: int = 512,
    max_frames: int = 45,
) -> Tuple[List[Image.Image], float]:
    ext = os.path.splitext(filename.lower())[1]

    if ext == ".svg" or data.lstrip().startswith((b"<svg", b"<?xml")):
        img = render_svg_to_pil(data, target_size=target_size)
        return [img], 30.0

    im = Image.open(io.BytesIO(data))
    frames: List[Image.Image] = []
    durations: List[int] = []

    is_animated = getattr(im, "is_animated", False) and getattr(im, "n_frames", 1) > 1
    if is_animated:
        total = im.n_frames
        step = max(1, math.ceil(total / max_frames))
        idx = 0
        for frame in ImageSequence.Iterator(im):
            if idx % step == 0:
                rgba = frame.convert("RGBA")
                rgba = fit_to_square(rgba, target_size)
                frames.append(rgba)
                dur = frame.info.get("duration", im.info.get("duration", 40))
                durations.append(max(16, int(dur)) * step)
            idx += 1
        avg_dur_ms = sum(durations) / max(1, len(durations))
        fps = min(60.0, max(5.0, round(1000.0 / avg_dur_ms, 2)))
        return frames, fps
    else:
        rgba = fit_to_square(im.convert("RGBA"), target_size)
        return [rgba], 30.0


def fit_to_square(img: Image.Image, target_size: int) -> Image.Image:
    w, h = img.size
    if w == target_size and h == target_size:
        return img
    scale = min(target_size / max(1, w), target_size / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    # Use LANCZOS for smooth anti-aliased high-res scaling
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


# ---------------- High-Precision Vector Contour Engine ----------------
def quantize_rgba(
    rgba: np.ndarray,
    n_colors: int = 24,
    alpha_threshold: int = 32,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Quantize RGB on non-transparent pixels while keeping crisp alpha mask,
    eliminating chromatic aberration / halo artifacts along anti-aliased edges.
    """
    h, w, _ = rgba.shape
    alpha = rgba[:, :, 3]
    opaque_mask = alpha >= alpha_threshold

    if not np.any(opaque_mask):
        return np.full((h, w), -1, dtype=np.int32), []

    rgb = rgba[:, :, :3].copy()
    # Un-premultiply or clean edge colors by snapping semi-transparent pixels
    # to nearest fully opaque pixel color to prevent dark/colored fringe artifacts
    strong_mask = alpha >= 180
    if np.any(strong_mask) and np.any(opaque_mask & ~strong_mask):
        _, nearest_idx = cv2.distanceTransformWithLabels(
            (~strong_mask).astype(np.uint8),
            cv2.DIST_L2,
            5,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        ys, xs = np.where(strong_mask)
        # nearest_idx is 1-based index into foreground (strong_mask) pixels
        edge_y, edge_x = np.where(opaque_mask & ~strong_mask)
        lbl = nearest_idx[edge_y, edge_x] - 1
        lbl = np.clip(lbl, 0, len(ys) - 1)
        rgb[edge_y, edge_x] = rgb[ys[lbl], xs[lbl]]

    valid_pixels = rgb[opaque_mask].reshape(-1, 3)
    unique_colors, counts = np.unique(valid_pixels, axis=0, return_counts=True)

    if len(unique_colors) <= n_colors:
        palette_rgb = unique_colors.astype(np.uint8)
    else:
        # K-means clustering in LAB space for perceptually accurate colors
        lab_pixels = cv2.cvtColor(
            valid_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB
        ).reshape(-1, 3).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
        _, labels_k, centers_lab = cv2.kmeans(
            lab_pixels,
            n_colors,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )
        centers_lab_u8 = np.clip(centers_lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
        palette_rgb = cv2.cvtColor(centers_lab_u8, cv2.COLOR_LAB2RGB).reshape(-1, 3)

        # Snap palette colors to closest actual dominant colors from the image
        # to keep exact brand/SVG hex colors without muddy averaging
        for i in range(len(palette_rgb)):
            dists = np.sum((unique_colors.astype(np.int32) - palette_rgb[i].astype(np.int32)) ** 2, axis=1)
            # Consider colors within small radius and pick most frequent
            close = np.where(dists <= 450)[0]
            if len(close) > 0:
                best = close[np.argmax(counts[close])]
                palette_rgb[i] = unique_colors[best]

    # Map every opaque pixel to nearest palette color
    label_map = np.full((h, w), -1, dtype=np.int32)
    opaque_rgb = rgb[opaque_mask].astype(np.int32)
    # Chunked distance calculation to save RAM
    assigned = np.zeros(len(opaque_rgb), dtype=np.int32)
    chunk_size = 50000
    pal_i32 = palette_rgb.astype(np.int32)
    for start in range(0, len(opaque_rgb), chunk_size):
        chunk = opaque_rgb[start : start + chunk_size]
        diff = chunk[:, None, :] - pal_i32[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assigned[start : start + chunk_size] = np.argmin(dist2, axis=1)

    label_map[opaque_mask] = assigned

    # Compute representative alpha per palette color
    palette_rgba: List[Tuple[int, int, int, int]] = []
    for idx in range(len(palette_rgb)):
        mask_i = label_map == idx
        if np.any(mask_i):
            med_a = int(np.median(alpha[mask_i]))
        else:
            med_a = 255
        r, g, b = int(palette_rgb[idx][0]), int(palette_rgb[idx][1]), int(palette_rgb[idx][2])
        palette_rgba.append((r, g, b, med_a))

    return label_map, palette_rgba


def chaikin_smooth(pts: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Subdivide polygon corners for smooth organic curves without pixel staircasing."""
    res = pts.astype(np.float32)
    for _ in range(iterations):
        if len(res) < 3:
            break
        p0 = res
        p1 = np.roll(res, -1, axis=0)
        q = 0.75 * p0 + 0.25 * p1
        r = 0.25 * p0 + 0.75 * p1
        res = np.empty((len(res) * 2, 2), dtype=np.float32)
        res[0::2] = q
        res[1::2] = r
    return res


def points_to_lottie_bezier(pts: np.ndarray, smooth: bool = True) -> dict:
    """Convert 2D contour points into a closed Lottie shape path ('sh')."""
    n = len(pts)
    vertices = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
    if not smooth or n < 3:
        zeros = [[0, 0] for _ in range(n)]
        return {"c": True, "v": vertices, "i": zeros, "o": zeros}

    # Catmull-Rom style tangent handles for smooth Bezier splines
    in_tangents = []
    out_tangents = []
    tension = 0.22
    for idx in range(n):
        p_prev = pts[(idx - 1) % n]
        p_curr = pts[idx]
        p_next = pts[(idx + 1) % n]

        # Keep sharp corners if angle is acute (< 75 deg)
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        len1 = np.linalg.norm(v1)
        len2 = np.linalg.norm(v2)
        is_sharp = False
        if len1 > 1e-3 and len2 > 1e-3:
            cos_a = np.clip(np.dot(v1, v2) / (len1 * len2), -1.0, 1.0)
            angle_deg = math.degrees(math.acos(cos_a))
            if angle_deg < 80.0:
                is_sharp = True

        if is_sharp:
            in_tangents.append([0, 0])
            out_tangents.append([0, 0])
        else:
            tangent = (p_next - p_prev) * tension
            in_tangents.append([round(float(-tangent[0]), 2), round(float(-tangent[1]), 2)])
            out_tangents.append([round(float(tangent[0]), 2), round(float(tangent[1]), 2)])

    return {
        "c": True,
        "v": vertices,
        "i": in_tangents,
        "o": out_tangents,
    }


def vectorize_frame_contours(
    img: Image.Image,
    target_size: int = 512,
    n_colors: int = 24,
    epsilon_ratio: float = 0.0025,
    smooth: bool = True,
    outline: bool = False,
    min_area: float = 4.0,
) -> List[dict]:
    """
    Convert an RGBA frame into clean, layered Lottie vector groups
    using OpenCV contour extraction with hierarchy (proper holes via Even-Odd fill rule).
    """
    rgba = np.array(img, dtype=np.uint8)
    label_map, palette = quantize_rgba(rgba, n_colors=n_colors)
    if not palette:
        return []

    # Sort colors from largest area (background/base shapes) to smallest (foreground details)
    # Slightly dilate larger background layers by 1px so adjacent vector shapes overlap seamlessly
    # without thin subpixel anti-aliasing gaps between colors!
    color_areas = []
    for idx in range(len(palette)):
        area = int(np.sum(label_map == idx))
        if area >= min_area:
            color_areas.append((area, idx))
    color_areas.sort(reverse=True)

    shapes_items: List[dict] = []
    kernel_overlap = np.ones((2, 2), np.uint8)

    for rank, (area, idx) in enumerate(color_areas):
        r, g, b, a = palette[idx]
        mask = (label_map == idx).astype(np.uint8) * 255

        # Overlap base layers slightly under upper layers to prevent hairline gaps
        if rank < len(color_areas) - 1:
            mask = cv2.dilate(mask, kernel_overlap, iterations=1)

        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS
        )
        if not contours or hierarchy is None:
            continue

        group_shapes = []
        for c_idx, cnt in enumerate(contours):
            c_area = cv2.contourArea(cnt)
            if c_area < min_area:
                continue

            peri = cv2.arcLength(cnt, True)
            eps = max(0.45, epsilon_ratio * peri)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            if len(approx) < 3:
                continue

            if smooth and len(approx) >= 4:
                approx = chaikin_smooth(approx, iterations=1)
                # Simplify tiny redundant points after subdivision
                approx = cv2.approxPolyDP(
                    approx.reshape(-1, 1, 2).astype(np.float32), 0.35, True
                ).reshape(-1, 2)

            if len(approx) < 3:
                continue

            bezier_sh = points_to_lottie_bezier(approx, smooth=smooth)
            group_shapes.append(
                {
                    "ty": "sh",
                    "d": 1,
                    "ks": {"a": 0, "k": bezier_sh},
                }
            )

        if not group_shapes:
            continue

        # Merge paths into single group with Even-Odd fill rule (r: 2) so holes render natively
        group_shapes.append(
            {
                "ty": "fl",
                "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1]},
                "o": {"a": 0, "k": round((a / 255.0) * 100.0, 1)},
                "r": 2,
            }
        )

        if outline:
            group_shapes.append(
                {
                    "ty": "st",
                    "c": {"a": 0, "k": [0.08, 0.08, 0.1, 1]},
                    "o": {"a": 0, "k": 85},
                    "w": {"a": 0, "k": max(1.0, round(target_size / 256.0, 2))},
                    "lc": 2,
                    "lj": 2,
                }
            )

        group_shapes.append(
            {
                "ty": "tr",
                "p": {"a": 0, "k": [0, 0]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [100, 100]},
                "r": {"a": 0, "k": 0},
                "o": {"a": 0, "k": 100},
            }
        )

        shapes_items.append(
            {
                "ty": "gr",
                "it": group_shapes,
                "nm": f"color_{idx}",
            }
        )

    return shapes_items


# ---------------- Animation & Lottie Builder ----------------
def build_transform_animation(
    anim_type: str,
    total_frames: int,
    size: int,
) -> dict:
    cx, cy = size / 2.0, size / 2.0
    base_ks = {
        "o": {"a": 0, "k": 100},
        "r": {"a": 0, "k": 0},
        "p": {"a": 0, "k": [cx, cy, 0]},
        "a": {"a": 0, "k": [cx, cy, 0]},
        "s": {"a": 0, "k": [100, 100, 100]},
    }

    if anim_type == "none" or total_frames <= 1:
        return base_ks

    mid = total_frames // 2
    end = total_frames

    if anim_type == "pulse":
        base_ks["s"] = {
            "a": 1,
            "k": [
                {"t": 0, "s": [94, 94, 100], "i": {"x": [0.4, 0.4, 0.4], "y": [1, 1, 1]}, "o": {"x": [0.6, 0.6, 0.6], "y": [0, 0, 0]}},
                {"t": mid, "s": [104, 104, 100], "i": {"x": [0.4, 0.4, 0.4], "y": [1, 1, 1]}, "o": {"x": [0.6, 0.6, 0.6], "y": [0, 0, 0]}},
                {"t": end, "s": [94, 94, 100]},
            ],
        }
    elif anim_type == "bounce":
        dy = round(size * 0.045, 1)
        base_ks["p"] = {
            "a": 1,
            "k": [
                {"t": 0, "s": [cx, cy + dy, 0], "i": {"x": [0.4], "y": [1]}, "o": {"x": [0.6], "y": [0]}},
                {"t": mid, "s": [cx, cy - dy, 0], "i": {"x": [0.4], "y": [1]}, "o": {"x": [0.6], "y": [0]}},
                {"t": end, "s": [cx, cy + dy, 0]},
            ],
        }
    elif anim_type == "spin":
        base_ks["r"] = {
            "a": 1,
            "k": [
                {"t": 0, "s": [0]},
                {"t": end, "s": [360]},
            ],
        }
    elif anim_type == "wiggle":
        q1 = max(1, total_frames // 4)
        q3 = max(2, (3 * total_frames) // 4)
        base_ks["r"] = {
            "a": 1,
            "k": [
                {"t": 0, "s": [0]},
                {"t": q1, "s": [-7]},
                {"t": q3, "s": [7]},
                {"t": end, "s": [0]},
            ],
        }

    return base_ks


def create_tgs_bytes(
    frames: List[Image.Image],
    fps: float,
    settings: dict,
) -> bytes:
    target_size = 100 if settings["mode"] == "emoji" else 512
    detail = settings["detail"]
    smooth = settings["smooth"]
    outline = settings["outline"]
    anim_type = settings["anim"]

    if detail == "ultra":
        n_colors = 36
        eps_ratio = 0.0016
        min_area = 3.0
    elif detail == "high":
        n_colors = 24
        eps_ratio = 0.0024
        min_area = 5.0
    else:  # medium
        n_colors = 14
        eps_ratio = 0.0038
        min_area = 9.0

    # Adaptive quality reduction loop to guarantee < 64 KB Telegram TGS limit
    for attempt in range(5):
        layers = []
        is_multi_frame = len(frames) > 1

        if is_multi_frame:
            total_frames = len(frames)
            anim_fps = fps
            for idx, frame in enumerate(frames):
                shapes = vectorize_frame_contours(
                    frame,
                    target_size=target_size,
                    n_colors=n_colors,
                    epsilon_ratio=eps_ratio,
                    smooth=smooth,
                    outline=outline,
                    min_area=min_area,
                )
                layers.append(
                    {
                        "ddd": 0,
                        "ind": idx + 1,
                        "ty": 4,
                        "nm": f"frame_{idx}",
                        "sr": 1,
                        "ks": build_transform_animation("none", total_frames, target_size),
                        "ao": 0,
                        "shapes": shapes,
                        "ip": idx,
                        "op": idx + 1,
                        "st": 0,
                        "bm": 0,
                    }
                )
        else:
            anim_fps = 30.0
            total_frames = 60 if anim_type != "none" else 1
            shapes = vectorize_frame_contours(
                frames[0],
                target_size=target_size,
                n_colors=n_colors,
                epsilon_ratio=eps_ratio,
                smooth=smooth,
                outline=outline,
                min_area=min_area,
            )
            layers.append(
                {
                    "ddd": 0,
                    "ind": 1,
                    "ty": 4,
                    "nm": "vector_layer",
                    "sr": 1,
                    "ks": build_transform_animation(anim_type, total_frames, target_size),
                    "ao": 0,
                    "shapes": shapes,
                    "ip": 0,
                    "op": total_frames,
                    "st": 0,
                    "bm": 0,
                }
            )

        lottie_dict = {
            "v": "5.7.4",
            "fr": anim_fps,
            "ip": 0,
            "op": total_frames,
            "w": target_size,
            "h": target_size,
            "nm": "Sticker",
            "ddd": 0,
            "assets": [],
            "layers": layers,
        }

        raw_json = json.dumps(lottie_dict, separators=(",", ":")).encode("utf-8")
        tgs_bytes = gzip.compress(raw_json, compresslevel=9)

        if len(tgs_bytes) <= MAX_TGS_BYTES:
            return tgs_bytes

        # Compress parameters if over 64 KB
        n_colors = max(6, int(n_colors * 0.72))
        eps_ratio *= 1.35
        min_area *= 1.4
        if is_multi_frame and len(frames) > 12:
            frames = frames[::2]
            fps = max(5.0, round(fps / 2.0, 2))

    return tgs_bytes


# ---------------- Telegram UI & Handlers ----------------
def build_keyboard(user_id: int) -> InlineKeyboardMarkup:
    s = get_settings(user_id)
    mode_txt = "Стикер 512×512" if s["mode"] == "sticker" else "Эмодзи 100×100"
    detail_map = {"medium": "Средняя", "high": "Высокая", "ultra": "Макс"}
    smooth_txt = "Сглаживание: ВКЛ" if s["smooth"] else "Сглаживание: ВЫКЛ"
    outline_txt = "Обводка: ВКЛ" if s["outline"] else "Обводка: ВЫКЛ"
    anim_map = {
        "none": "Без анимации",
        "pulse": "Пульс",
        "bounce": "Прыжок",
        "spin": "Вращение",
        "wiggle": "Покачивание",
    }

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=f"Формат: {mode_txt}", callback_data="toggle_mode"),
                InlineKeyboardButton(text=f"Детали: {detail_map[s['detail']]}", callback_data="toggle_detail"),
            ],
            [
                InlineKeyboardButton(text=smooth_txt, callback_data="toggle_smooth"),
                InlineKeyboardButton(text=outline_txt, callback_data="toggle_outline"),
            ],
            [
                InlineKeyboardButton(text=f"Анимация: {anim_map[s['anim']]}", callback_data="toggle_anim"),
            ],
        ]
    )


def get_status_text(user_id: int) -> str:
    s = get_settings(user_id)
    mode_desc = "512×512 (Стикер)" if s["mode"] == "sticker" else "100×100 (Эмодзи)"
    return (
        "<b>Конвертер в Telegram .TGS (CairoSVG + Контурный вектор)</b>

"
        f"• Размер: <b>{mode_desc}</b>
"
        f"• Детализация: <b>{s['detail'].upper()}</b>
"
        f"• Сглаживание кривых: <b>{'ВКЛ' if s['smooth'] else 'ВЫКЛ'}</b>
"
        f"• Контурная обводка: <b>{'ВКЛ' if s['outline'] else 'ВЫКЛ'}</b>
"
        f"• Эффект для статики: <b>{s['anim']}</b>

"
        "Отправьте <b>SVG, PNG, WEBP, GIF</b> или <b>ZIP-архив</b> с файлами (как документ или фото)."
    )


router = Router()


@router.message(CommandStart())
async def cmd_start(message: Message):
    if not is_allowed(message.from_user.id):
        return
    await message.answer(
        get_status_text(message.from_user.id),
        parse_mode="HTML",
        reply_markup=build_keyboard(message.from_user.id),
    )


@router.callback_query(F.data.startswith("toggle_"))
async def handle_toggle(callback: CallbackQuery):
    uid = callback.from_user.id
    if not is_allowed(uid):
        await callback.answer("Нет доступа", show_alert=True)
        return

    s = get_settings(uid)
    action = callback.data

    if action == "toggle_mode":
        s["mode"] = "emoji" if s["mode"] == "sticker" else "sticker"
    elif action == "toggle_detail":
        order = ["medium", "high", "ultra"]
        s["detail"] = order[(order.index(s["detail"]) + 1) % len(order)]
    elif action == "toggle_smooth":
        s["smooth"] = not s["smooth"]
    elif action == "toggle_outline":
        s["outline"] = not s["outline"]
    elif action == "toggle_anim":
        order = ["none", "pulse", "bounce", "spin", "wiggle"]
        s["anim"] = order[(order.index(s["anim"]) + 1) % len(order)]

    await callback.message.edit_text(
        get_status_text(uid),
        parse_mode="HTML",
        reply_markup=build_keyboard(uid),
    )
    await callback.answer("Настройки обновлены")


async def process_single_file(
    data: bytes,
    filename: str,
    settings: dict,
) -> Tuple[str, bytes]:
    target_size = 100 if settings["mode"] == "emoji" else 512
    frames, fps = await asyncio.to_thread(
        load_frames_from_bytes, data, filename, target_size
    )
    tgs_bytes = await asyncio.to_thread(create_tgs_bytes, frames, fps, settings)
    base_name = os.path.splitext(os.path.basename(filename))[0] or "sticker"
    return f"{base_name}.tgs", tgs_bytes


@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    uid = message.from_user.id
    if not is_allowed(uid):
        return

    doc = message.document
    filename = doc.file_name or "file.png"
    ext = os.path.splitext(filename.lower())[1]
    settings = get_settings(uid).copy()

    status_msg = await message.answer("⏳ Векторизую контуры...")
    try:
        file_info = await bot.get_file(doc.file_id)
        buf = io.BytesIO()
        await bot.download_file(file_info.file_path, buf)
        raw_bytes = buf.getvalue()

        if ext == ".zip":
            out_zip_buf = io.BytesIO()
            converted_count = 0
            errors = []
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zin, zipfile.ZipFile(
                out_zip_buf, "w", zipfile.ZIP_DEFLATED
            ) as zout:
                for member in zin.namelist():
                    if member.endswith("/") or "__MACOSX" in member:
                        continue
                    m_ext = os.path.splitext(member.lower())[1]
                    if m_ext not in {".svg", ".png", ".webp", ".gif", ".jpg", ".jpeg"}:
                        continue
                    try:
                        m_data = zin.read(member)
                        out_name, tgs_data = await process_single_file(m_data, member, settings)
                        zout.writestr(out_name, tgs_data)
                        converted_count += 1
                    except Exception as ex:
                        errors.append(f"{os.path.basename(member)}: {ex}")

            if converted_count == 0:
                await status_msg.edit_text("❌ В архиве не найдено подходящих SVG/PNG/GIF файлов.")
                return

            zip_name = f"{os.path.splitext(filename)[0]}_tgs.zip"
            caption = f"✅ Готово: <b>{converted_count}</b> файлов в архиве."
            if errors:
                caption += f"
⚠️ Ошибок: {len(errors)}"

            await message.answer_document(
                BufferedInputFile(out_zip_buf.getvalue(), filename=zip_name),
                caption=caption,
                parse_mode="HTML",
            )
            await status_msg.delete()
        else:
            out_name, tgs_data = await process_single_file(raw_bytes, filename, settings)
            size_kb = len(tgs_data) / 1024.0
            await message.answer_document(
                BufferedInputFile(tgs_data, filename=out_name),
                caption=f"✅ <b>{out_name}</b> ({size_kb:.1f} КБ)",
                parse_mode="HTML",
            )
            await status_msg.delete()

    except Exception as e:
        logger.exception("Error processing document")
        await status_msg.edit_text(f"❌ Ошибка обработки: <code>{e}</code>", parse_mode="HTML")


@router.message(F.photo)
async def handle_photo(message: Message, bot: Bot):
    uid = message.from_user.id
    if not is_allowed(uid):
        return

    settings = get_settings(uid).copy()
    status_msg = await message.answer("⏳ Векторизую фото...")
    try:
        photo = message.photo[-1]
        file_info = await bot.get_file(photo.file_id)
        buf = io.BytesIO()
        await bot.download_file(file_info.file_path, buf)

        out_name, tgs_data = await process_single_file(buf.getvalue(), "photo.png", settings)
        size_kb = len(tgs_data) / 1024.0
        await message.answer_document(
            BufferedInputFile(tgs_data, filename=out_name),
            caption=f"✅ <b>{out_name}</b> ({size_kb:.1f} КБ)",
            parse_mode="HTML",
        )
        await status_msg.delete()
    except Exception as e:
        logger.exception("Error processing photo")
        await status_msg.edit_text(f"❌ Ошибка обработки: <code>{e}</code>", parse_mode="HTML")


async def main():
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN environment variable is not set!")

    threading.Thread(target=start_health_server, daemon=True).start()

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)

    logger.info("Starting TGS converter bot...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
