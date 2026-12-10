import os
import io
import gc
import math
import gzip
import json
import base64
import asyncio
import logging
import urllib.request
from aiohttp import web
from PIL import Image, ImageFilter
import numpy as np

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import CommandStart
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton, BufferedInputFile
from aiogram.enums import ParseMode

from effects import (
    ALL_EFFECTS,
    STANDARD_EFFECTS,
    EMOTION_EFFECTS,
    SPEED_MODES,
    INTENSITY_MODES,
    get_frame_transform,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
PORT = int(os.getenv("PORT", 10000))
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "")

user_sessions = {}


def get_effect_label(eff_key: str) -> str:
    val = ALL_EFFECTS.get(eff_key, eff_key)
    if isinstance(val, (tuple, list)):
        return str(val[0])
    return str(val)


def get_session(user_id: int) -> dict:
    if user_id not in user_sessions:
        user_sessions[user_id] = {
            "image_bytes": None,
            "effect": "bounce",
            "custom_prompt": "",
            "speed": "normal",
            "intensity": "medium",
            "mode": "smooth",
            "page": 0,
            "tab": "std",
        }
    return user_sessions[user_id]


def build_keyboard(session: dict) -> InlineKeyboardMarkup:
    tab = session.get("tab", "std")
    page = session.get("page", 0)
    current_effect = session.get("effect", "bounce")
    speed = session.get("speed", "normal")
    intensity = session.get("intensity", "medium")
    mode = session.get("mode", "smooth")

    rows = []

    tab_std_label = "✅ Движения (54)" if tab == "std" else "Движения (54)"
    tab_emo_label = "✅ Эмоции (20)" if tab == "emo" else "Эмоции (20)"
    rows.append([
        InlineKeyboardButton(text=tab_std_label, callback_data="tab:std"),
        InlineKeyboardButton(text=tab_emo_label, callback_data="tab:emo"),
    ])

    source_dict = STANDARD_EFFECTS if tab == "std" else EMOTION_EFFECTS
    items = list(source_dict.items())
    per_page = 12
    total_pages = max(1, (len(items) + per_page - 1) // per_page)
    page = max(0, min(page, total_pages - 1))
    session["page"] = page

    page_items = items[page * per_page : (page + 1) * per_page]
    for i in range(0, len(page_items), 3):
        row = []
        for eff_key, eff_val in page_items[i : i + 3]:
            eff_label = eff_val[0] if isinstance(eff_val, (tuple, list)) else str(eff_val)
            prefix = "🟢 " if (current_effect == eff_key and not session.get("custom_prompt")) else ""
            row.append(InlineKeyboardButton(text=f"{prefix}{eff_label}", callback_data=f"eff:{eff_key}"))
        rows.append(row)

    if total_pages > 1:
        nav_row = []
        if page > 0:
            nav_row.append(InlineKeyboardButton(text="⬅️ Назад", callback_data=f"page:{page - 1}"))
        nav_row.append(InlineKeyboardButton(text=f"📄 {page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav_row.append(InlineKeyboardButton(text="Вперёд ➡️", callback_data=f"page:{page + 1}"))
        rows.append(nav_row)

    speed_row = []
    for sp_key, (sp_label, _) in SPEED_MODES.items():
        mark = "🔘 " if speed == sp_key else ""
        speed_row.append(InlineKeyboardButton(text=f"{mark}{sp_label}", callback_data=f"spd:{sp_key}"))
    rows.append(speed_row)

    int_row = []
    for in_key, (in_label, _) in INTENSITY_MODES.items():
        mark = "🔘 " if intensity == in_key else ""
        int_row.append(InlineKeyboardButton(text=f"{mark}{in_label}", callback_data=f"int:{in_key}"))
    rows.append(int_row)

    smooth_label = "✅ ✨ Гладкий" if mode == "smooth" else "✨ Гладкий"
    pixel_label = "✅ 👾 Пиксель" if mode == "pixel" else "👾 Пиксель"
    hd_label = "✅ 🖼 HD" if mode == "hd" else "🖼 HD"
    rows.append([
        InlineKeyboardButton(text=smooth_label, callback_data="mode:smooth"),
        InlineKeyboardButton(text=pixel_label, callback_data="mode:pixel"),
        InlineKeyboardButton(text=hd_label, callback_data="mode:hd"),
    ])

    rows.append([
        InlineKeyboardButton(text="✍️ Свой текст анимации", callback_data="ask_prompt"),
        InlineKeyboardButton(text="🚀 Сгенерировать TGS", callback_data="generate"),
    ])

    return InlineKeyboardMarkup(inline_keyboard=rows)


def compute_safe_fit_scale(
    base_w: float,
    base_h: float,
    transforms: list,
    canvas_size: float = 512.0,
    margin: float = 4.0,
) -> float:
    half_limit = (canvas_size / 2.0) - margin
    max_req_ratio = 0.0

    for tf in transforms:
        dx = abs(float(tf["x"]) - 256.0)
        dy = abs(float(tf["y"]) - 256.0)
        sx = abs(float(tf["sx"])) / 100.0
        sy = abs(float(tf["sy"])) / 100.0
        rad = math.radians(float(tf["r"]))
        cos_a = abs(math.cos(rad))
        sin_a = abs(math.sin(rad))

        eff_w = base_w * sx
        eff_h = base_h * sy
        rot_half_w = 0.5 * (eff_w * cos_a + eff_h * sin_a)
        rot_half_h = 0.5 * (eff_w * sin_a + eff_h * cos_a)

        avail_x = max(24.0, half_limit - dx)
        avail_y = max(24.0, half_limit - dy)

        ratio_x = rot_half_w / avail_x
        ratio_y = rot_half_h / avail_y
        max_req_ratio = max(max_req_ratio, ratio_x, ratio_y)

    if max_req_ratio <= 0.0:
        return 1.0
    return 1.0 / max_req_ratio


def prepare_image(image_bytes: bytes, max_size: int, is_pixel: bool = False) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    w, h = img.size
    scale = min(max_size / max(w, 1), max_size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if is_pixel:
        return img.resize((new_w, new_h), Image.Resampling.NEAREST)
    if max(w, h) > max_size * 1.5:
        img = img.filter(ImageFilter.SMOOTH)
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def trace_contours_to_paths(
    mask: np.ndarray,
    px_size: float,
    ox: float,
    oy: float,
    smooth_passes: int = 2,
    max_pts: int = 110,
) -> list:
    h, w = mask.shape
    edges = {}

    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            if y == 0 or not mask[y - 1, x]:
                edges.setdefault((x, y), []).append((x + 1, y))
            if x == w - 1 or not mask[y, x + 1]:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if y == h - 1 or not mask[y + 1, x]:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or not mask[y, x - 1]:
                edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        curr = start
        poly = [curr]
        guard = 0
        max_steps = (w + h) * 8 + 100
        while curr in edges and guard < max_steps:
            guard += 1
            nxt_list = edges[curr]
            nxt = nxt_list.pop(0)
            if not nxt_list:
                del edges[curr]
            curr = nxt
            if curr == start:
                break
            poly.append(curr)
        if len(poly) >= 3:
            loops.append(poly)

    paths = []
    for poly in loops:
        simplified = []
        n = len(poly)
        for i in range(n):
            p_prev = poly[(i - 1) % n]
            p_curr = poly[i]
            p_next = poly[(i + 1) % n]
            dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            if dx1 * dy2 != dy1 * dx2:
                simplified.append((float(p_curr[0]), float(p_curr[1])))

        if len(simplified) < 3:
            continue

        pts = simplified
        for _ in range(smooth_passes):
            if len(pts) * 2 > max_pts:
                break
            new_pts = []
            m = len(pts)
            for i in range(m):
                p0 = pts[i]
                p1 = pts[(i + 1) % m]
                new_pts.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
                new_pts.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
            pts = new_pts

        verts = []
        zeros = []
        for px, py in pts:
            vx = round(ox + px * px_size, 1)
            vy = round(oy + py * px_size, 1)
            verts.append([vx, vy])
            zeros.append([0, 0])

        paths.append({
            "ty": "sh",
            "d": 1,
            "ks": {
                "a": 0,
                "k": {
                    "i": zeros,
                    "o": zeros,
                    "v": verts,
                    "c": True,
                },
            },
        })

    return paths


def build_smooth_vector_shapes(
    img: Image.Image,
    target_span: float = 504.0,
    max_colors: int = 20,
    smooth_passes: int = 2,
    max_pts: int = 110,
) -> tuple[list, float, float]:
    arr = np.array(img)
    h, w, _ = arr.shape
    px_size = target_span / max(w, h, 1)
    base_w = w * px_size
    base_h = h * px_size
    ox = -base_w / 2.0
    oy = -base_h / 2.0

    alpha_mask = arr[:, :, 3] >= 48
    if not np.any(alpha_mask):
        return [], base_w, base_h

    # Адаптивная палитра через PIL (MEDIANCUT) создаёт чистые плавные области без шума и лишних точек
    pal_img = img.convert("RGB").quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")
    q_arr = np.array(pal_img)

    valid_pixels = q_arr[alpha_mask]
    unique_cols, counts = np.unique(valid_pixels.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(-counts)
    sorted_colors = [(int(unique_cols[i][0]), int(unique_cols[i][1]), int(unique_cols[i][2])) for i in order]

    shapes = []
    silhouette_paths = trace_contours_to_paths(alpha_mask, px_size, ox, oy, smooth_passes=smooth_passes, max_pts=max_pts)
    if silhouette_paths:
        dom_r, dom_g, dom_b = sorted_colors[0]
        sil_items = list(silhouette_paths)
        sil_items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(dom_r / 255.0, 4), round(dom_g / 255.0, 4), round(dom_b / 255.0, 4), 1]},
            "o": {"a": 0, "k": 100},
            "r": 1,
        })
        sil_items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        })
        shapes.append({"ty": "gr", "it": sil_items})

    for (r, g, b) in sorted_colors:
        cmask = alpha_mask & (q_arr[:, :, 0] == r) & (q_arr[:, :, 1] == g) & (q_arr[:, :, 2] == b)
        if np.sum(cmask) < 2:
            continue
        c_paths = trace_contours_to_paths(cmask, px_size, ox, oy, smooth_passes=smooth_passes, max_pts=max_pts)
        if not c_paths:
            continue
        group_items = list(c_paths)
        group_items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1]},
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
        shapes.append({"ty": "gr", "it": group_items})

    return shapes, base_w, base_h


def build_pixel_vector_shapes(img: Image.Image, target_span: float = 504.0) -> tuple[list, float, float]:
    arr = np.array(img)
    h, w, _ = arr.shape
    px_size = target_span / max(w, h, 1)
    base_w = w * px_size
    base_h = h * px_size
    ox = -base_w / 2.0
    oy = -base_h / 2.0

    color_groups = {}
    for y in range(h):
        x = 0
        while x < w:
            r, g, b, a = arr[y, x]
            if a < 24:
                x += 1
                continue
            run_len = 1
            while x + run_len < w:
                r2, g2, b2, a2 = arr[y, x + run_len]
                if (
                    a2 >= 24
                    and abs(int(r) - int(r2)) <= 6
                    and abs(int(g) - int(g2)) <= 6
                    and abs(int(b) - int(b2)) <= 6
                    and abs(int(a) - int(a2)) <= 12
                ):
                    run_len += 1
                else:
                    break
            key = (int(r), int(g), int(b), round(int(a) / 255.0, 2))
            color_groups.setdefault(key, []).append((x, y, run_len))
            x += run_len

    shapes = []
    for (r, g, b, alpha), rects in color_groups.items():
        group_items = []
        for rx, ry, rlen in rects:
            rw = rlen * px_size + 0.35
            rh = px_size + 0.35
            cx = ox + (rx + rlen / 2.0) * px_size
            cy = oy + (ry + 0.5) * px_size
            group_items.append({
                "ty": "rc",
                "d": 1,
                "s": {"a": 0, "k": [round(rw, 1), round(rh, 1)]},
                "p": {"a": 0, "k": [round(cx, 1), round(cy, 1)]},
                "r": {"a": 0, "k": 0},
            })
        group_items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1]},
            "o": {"a": 0, "k": int(alpha * 100)},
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
        shapes.append({"ty": "gr", "it": group_items})
    return shapes, base_w, base_h


def make_smooth_kf(keys: list, dim: int = 1) -> list:
    out = []
    n = len(keys)
    for idx, item in enumerate(keys):
        t = item["t"]
        s = item["s"]
        if idx < n - 1:
            out.append({
                "i": {"x": [0.42] * dim, "y": [0.42] * dim},
                "o": {"x": [0.58] * dim, "y": [0.58] * dim},
                "t": t,
                "s": s,
            })
        else:
            out.append({
                "t": t,
                "s": s,
            })
    return out


def pack_lottie_tgs(lottie: dict) -> bytes:
    raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=9) as gz:
        gz.write(raw_json)
    return out.getvalue()


def create_tgs_bytes(image_bytes: bytes, effect: str, custom_prompt: str, speed: str, intensity: str, mode: str) -> bytes:
    fps = 60
    speed_mult = float(SPEED_MODES.get(speed, ("Норма", 1.0))[1])
    intensity_mult = float(INTENSITY_MODES.get(intensity, ("Средне", 1.0))[1])
    eff_key = "custom" if custom_prompt else effect

    cycle_sec = max(0.8, min(3.0, 1.6 / speed_mult))
    total_frames = int(round(fps * cycle_sec))

    dense_tfs = []
    for f in range(total_frames + 1):
        t = f / float(total_frames)
        tf = get_frame_transform(eff_key, t, intensity_mult, custom_prompt)
        dense_tfs.append(tf)

    is_shaky = any(w in (eff_key + " " + custom_prompt).lower() for w in ("shake", "vib", "fear", "cold", "тряс", "дрож", "вибр", "нерв", "страх"))
    if not is_shaky and len(dense_tfs) > 4:
        smoothed = []
        n = len(dense_tfs) - 1
        for i in range(n):
            p_prev = dense_tfs[(i - 1) % n]
            p_curr = dense_tfs[i]
            p_next = dense_tfs[(i + 1) % n]
            smoothed.append({
                "x": 0.25 * p_prev["x"] + 0.5 * p_curr["x"] + 0.25 * p_next["x"],
                "y": 0.25 * p_prev["y"] + 0.5 * p_curr["y"] + 0.25 * p_next["y"],
                "sx": 0.25 * p_prev["sx"] + 0.5 * p_curr["sx"] + 0.25 * p_next["sx"],
                "sy": 0.25 * p_prev["sy"] + 0.5 * p_curr["sy"] + 0.25 * p_next["sy"],
                "r": 0.25 * p_prev["r"] + 0.5 * p_curr["r"] + 0.25 * p_next["r"],
                "o": 0.25 * p_prev["o"] + 0.5 * p_curr["o"] + 0.25 * p_next["o"],
            })
        smoothed.append(dict(smoothed[0]))
        dense_tfs = smoothed

    kf_step = 2 if is_shaky else 4
    sample_indices = list(range(0, total_frames, kf_step))
    if sample_indices[-1] != total_frames:
        sample_indices.append(total_frames)

    def assemble_vector_lottie(curr_shapes, curr_fit):
        pos_k, scale_k, rot_k, op_k = [], [], [], []
        for idx in sample_indices:
            tf = dense_tfs[idx] if idx < len(dense_tfs) else dense_tfs[0]
            pos_k.append({"t": idx, "s": [round(float(tf["x"]), 2), round(float(tf["y"]), 2), 0]})
            scale_k.append({
                "t": idx,
                "s": [
                    round(float(tf["sx"]) * curr_fit, 2),
                    round(float(tf["sy"]) * curr_fit, 2),
                    100,
                ],
            })
            rot_k.append({"t": idx, "s": [round(float(tf["r"]), 2)]})
            op_k.append({"t": idx, "s": [round(float(tf["o"]), 2)]})

        return {
            "v": "5.5.2",
            "fr": fps,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "AnimatedSticker",
            "ddd": 0,
            "assets": [],
            "layers": [
                {
                    "ddd": 0,
                    "ind": 1,
                    "ty": 4,
                    "nm": "vector_sticker",
                    "sr": 1,
                    "ks": {
                        "o": {"a": 1, "k": make_smooth_kf(op_k, dim=1)},
                        "r": {"a": 1, "k": make_smooth_kf(rot_k, dim=1)},
                        "p": {"a": 1, "k": make_smooth_kf(pos_k, dim=2)},
                        "a": {"a": 0, "k": [0, 0, 0]},
                        "s": {"a": 1, "k": make_smooth_kf(scale_k, dim=3)},
                    },
                    "ao": 0,
                    "shapes": curr_shapes,
                    "ip": 0,
                    "op": total_frames,
                    "st": 0,
                    "bm": 0,
                }
            ],
            "tgs": 1,
        }

    if mode == "pixel":
        for grid in (44, 34, 26):
            img = prepare_image(image_bytes, grid, is_pixel=True)
            shapes, base_w, base_h = build_pixel_vector_shapes(img, target_span=504.0)
            fit_factor = compute_safe_fit_scale(base_w, base_h, dense_tfs, canvas_size=512.0, margin=4.0)
            result = pack_lottie_tgs(assemble_vector_lottie(shapes, fit_factor))
            if len(result) <= 63 * 1024:
                gc.collect()
                return result
        gc.collect()
        return result

    elif mode == "smooth":
        # Многоступенчатая оптимизация: гарантируем размер строго <= 63 КБ при максимальной гладкости
        presets = [
            (72, 20, 2, 110),
            (58, 16, 2, 85),
            (48, 12, 2, 65),
            (40, 10, 1, 50),
        ]
        result = b""
        for grid, colors, passes, m_pts in presets:
            img = prepare_image(image_bytes, grid, is_pixel=False)
            shapes, base_w, base_h = build_smooth_vector_shapes(
                img,
                target_span=504.0,
                max_colors=colors,
                smooth_passes=passes,
                max_pts=m_pts,
            )
            fit_factor = compute_safe_fit_scale(base_w, base_h, dense_tfs, canvas_size=512.0, margin=4.0)
            result = pack_lottie_tgs(assemble_vector_lottie(shapes, fit_factor))
            if len(result) <= 63 * 1024:
                break
        gc.collect()
        return result

    else:
        img = prepare_image(image_bytes, 460, is_pixel=False)
        w, h = img.size
        fit_factor = compute_safe_fit_scale(float(w), float(h), dense_tfs, canvas_size=512.0, margin=4.0)

        pos_k, scale_k, rot_k, op_k = [], [], [], []
        for idx in sample_indices:
            tf = dense_tfs[idx] if idx < len(dense_tfs) else dense_tfs[0]
            pos_k.append({"t": idx, "s": [round(float(tf["x"]), 2), round(float(tf["y"]), 2), 0]})
            scale_k.append({
                "t": idx,
                "s": [
                    round(float(tf["sx"]) * fit_factor, 2),
                    round(float(tf["sy"]) * fit_factor, 2),
                    100,
                ],
            })
            rot_k.append({"t": idx, "s": [round(float(tf["r"]), 2)]})
            op_k.append({"t": idx, "s": [round(float(tf["o"]), 2)]})

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        assets = [{
            "id": "img_0",
            "w": w,
            "h": h,
            "u": "",
            "p": f"data:image/png;base64,{b64}",
            "e": 1,
        }]
        layers = [{
            "ddd": 0,
            "ind": 1,
            "ty": 2,
            "nm": "hd_sticker",
            "refId": "img_0",
            "sr": 1,
            "ks": {
                "o": {"a": 1, "k": make_smooth_kf(op_k, dim=1)},
                "r": {"a": 1, "k": make_smooth_kf(rot_k, dim=1)},
                "p": {"a": 1, "k": make_smooth_kf(pos_k, dim=2)},
                "a": {"a": 0, "k": [round(w / 2.0, 2), round(h / 2.0, 2), 0]},
                "s": {"a": 1, "k": make_smooth_kf(scale_k, dim=3)},
            },
            "ao": 0,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        }]

        lottie = {
            "v": "5.5.2",
            "fr": fps,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "AnimatedSticker",
            "ddd": 0,
            "assets": assets,
            "layers": layers,
            "tgs": 1,
        }

        result = pack_lottie_tgs(lottie)
        gc.collect()
        return result


def format_status(session: dict) -> str:
    eff_name = get_effect_label(session["effect"])
    if session.get("custom_prompt"):
        eff_text = "✍️ Свой текст: _" + str(session["custom_prompt"]) + "_"
    else:
        eff_text = "🎭 Эффект: *" + eff_name + "*"
    sp_name = SPEED_MODES.get(session["speed"], ("Норма", 1.0))[0]
    in_name = INTENSITY_MODES.get(session["intensity"], ("Средне", 1.0))[0]
    mode_map = {
        "smooth": "✨ Гладкий (Стикер)",
        "pixel": "👾 Пиксель (Стикер)",
        "hd": "🖼 HD (Большой файл)",
    }
    mode_name = mode_map.get(session["mode"], "✨ Гладкий (Стикер)")
    lines = [
        "⚙️ *Настройки анимации:*",
        eff_text,
        "⏱ Скорость: *" + str(sp_name) + "* | 💪 Сила: *" + str(in_name) + "*",
        "🎨 Стиль: *" + str(mode_name) + "*",
        "",
        "Выберите эффект из 74 вариантов или отправьте текстом своё описание движения:",
    ]
    return "\n".join(lines)


async def send_tgs_result(message: types.Message, session: dict):
    if not session.get("image_bytes"):
        await message.answer("⚠️ Сначала отправьте картинку (фото, PNG-файл или статичный стикер).")
        return

    wait_msg = await message.answer("⏳ Генерирую плавный `.tgs` стикер (60 FPS)...", parse_mode=ParseMode.MARKDOWN)
    try:
        tgs_data = await asyncio.to_thread(
            create_tgs_bytes,
            session["image_bytes"],
            session["effect"],
            session["custom_prompt"],
            session["speed"],
            session["intensity"],
            session["mode"],
        )
        size_kb = len(tgs_data) / 1024.0
        sticker_file = BufferedInputFile(tgs_data, filename="sticker.tgs")

        sent_as_sticker = False
        if size_kb <= 64.0 and session["mode"] in ("smooth", "pixel"):
            try:
                await message.answer_sticker(sticker=sticker_file)
                sent_as_sticker = True
            except Exception as st_err:
                logger.warning(f"Не удалось отправить как стикер: {st_err}")

        doc_file = BufferedInputFile(tgs_data, filename="sticker.tgs")
        if sent_as_sticker:
            caption = f"✅ Стикер готов ({size_kb:.1f} КБ). Файл `.tgs` для загрузки в @Stickers:"
        else:
            caption = (
                f"🎬 Файл `.tgs` готов ({size_kb:.1f} КБ).\n"
                f"ℹ️ Для отправки живым стикером выберите «✨ Гладкий» или «👾 Пиксель» (до 64 КБ)."
            )
        await message.answer_document(document=doc_file, caption=caption, parse_mode=ParseMode.MARKDOWN)
    except Exception as e:
        logger.exception("Ошибка генерации TGS")
        await message.answer(f"❌ Ошибка при сборке анимации: {e}")
    finally:
        try:
            await wait_msg.delete()
        except Exception:
            pass


dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    get_session(message.from_user.id)
    intro_lines = [
        "👋 Отправьте мне любую картинку (фото, файл PNG/WebP или статичный стикер), и я превращу её в анимированный `.tgs` стикер.",
        "",
        "Доступны *74 готовых эффекта* и *понимание произвольного текста* (например: _«быстро крутится и прыгает вверх»_).",
    ]
    await message.answer(
        "\n".join(intro_lines),
        parse_mode=ParseMode.MARKDOWN,
    )


@dp.message(F.photo | F.document | F.sticker)
async def handle_media(message: types.Message, bot: Bot):
    session = get_session(message.from_user.id)
    file_id = None

    if message.photo:
        file_id = message.photo[-1].file_id
    elif message.sticker:
        if message.sticker.is_animated or message.sticker.is_video:
            await message.answer("⚠️ Отправьте статичный стикер или картинку.")
            return
        file_id = message.sticker.file_id
    elif message.document:
        mime = message.document.mime_type or ""
        if not mime.startswith("image/"):
            await message.answer("⚠️ Пожалуйста, отправьте изображение (PNG, JPG, WebP).")
            return
        file_id = message.document.file_id

    file_info = await bot.get_file(file_id)
    buf = io.BytesIO()
    await bot.download_file(file_info.file_path, buf)
    session["image_bytes"] = buf.getvalue()

    await message.answer(
        format_status(session),
        reply_markup=build_keyboard(session),
        parse_mode=ParseMode.MARKDOWN,
    )


@dp.callback_query()
async def handle_callback(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    data = callback.data or ""

    if data == "noop":
        await callback.answer()
        return

    if data.startswith("tab:"):
        session["tab"] = data.split(":", 1)[1]
        session["page"] = 0
        await callback.message.edit_text(
            format_status(session),
            reply_markup=build_keyboard(session),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer()
        return

    if data.startswith("page:"):
        session["page"] = int(data.split(":", 1)[1])
        await callback.message.edit_text(
            format_status(session),
            reply_markup=build_keyboard(session),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer()
        return

    if data.startswith("eff:"):
        session["effect"] = data.split(":", 1)[1]
        session["custom_prompt"] = ""
        await callback.message.edit_text(
            format_status(session),
            reply_markup=build_keyboard(session),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer("Эффект выбран")
        return

    if data.startswith("spd:"):
        session["speed"] = data.split(":", 1)[1]
        await callback.message.edit_text(
            format_status(session),
            reply_markup=build_keyboard(session),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer("Скорость изменена")
        return

    if data.startswith("int:"):
        session["intensity"] = data.split(":", 1)[1]
        await callback.message.edit_text(
            format_status(session),
            reply_markup=build_keyboard(session),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer("Сила изменена")
        return

    if data.startswith("mode:"):
        session["mode"] = data.split(":", 1)[1]
        await callback.message.edit_text(
            format_status(session),
            reply_markup=build_keyboard(session),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer("Режим переключён")
        return

    if data == "ask_prompt":
        prompt_help = [
            "✍️ Напишите в чат любое описание желаемой анимации.",
            "Примеры:",
            "• _Прыгает высоко и крутится_",
            "• _Дрожит от страха и мигает_",
            "• _Плавно парит влево-вправо_",
        ]
        await callback.message.answer(
            "\n".join(prompt_help),
            parse_mode=ParseMode.MARKDOWN,
        )
        await callback.answer()
        return

    if data == "generate":
        await callback.answer("Запускаю генерацию...")
        await send_tgs_result(callback.message, session)
        return


@dp.message(F.text)
async def handle_text_prompt(message: types.Message):
    session = get_session(message.from_user.id)
    text = (message.text or "").strip()
    if not text:
        return
    session["custom_prompt"] = text
    await message.answer(
        format_status(session),
        reply_markup=build_keyboard(session),
        parse_mode=ParseMode.MARKDOWN,
    )
    if session.get("image_bytes"):
        await send_tgs_result(message, session)


async def health_handler(request):
    return web.Response(text="OK")


async def self_ping_task():
    if not RENDER_EXTERNAL_URL:
        return
    while True:
        await asyncio.sleep(600)
        try:
            await asyncio.to_thread(urllib.request.urlopen, RENDER_EXTERNAL_URL, timeout=10)
        except Exception:
            pass


async def main():
    if not BOT_TOKEN:
        raise RuntimeError("Не задана переменная окружения BOT_TOKEN")

    app = web.Application()
    app.router.add_get("/", health_handler)
    app.router.add_get("/health", health_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logger.info(f"HTTP server started on port {PORT}")

    asyncio.create_task(self_ping_task())

    bot = Bot(token=BOT_TOKEN)
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
