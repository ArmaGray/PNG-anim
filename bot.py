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
from PIL import Image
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
    margin: float = 6.0,
) -> float:
    """
    Вычисляет максимально возможный коэффициент масштаба, при котором объект
    занимает холст 512x512 почти до краёв, но ни в одном кадре (с учётом смещения,
    растяжения и поворота) не выходит за границы 512x512.
    """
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
    resample = Image.Resampling.NEAREST if is_pixel else Image.Resampling.LANCZOS
    return img.resize((new_w, new_h), resample)


def build_vector_shapes(img: Image.Image, target_span: float = 500.0, is_pixel: bool = False) -> tuple[list, float, float]:
    """
    Строит векторные фигуры Lottie.
    В режиме 'smooth' (Гладкий) используется высокая сетка с перекрытием и сглаживанием углов,
    в режиме 'pixel' (Пиксель) — чёткие квадратные пиксели.
    Возвращает (shapes, base_w, base_h).
    """
    arr = np.array(img)
    h, w, _ = arr.shape
    px_size = target_span / max(w, h, 1)
    base_w = w * px_size
    base_h = h * px_size
    ox = -base_w / 2.0
    oy = -base_h / 2.0

    tol_rgb = 14 if not is_pixel else 6
    tol_a = 24 if not is_pixel else 12
    overlap = px_size * (0.42 if not is_pixel else 0.04)
    corner_r = round(px_size * 0.45, 2) if not is_pixel else 0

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
                    and abs(int(r) - int(r2)) <= tol_rgb
                    and abs(int(g) - int(g2)) <= tol_rgb
                    and abs(int(b) - int(b2)) <= tol_rgb
                    and abs(int(a) - int(a2)) <= tol_a
                ):
                    run_len += 1
                else:
                    break
            if not is_pixel:
                qr = (int(r) // 12) * 12
                qg = (int(g) // 12) * 12
                qb = (int(b) // 12) * 12
                qa = round(int(a) / 255.0, 2)
            else:
                qr, qg, qb = int(r), int(g), int(b)
                qa = round(int(a) / 255.0, 2)

            key = (qr, qg, qb, qa)
            if key not in color_groups:
                color_groups[key] = []
            color_groups[key].append((x, y, run_len))
            x += run_len

    shapes = []
    for (r, g, b, alpha), rects in color_groups.items():
        group_items = []
        for rx, ry, rlen in rects:
            rw = rlen * px_size + overlap
            rh = px_size + overlap
            cx = ox + (rx + rlen / 2.0) * px_size
            cy = oy + (ry + 0.5) * px_size
            group_items.append({
                "ty": "rc",
                "d": 1,
                "s": {"a": 0, "k": [round(rw, 2), round(rh, 2)]},
                "p": {"a": 0, "k": [round(cx, 2), round(cy, 2)]},
                "r": {"a": 0, "k": corner_r},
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
        shapes.append({
            "ty": "gr",
            "it": group_items,
        })
    return shapes, base_w, base_h


def make_tg_kf(keys: list, dim: int = 1) -> list:
    """
    Линейные касательные (x=y) исключают рывки и перелёты между соседними ключевыми кадрами,
    обеспечивая максимально плавное движение на 60 FPS в Telegram TGS.
    """
    out = []
    n = len(keys)
    for idx, item in enumerate(keys):
        t = item["t"]
        s = item["s"]
        if idx < n - 1:
            out.append({
                "i": {"x": [0.5] * dim, "y": [0.5] * dim},
                "o": {"x": [0.5] * dim, "y": [0.5] * dim},
                "t": t,
                "s": s,
            })
        else:
            out.append({
                "t": t,
                "s": s,
            })
    return out


def create_tgs_bytes(image_bytes: bytes, effect: str, custom_prompt: str, speed: str, intensity: str, mode: str) -> bytes:
    fps = 60
    total_frames = 120
    speed_mult = float(SPEED_MODES.get(speed, ("Норма", 1.0))[1])
    intensity_mult = float(INTENSITY_MODES.get(intensity, ("Средне", 1.0))[1])
    eff_key = "custom" if custom_prompt else effect

    # Все 120 кадров без пропуска step=1 для идеальной плавности 60 FPS
    transforms = []
    for f in range(total_frames + 1):
        t = ((f / total_frames) * speed_mult) % 1.0
        tf = get_frame_transform(eff_key, t, intensity_mult, custom_prompt)
        transforms.append((f, tf))

    only_tfs = [tf for _, tf in transforms]

    assets = []
    layers = []

    if mode in ("smooth", "pixel"):
        is_pixel = mode == "pixel"
        grid_size = 44 if is_pixel else 76
        img = prepare_image(image_bytes, grid_size, is_pixel=is_pixel)
        shapes, base_w, base_h = build_vector_shapes(img, target_span=500.0, is_pixel=is_pixel)

        # Автоподгонка размера под 512x512 с учётом максимальной амплитуды эффекта
        fit_factor = compute_safe_fit_scale(base_w, base_h, only_tfs, canvas_size=512.0, margin=4.0)

        # Если файл превышает 62 КБ в гладком режиме, аккуратно снижаем сетку один раз
        def assemble_vector_lottie(curr_shapes, curr_fit):
            pos_k, scale_k, rot_k, op_k = [], [], [], []
            for f, tf in transforms:
                pos_k.append({"t": f, "s": [round(float(tf["x"]), 2), round(float(tf["y"]), 2), 0]})
                scale_k.append({
                    "t": f,
                    "s": [
                        round(float(tf["sx"]) * curr_fit, 2),
                        round(float(tf["sy"]) * curr_fit, 2),
                        100,
                    ],
                })
                rot_k.append({"t": f, "s": [round(float(tf["r"]), 2)]})
                op_k.append({"t": f, "s": [round(float(tf["o"]), 2)]})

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
                            "o": {"a": 1, "k": make_tg_kf(op_k, dim=1)},
                            "r": {"a": 1, "k": make_tg_kf(rot_k, dim=1)},
                            "p": {"a": 1, "k": make_tg_kf(pos_k, dim=2)},
                            "a": {"a": 0, "k": [0, 0, 0]},
                            "s": {"a": 1, "k": make_tg_kf(scale_k, dim=3)},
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

        lottie = assemble_vector_lottie(shapes, fit_factor)
        raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=9) as gz:
            gz.write(raw_json)
        result = out.getvalue()

        if len(result) > 62 * 1024 and not is_pixel:
            img_fallback = prepare_image(image_bytes, 58, is_pixel=False)
            shapes_fb, bw_fb, bh_fb = build_vector_shapes(img_fallback, target_span=500.0, is_pixel=False)
            fit_fb = compute_safe_fit_scale(bw_fb, bh_fb, only_tfs, canvas_size=512.0, margin=4.0)
            lottie = assemble_vector_lottie(shapes_fb, fit_fb)
            raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
            out = io.BytesIO()
            with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=9) as gz:
                gz.write(raw_json)
            result = out.getvalue()

        gc.collect()
        return result

    else:
        img = prepare_image(image_bytes, 460, is_pixel=False)
        w, h = img.size
        fit_factor = compute_safe_fit_scale(float(w), float(h), only_tfs, canvas_size=512.0, margin=4.0)

        pos_k, scale_k, rot_k, op_k = [], [], [], []
        for f, tf in transforms:
            pos_k.append({"t": f, "s": [round(float(tf["x"]), 2), round(float(tf["y"]), 2), 0]})
            scale_k.append({
                "t": f,
                "s": [
                    round(float(tf["sx"]) * fit_factor, 2),
                    round(float(tf["sy"]) * fit_factor, 2),
                    100,
                ],
            })
            rot_k.append({"t": f, "s": [round(float(tf["r"]), 2)]})
            op_k.append({"t": f, "s": [round(float(tf["o"]), 2)]})

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        assets.append({
            "id": "img_0",
            "w": w,
            "h": h,
            "u": "",
            "p": f"data:image/png;base64,{b64}",
            "e": 1,
        })
        layers.append({
            "ddd": 0,
            "ind": 1,
            "ty": 2,
            "nm": "hd_sticker",
            "refId": "img_0",
            "sr": 1,
            "ks": {
                "o": {"a": 1, "k": make_tg_kf(op_k, dim=1)},
                "r": {"a": 1, "k": make_tg_kf(rot_k, dim=1)},
                "p": {"a": 1, "k": make_tg_kf(pos_k, dim=2)},
                "a": {"a": 0, "k": [round(w / 2.0, 2), round(h / 2.0, 2), 0]},
                "s": {"a": 1, "k": make_tg_kf(scale_k, dim=3)},
            },
            "ao": 0,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        })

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

        raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        out = io.BytesIO()
        with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=9) as gz:
            gz.write(raw_json)
        result = out.getvalue()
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
