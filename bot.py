import asyncio
import base64
import gzip
import io
import json
import logging
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from PIL import Image

from effects import (
    ALL_EFFECTS,
    EMOTION_EFFECTS,
    INTENSITY_MODES,
    SPEED_MODES,
    STANDARD_EFFECTS,
    get_frame_transform,
)

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.getenv("BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
PORT = int(os.getenv("PORT", "8080"))
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "")

# Хранилище сессий пользователей в памяти
USER_SESSIONS: dict[int, dict] = {}
PAGE_SIZE = 12


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        return


def start_keep_alive():
    server = HTTPServer(("0.0.0.0", PORT), HealthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    if RENDER_EXTERNAL_URL:
        def self_ping():
            while True:
                time.sleep(300)
                try:
                    urllib.request.urlopen(RENDER_EXTERNAL_URL, timeout=10)
                except Exception:
                    pass

        threading.Thread(target=self_ping, daemon=True).start()


def image_to_hd_png_b64(img: Image.Image) -> tuple[str, int, int]:
    """Режим HD: сохраняет картинку целиком как PNG без потери деталей."""
    img = img.convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    max_side = 360
    w, h = img.size
    scale = min(max_side / max(w, 1), max_side / max(h, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", nw, nh


def image_to_vector_shapes(img: Image.Image, grid: int = 32) -> list[dict]:
    """Режим Вектор: пиксельная векторизация с объединением горизонтальных полос."""
    img = img.convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    w, h = img.size
    scale = min(grid / max(w, 1), grid / max(h, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = img.resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.array(small)

    canvas_target = 340.0
    px_size = canvas_target / max(nw, nh)
    offset_x = -(nw * px_size) / 2.0
    offset_y = -(nh * px_size) / 2.0

    shapes = []
    for y in range(nh):
        x = 0
        while x < nw:
            r, g, b, a = arr[y, x]
            if a < 64:
                x += 1
                continue
            qr, qg, qb = (int(r) // 16) * 16, (int(g) // 16) * 16, (int(b) // 16) * 16
            run_len = 1
            while x + run_len < nw:
                nr, ng, nb, na = arr[y, x + run_len]
                if na < 64:
                    break
                if (int(nr) // 16) * 16 == qr and (int(ng) // 16) * 16 == qg and (int(nb) // 16) * 16 == qb:
                    run_len += 1
                else:
                    break
            shapes.append({
                "x": round(offset_x + (x + run_len / 2.0) * px_size, 2),
                "y": round(offset_y + (y + 0.5) * px_size, 2),
                "w": round(run_len * px_size + 0.4, 2),
                "h": round(px_size + 0.4, 2),
                "c": [round(qr / 255.0, 3), round(qg / 255.0, 3), round(qb / 255.0, 3), 1],
            })
            x += run_len
    return shapes


def build_tgs_bytes(session: dict) -> bytes:
    """Генерирует валидный сжатый Lottie JSON (.tgs) 512x512, 60 FPS, <= 3 сек."""
    fps = 60
    speed_mult = SPEED_MODES[session["speed"]][1]
    duration_sec = round(1.8 / speed_mult, 2)
    duration_sec = max(0.6, min(3.0, duration_sec))
    total_frames = int(round(fps * duration_sec))

    effect_key = session["effect"]
    intensity = INTENSITY_MODES[session["intensity"]][1]
    custom_text = session.get("custom_text", "")
    mode = session["mode"]

    pos_keys, scale_keys, rot_keys, op_keys = [], [], [], []
    step = 2
    frames = list(range(0, total_frames, step))
    if frames[-1] != total_frames:
        frames.append(total_frames)

    for idx, f in enumerate(frames):
        t_norm = (f % total_frames) / float(total_frames)
        tr = get_frame_transform(effect_key, t_norm, intensity=intensity, custom_text=custom_text)
        nxt = frames[idx + 1] if idx + 1 < len(frames) else total_frames + step

        pos_keys.append({
            "t": f,
            "s": [tr["x"], tr["y"], 0],
            "i": {"x": [0.42], "y": [0.42]},
            "o": {"x": [0.58], "y": [0.58]},
        })
        scale_keys.append({
            "t": f,
            "s": [tr["sx"], tr["sy"], 100],
            "i": {"x": [0.42, 0.42, 0.42], "y": [0.42, 0.42, 0.42]},
            "o": {"x": [0.58, 0.58, 0.58], "y": [0.58, 0.58, 0.58]},
        })
        rot_keys.append({
            "t": f,
            "s": [tr["r"]],
            "i": {"x": [0.42], "y": [0.42]},
            "o": {"x": [0.58], "y": [0.58]},
        })
        op_keys.append({
            "t": f,
            "s": [tr["o"]],
            "i": {"x": [0.42], "y": [0.42]},
            "o": {"x": [0.58], "y": [0.58]},
        })

    ks = {
        "o": {"a": 1, "k": op_keys},
        "r": {"a": 1, "k": rot_keys},
        "p": {"a": 1, "k": pos_keys},
        "a": {"a": 0, "k": [0, 0, 0]},
        "s": {"a": 1, "k": scale_keys},
    }

    assets = []
    layers = []

    if mode == "hd":
        b64_uri, w, h = session["hd_cache"]
        ks["a"] = {"a": 0, "k": [w / 2.0, h / 2.0, 0]}
        assets.append({
            "id": "img_0",
            "w": w,
            "h": h,
            "u": "",
            "p": b64_uri,
            "e": 1,
        })
        layers.append({
            "ddd": 0,
            "ind": 1,
            "ty": 2,
            "nm": "hd_sticker",
            "refId": "img_0",
            "sr": 1,
            "ks": ks,
            "ao": 0,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        })
    else:
        shapes_data = session["vec_cache"]
        shape_items = []
        for idx, sh in enumerate(shapes_data):
            shape_items.append({
                "ty": "gr",
                "it": [
                    {
                        "ty": "rc",
                        "d": 1,
                        "s": {"a": 0, "k": [sh["w"], sh["h"]]},
                        "p": {"a": 0, "k": [sh["x"], sh["y"]]},
                        "r": {"a": 0, "k": 1.5},
                    },
                    {
                        "ty": "fl",
                        "c": {"a": 0, "k": sh["c"]},
                        "o": {"a": 0, "k": 100},
                        "r": 1,
                    },
                    {
                        "ty": "tr",
                        "p": {"a": 0, "k": [0, 0]},
                        "a": {"a": 0, "k": [0, 0]},
                        "s": {"a": 0, "k": [100, 100]},
                        "r": {"a": 0, "k": 0},
                        "o": {"a": 0, "k": 100},
                    },
                ],
                "nm": f"p_{idx}",
            })
        layers.append({
            "ddd": 0,
            "ind": 1,
            "ty": 4,
            "nm": "vector_sticker",
            "sr": 1,
            "ks": ks,
            "ao": 0,
            "shapes": shape_items,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        })

    lottie = {
        "v": "5.7.4",
        "fr": fps,
        "ip": 0,
        "op": total_frames,
        "w": 512,
        "h": 512,
        "nm": "tgs_sticker",
        "ddd": 0,
        "assets": assets,
        "layers": layers,
    }

    raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=9)


def build_keyboard(session: dict) -> InlineKeyboardMarkup:
    cat = session["category"]
    page = session["page"]
    items = list(STANDARD_EFFECTS.items()) if cat == "std" else list(EMOTION_EFFECTS.items())

    total_pages = max(1, (len(items) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    session["page"] = page

    rows = []

    # Вкладки категорий
    std_label = "✅ Эффекты (54)" if cat == "std" else "✨ Эффекты (54)"
    emo_label = "✅ Эмоции (20)" if cat == "emo" else "😊 Эмоции (20)"
    rows.append([
        InlineKeyboardButton(text=std_label, callback_data="cat:std"),
        InlineKeyboardButton(text=emo_label, callback_data="cat:emo"),
    ])

    # Сетка эффектов 3x4
    chunk = items[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]
    for i in range(0, len(chunk), 3):
        row = []
        for key, (label, _) in chunk[i : i + 3]:
            prefix = "🔹 " if session["effect"] == key else ""
            row.append(InlineKeyboardButton(text=f"{prefix}{label}", callback_data=f"eff:{key}"))
        rows.append(row)

    # Навигация по страницам
    if total_pages > 1:
        prev_p = (page - 1) % total_pages
        next_p = (page + 1) % total_pages
        rows.append([
            InlineKeyboardButton(text="⬅️", callback_data=f"page:{prev_p}"),
            InlineKeyboardButton(text=f"📄 {page + 1}/{total_pages}", callback_data="noop"),
            InlineKeyboardButton(text="➡️", callback_data=f"page:{next_p}"),
        ])

    # Скорость анимации
    speed_row = []
    for sp_key, (sp_label, _) in SPEED_MODES.items():
        mark = "✓ " if session["speed"] == sp_key else ""
        speed_row.append(InlineKeyboardButton(text=f"{mark}{sp_label}", callback_data=f"spd:{sp_key}"))
    rows.append(speed_row)

    # Сила эффекта
    int_row = []
    for in_key, (in_label, _) in INTENSITY_MODES.items():
        mark = "✓ " if session["intensity"] == in_key else ""
        int_row.append(InlineKeyboardButton(text=f"{mark}{in_label}", callback_data=f"int:{in_key}"))
    rows.append(int_row)

    # Переключение HD / Вектор
    hd_text = "✅ 🖼️ HD (чётко)" if session["mode"] == "hd" else "🖼️ HD (чётко)"
    vec_text = "✅ 🧩 Вектор (пиксели)" if session["mode"] == "vec" else "🧩 Вектор (пиксели)"
    rows.append([
        InlineKeyboardButton(text=hd_text, callback_data="mode:hd"),
        InlineKeyboardButton(text=vec_text, callback_data="mode:vec"),
    ])

    return InlineKeyboardMarkup(inline_keyboard=rows)


def format_caption(session: dict) -> str:
    eff = session["effect"]
    if eff == "custom":
        eff_name = f"✍️ Свой эффект: «{session.get('custom_text', '')}»"
    else:
        eff_name = ALL_EFFECTS.get(eff, (eff, ""))[0]

    sp_name = SPEED_MODES[session["speed"]][0]
    in_name = INTENSITY_MODES[session["intensity"]][0]
    md_name = "🖼️ HD" if session["mode"] == "hd" else "🧩 Вектор"
    return (
        f"🎬 **Анимация готова!**
"
        f"• Эффект: **{eff_name}**
"
        f"• Скорость: **{sp_name}** | Сила: **{in_name}**
"
        f"• Качество: **{md_name}**

"
        f"👇 Выбери другой эффект, скорость или **напиши текстом** свою анимацию "
        f"(например: _«крутится и подпрыгивает вверх»_ или _«летит по диагонали с миганием»_)."
    )


async def send_or_update_sticker(target_msg: Message, session: dict):
    tgs_data = await asyncio.to_thread(build_tgs_bytes, session)
    file_input = BufferedInputFile(tgs_data, filename="animated_sticker.tgs")
    kb = build_keyboard(session)
    caption = format_caption(session)
    await target_msg.answer_document(
        document=file_input,
        caption=caption,
        parse_mode="Markdown",
        reply_markup=kb,
    )


dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(
        "👋 **Привет! Я создаю анимированные стикеры (.tgs) для Telegram.**

"
        "1️⃣ Отправь мне **картинку, фото или статичный стикер** (желательно на прозрачном фоне PNG/WebP).
"
        "2️⃣ Выбери любой из **74 эффектов** (54 движения + 20 эмоций), настрой **скорость** и **силу**.
"
        "3️⃣ Или просто **напиши текстом** любую фразу — я сам соберу анимацию по твоему описанию!"
    )


@dp.message(F.photo | F.document | F.sticker)
async def handle_image(message: Message, bot: Bot):
    file_id = None
    if message.photo:
        file_id = message.photo[-1].file_id
    elif message.sticker:
        if message.sticker.is_animated or message.sticker.is_video:
            await message.answer("⚠️ Отправь статичный стикер или картинку (PNG/WebP/JPG).")
            return
        file_id = message.sticker.file_id
    elif message.document:
        mime = message.document.mime_type or ""
        if not mime.startswith("image/"):
            await message.answer("⚠️ Поддерживаются только изображения (PNG, WebP, JPG).")
            return
        file_id = message.document.file_id

    status_msg = await message.answer("⏳ Обрабатываю изображение и собираю `.tgs`...")
    tg_file = await bot.get_file(file_id)
    raw_bytes = io.BytesIO()
    await bot.download_file(tg_file.file_path, destination=raw_bytes)
    raw_bytes.seek(0)

    img = Image.open(raw_bytes)
    hd_cache = await asyncio.to_thread(image_to_hd_png_b64, img)
    vec_cache = await asyncio.to_thread(image_to_vector_shapes, img, 32)

    session = {
        "hd_cache": hd_cache,
        "vec_cache": vec_cache,
        "effect": "bounce",
        "category": "std",
        "page": 0,
        "speed": "normal",
        "intensity": "medium",
        "mode": "hd",
        "custom_text": "",
    }
    USER_SESSIONS[message.from_user.id] = session

    await send_or_update_sticker(message, session)
    await status_msg.delete()


@dp.callback_query()
async def handle_callbacks(callback: CallbackQuery):
    data = callback.data or ""
    if data == "noop":
        await callback.answer()
        return

    uid = callback.from_user.id
    session = USER_SESSIONS.get(uid)
    if not session:
        await callback.answer("Сначала отправь картинку!", show_alert=True)
        return

    action, val = data.split(":", 1)

    if action == "cat":
        session["category"] = val
        session["page"] = 0
        await callback.message.edit_reply_markup(reply_markup=build_keyboard(session))
        await callback.answer()
        return

    if action == "page":
        session["page"] = int(val)
        await callback.message.edit_reply_markup(reply_markup=build_keyboard(session))
        await callback.answer()
        return

    if action == "eff":
        session["effect"] = val
    elif action == "spd":
        session["speed"] = val
    elif action == "int":
        session["intensity"] = val
    elif action == "mode":
        session["mode"] = val

    await callback.answer("Генерирую стикер...")
    await send_or_update_sticker(callback.message, session)


@dp.message(F.text)
async def handle_text_prompt(message: Message):
    uid = message.from_user.id
    session = USER_SESSIONS.get(uid)
    if not session:
        await message.answer("🖼️ Сначала отправь картинку или стикер, а затем опиши нужную анимацию!")
        return

    query = message.text.strip()
    q_lower = query.lower()

    # Проверяем точное или близкое совпадение со встроенными 74 эффектами
    matched_key = None
    for key, (label, keywords) in ALL_EFFECTS.items():
        clean_label = label.split(" ", 1)[-1].lower()
        if q_lower == clean_label or q_lower in keywords.split():
            matched_key = key
            break

    if matched_key:
        session["effect"] = matched_key
        session["custom_text"] = ""
    else:
        session["effect"] = "custom"
        session["custom_text"] = query

    await send_or_update_sticker(message, session)


async def main():
    start_keep_alive()
    bot = Bot(token=BOT_TOKEN)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
