import os
import re
import gzip
import json
import time
import asyncio
import zipfile
import logging
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image, ImageSequence
from aiogram import Bot, Dispatcher, F, Router
from aiogram.types import (
    Message,
    CallbackQuery,
    FSInputFile,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
)
from aiogram.filters import CommandStart, Command
from aiogram.enums import ParseMode

# ==============================================================================
# КОНФИГУРАЦИЯ И ЛОГИРОВАНИЕ
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
)
logger = logging.getLogger("TGS_Bot")

BOT_TOKEN = os.getenv("BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
PORT = int(os.getenv("PORT", "8080"))
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "")

TGS_STICKER_SIZE = 512
TGS_EMOJI_SIZE = 100
MAX_FPS = 60
MAX_DURATION_SEC = 3.0
MAX_FRAMES = int(MAX_FPS * MAX_DURATION_SEC)
MAX_TGS_BYTES = 64 * 1024
MAX_BATCH_FILES = 50


# ==============================================================================
# KEEP-ALIVE ВЕБ-СЕРВЕР (ЧТОБЫ RENDER НЕ УСЫПЛЯЛ БОТА)
# ==============================================================================

class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK - TGS Converter Bot is alive")

    def log_message(self, format, *args):
        pass


def run_health_server():
    try:
        server = HTTPServer(("0.0.0.0", PORT), HealthCheckHandler)
        logger.info("Health-check сервер запущен на порту %s", PORT)
        server.serve_forever()
    except Exception as e:
        logger.error("Ошибка запуска health-check сервера: %s", e)


def keep_alive_pinger():
    if not RENDER_EXTERNAL_URL:
        return
    while True:
        time.sleep(600)
        try:
            urllib.request.urlopen(RENDER_EXTERNAL_URL, timeout=10)
            logger.debug("Keep-alive ping отправлен успешно")
        except Exception as e:
            logger.warning("Keep-alive ping не удался: %s", e)


def start_keep_alive():
    t_server = threading.Thread(target=run_health_server, daemon=True)
    t_server.start()
    if RENDER_EXTERNAL_URL:
        t_ping = threading.Thread(target=keep_alive_pinger, daemon=True)
        t_ping.start()


# ==============================================================================
# НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ
# ==============================================================================

DEFAULT_SETTINGS = {
    "mode": "sticker",
    "grid": 24,
    "smooth": True,
    "detail": "balanced",
    "outline": False,
}

user_settings: Dict[int, dict] = {}


def get_settings(user_id: int) -> dict:
    if user_id not in user_settings:
        user_settings[user_id] = DEFAULT_SETTINGS.copy()
    return user_settings[user_id]


def build_settings_keyboard(user_id: int) -> InlineKeyboardMarkup:
    s = get_settings(user_id)
    mode_text = "Стикер (512x512)" if s["mode"] == "sticker" else "Эмодзи (100x100)"
    smooth_text = "ВКЛ" if s["smooth"] else "ВЫКЛ"
    outline_text = "ВКЛ" if s["outline"] else "ВЫКЛ"
    detail_map = {"low": "Сжатие", "balanced": "Баланс", "high": "Детали"}

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"Формат: {mode_text}",
                    callback_data="toggle_mode",
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"Сетка: {s['grid']}x{s['grid']}",
                    callback_data="cycle_grid",
                ),
                InlineKeyboardButton(
                    text=f"Сглаживание: {smooth_text}",
                    callback_data="toggle_smooth",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=f"Качество: {detail_map[s['detail']]}",
                    callback_data="cycle_detail",
                ),
                InlineKeyboardButton(
                    text=f"Обводка: {outline_text}",
                    callback_data="toggle_outline",
                ),
            ],
        ]
    )


# ==============================================================================
# ВЕКТОРИЗАЦИЯ И СБОРКА LOTTIE (.TGS) БЕЗ ХРОМАТИЧЕСКИХ АБЕРРАЦИЙ
# ==============================================================================

def quantize_frame_clean(
    img: Image.Image,
    grid_size: int,
    max_colors: int = 16,
    smooth: bool = True,
) -> np.ndarray:
    rgba = img.convert("RGBA")

    w, h = rgba.size
    scale = min(grid_size / w, grid_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resample_filter = Image.Resampling.BILINEAR if smooth else Image.Resampling.NEAREST
    resized = rgba.resize((new_w, new_h), resample=resample_filter)

    canvas = Image.new("RGBA", (grid_size, grid_size), (0, 0, 0, 0))
    offset_x = (grid_size - new_w) // 2
    offset_y = (grid_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))

    arr = np.array(canvas, dtype=np.uint8)

    alpha_mask = arr[:, :, 3] >= 128
    arr[~alpha_mask] = [0, 0, 0, 0]
    arr[alpha_mask, 3] = 255

    if not np.any(alpha_mask):
        return arr

    rgb_img = Image.fromarray(arr[:, :, :3], mode="RGB")
    quantized_rgb = rgb_img.quantize(
        colors=max_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    ).convert("RGB")

    q_arr = np.array(quantized_rgb, dtype=np.uint8)
    result = np.zeros((grid_size, grid_size, 4), dtype=np.uint8)
    result[alpha_mask, :3] = q_arr[alpha_mask]
    result[alpha_mask, 3] = 255

    return result


def merge_horizontal_runs(rgba_grid: np.ndarray) -> List[Tuple[int, int, int, Tuple[int, int, int]]]:
    h, w, _ = rgba_grid.shape
    runs = []
    for y in range(h):
        x = 0
        while x < w:
            r, g, b, a = rgba_grid[y, x]
            if a == 0:
                x += 1
                continue
            run_len = 1
            while (
                x + run_len < w
                and rgba_grid[y, x + run_len, 3] == 255
                and rgba_grid[y, x + run_len, 0] == r
                and rgba_grid[y, x + run_len, 1] == g
                and rgba_grid[y, x + run_len, 2] == b
            ):
                run_len += 1
            runs.append((x, y, run_len, (int(r), int(g), int(b))))
            x += run_len
    return runs


def build_lottie_dict(
    frames_rgba: List[np.ndarray],
    fps: int,
    canvas_size: int,
    grid_size: int,
    use_outline: bool = False,
) -> dict:
    total_frames = len(frames_rgba)
    cell_size = canvas_size / grid_size
    overlap = 0.35 if grid_size <= 32 else 0.2

    layers = []

    for frame_idx, grid in enumerate(frames_rgba):
        runs = merge_horizontal_runs(grid)
        color_groups: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}
        for x, y, width, color in runs:
            color_groups.setdefault(color, []).append((x, y, width))

        shapes_list = []
        for idx, (color, rects) in enumerate(color_groups.items()):
            r_norm = round(color[0] / 255.0, 4)
            g_norm = round(color[1] / 255.0, 4)
            b_norm = round(color[2] / 255.0, 4)

            group_items = []
            for r_i, (gx, gy, gw) in enumerate(rects):
                rect_w = round(gw * cell_size + overlap, 2)
                rect_h = round(cell_size + overlap, 2)
                pos_x = round((gx + gw / 2.0) * cell_size, 2)
                pos_y = round((gy + 0.5) * cell_size, 2)

                group_items.append(
                    {
                        "ty": "rc",
                        "d": 1,
                        "s": {"a": 0, "k": [rect_w, rect_h]},
                        "p": {"a": 0, "k": [pos_x, pos_y]},
                        "r": {"a": 0, "k": 0},
                        "nm": f"R{r_i}",
                    }
                )

            if use_outline:
                group_items.append(
                    {
                        "ty": "st",
                        "c": {"a": 0, "k": [0.08, 0.08, 0.08, 1]},
                        "o": {"a": 0, "k": 100},
                        "w": {"a": 0, "k": max(1.0, round(cell_size * 0.08, 2))},
                        "lc": 2,
                        "lj": 2,
                        "nm": "Stroke",
                    }
                )

            group_items.append(
                {
                    "ty": "fl",
                    "c": {"a": 0, "k": [r_norm, g_norm, b_norm, 1]},
                    "o": {"a": 0, "k": 100},
                    "r": 1,
                    "nm": "Fill",
                }
            )

            group_items.append(
                {
                    "ty": "tr",
                    "p": {"a": 0, "k": [0, 0]},
                    "a": {"a": 0, "k": [0, 0]},
                    "s": {"a": 0, "k": [100, 100]},
                    "r": {"a": 0, "k": 0},
                    "o": {"a": 0, "k": 100},
                }
            )

            shapes_list.append(
                {
                    "ty": "gr",
                    "it": group_items,
                    "nm": f"C{idx}",
                }
            )

        layer = {
            "ddd": 0,
            "ind": frame_idx + 1,
            "ty": 4,
            "nm": f"F{frame_idx}",
            "sr": 1,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [0, 0, 0]},
                "a": {"a": 0, "k": [0, 0, 0]},
                "s": {"a": 0, "k": [100, 100, 100]},
            },
            "ao": 0,
            "shapes": shapes_list,
            "ip": frame_idx,
            "op": frame_idx + 1,
            "st": 0,
            "bm": 0,
        }
        layers.append(layer)

    op_frames = max(1, total_frames)

    return {
        "v": "5.5.2",
        "fr": fps,
        "ip": 0,
        "op": op_frames,
        "w": canvas_size,
        "h": canvas_size,
        "nm": "TGS_Sticker",
        "ddd": 0,
        "assets": [],
        "layers": layers,
    }


def extract_frames_from_image(file_path: str) -> Tuple[List[Image.Image], int]:
    frames: List[Image.Image] = []
    durations_ms: List[int] = []

    with Image.open(file_path) as im:
        is_animated = getattr(im, "is_animated", False) and getattr(im, "n_frames", 1) > 1
        if not is_animated:
            frames.append(im.convert("RGBA"))
            return frames, 30

        for frame in ImageSequence.Iterator(im):
            frames.append(frame.convert("RGBA"))
            dur = frame.info.get("duration", 40)
            if not dur or dur <= 0:
                dur = 40
            durations_ms.append(int(dur))

    total_ms = sum(durations_ms)
    total_sec = total_ms / 1000.0
    raw_fps = len(frames) / max(0.05, total_sec)

    target_fps = 60 if raw_fps > 42 else 30

    max_allowed_frames = target_fps * 3
    if total_sec > MAX_DURATION_SEC:
        step = len(frames) / max_allowed_frames
        frames = [frames[int(i * step)] for i in range(max_allowed_frames)]
    elif len(frames) > max_allowed_frames:
        step = len(frames) / max_allowed_frames
        frames = [frames[int(i * step)] for i in range(max_allowed_frames)]

    return frames, target_fps


def convert_to_tgs_bytes(input_path: str, settings: dict) -> Tuple[bytes, dict]:
    canvas_size = TGS_STICKER_SIZE if settings["mode"] == "sticker" else TGS_EMOJI_SIZE
    base_grid = settings["grid"]
    smooth = settings["smooth"]
    use_outline = settings["outline"]
    detail = settings["detail"]

    raw_frames, target_fps = extract_frames_from_image(input_path)

    if detail == "high":
        attempts = [
            (base_grid, 24, 1),
            (base_grid, 16, 1),
            (max(16, base_grid - 8), 12, 1),
            (16, 10, 2),
        ]
    elif detail == "low":
        attempts = [
            (max(16, base_grid - 8), 12, 1),
            (16, 10, 1),
            (16, 8, 2),
        ]
    else:
        attempts = [
            (base_grid, 16, 1),
            (base_grid, 12, 1),
            (max(16, base_grid - 8), 10, 1),
            (16, 8, 2),
        ]

    best_tgs = b""
    meta = {}

    for grid_sz, max_colors, frame_step in attempts:
        stepped_frames = raw_frames[::frame_step]
        effective_fps = target_fps
        if frame_step > 1 and target_fps == 60:
            effective_fps = 30

        quantized_list = [
            quantize_frame_clean(f, grid_size=grid_sz, max_colors=max_colors, smooth=smooth)
            for f in stepped_frames
        ]

        lottie_data = build_lottie_dict(
            frames_rgba=quantized_list,
            fps=effective_fps,
            canvas_size=canvas_size,
            grid_size=grid_sz,
            use_outline=use_outline,
        )

        json_bytes = json.dumps(lottie_data, separators=(",", ":")).encode("utf-8")
        tgs_bytes = gzip.compress(json_bytes, compresslevel=9)
        best_tgs = tgs_bytes

        meta = {
            "size_kb": round(len(tgs_bytes) / 1024, 2),
            "frames": len(quantized_list),
            "fps": effective_fps,
            "grid": grid_sz,
            "canvas": canvas_size,
        }

        if len(tgs_bytes) <= MAX_TGS_BYTES:
            return tgs_bytes, meta

    return best_tgs, meta


# ==============================================================================
# ОБРАБОТЧИКИ TELEGRAM БОТА
# ==============================================================================

router = Router()
conversion_semaphore = asyncio.Semaphore(2)


@router.message(CommandStart())
async def cmd_start(message: Message):
    lines = [
        "Привет! Я конвертирую *GIF, WebP, PNG и JPG* в формат *TGS*",
        "(анимированные стикеры и эмодзи для Telegram).",
        "",
        "*Что поддерживается:*",
        "• Одиночные GIF, WebP, PNG, JPG",
        "• Пакетная отправка (несколько файлов сразу)",
        "• *ZIP-архивы* с набором картинок/гифок (верну готовый ZIP с `.tgs`)",
        "",
        "Отправь файл или настрой параметры ниже:",
    ]
    await message.answer(
        chr(10).join(lines),
        parse_mode=ParseMode.MARKDOWN,
        reply_markup=build_settings_keyboard(message.from_user.id),
    )


@router.message(Command("settings"))
async def cmd_settings(message: Message):
    await message.answer(
        "Текущие настройки конвертации:",
        reply_markup=build_settings_keyboard(message.from_user.id),
    )


@router.callback_query(
    F.data.in_({"toggle_mode", "cycle_grid", "toggle_smooth", "cycle_detail", "toggle_outline"})
)
async def handle_settings_callback(callback: CallbackQuery):
    uid = callback.from_user.id
    s = get_settings(uid)

    if callback.data == "toggle_mode":
        s["mode"] = "emoji" if s["mode"] == "sticker" else "sticker"
    elif callback.data == "cycle_grid":
        grids = [16, 24, 32, 48]
        idx = grids.index(s["grid"]) if s["grid"] in grids else 1
        s["grid"] = grids[(idx + 1) % len(grids)]
    elif callback.data == "toggle_smooth":
        s["smooth"] = not s["smooth"]
    elif callback.data == "cycle_detail":
        levels = ["low", "balanced", "high"]
        idx = levels.index(s["detail"])
        s["detail"] = levels[(idx + 1) % len(levels)]
    elif callback.data == "toggle_outline":
        s["outline"] = not s["outline"]

    await callback.message.edit_reply_markup(reply_markup=build_settings_keyboard(uid))
    await callback.answer("Настройки обновлены")


async def process_single_file(
    bot: Bot,
    message: Message,
    file_id: str,
    original_name: str,
):
    uid = message.from_user.id
    settings = get_settings(uid)

    async with conversion_semaphore:
        with tempfile.TemporaryDirectory() as tmpdir:
            safe_name = re.sub(r"[^\w\-.]", "_", original_name)
            in_path = os.path.join(tmpdir, safe_name)

            tg_file = await bot.get_file(file_id)
            await bot.download_file(tg_file.file_path, destination=in_path)

            loop = asyncio.get_running_loop()
            tgs_bytes, meta = await loop.run_in_executor(
                None, convert_to_tgs_bytes, in_path, settings
            )

            stem = Path(safe_name).stem or "sticker"
            out_path = os.path.join(tmpdir, f"{stem}.tgs")
            with open(out_path, "wb") as f:
                f.write(tgs_bytes)

            caption_lines = [
                f"✅ `{stem}.tgs`",
                f"Размер: {meta['size_kb']} КБ | {meta['canvas']}x{meta['canvas']} | {meta['frames']} кадр. ({meta['fps']} FPS)",
            ]
            if len(tgs_bytes) > MAX_TGS_BYTES:
                caption_lines.append("⚠️ Размер превышает 64 КБ — попробуйте уменьшить сетку до 16x16.")

            await message.answer_document(
                document=FSInputFile(out_path, filename=f"{stem}.tgs"),
                caption=chr(10).join(caption_lines),
                parse_mode=ParseMode.MARKDOWN,
            )


async def process_zip_archive(
    bot: Bot,
    message: Message,
    file_id: str,
    original_name: str,
):
    uid = message.from_user.id
    settings = get_settings(uid)
    status_msg = await message.answer("⏳ Распаковываю архив и конвертирую файлы в TGS...")

    async with conversion_semaphore:
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_in_path = os.path.join(tmpdir, "input.zip")
            extract_dir = os.path.join(tmpdir, "extracted")
            out_dir = os.path.join(tmpdir, "tgs_out")
            os.makedirs(extract_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)

            tg_file = await bot.get_file(file_id)
            await bot.download_file(tg_file.file_path, destination=zip_in_path)

            try:
                with zipfile.ZipFile(zip_in_path, "r") as zf:
                    zf.extractall(extract_dir)
            except zipfile.BadZipFile:
                await status_msg.edit_text("❌ Ошибка: файл повреждён или не является ZIP-архивом.")
                return

            supported_exts = {".gif", ".webp", ".png", ".jpg", ".jpeg", ".apng"}
            files_to_convert = []
            for root, _, files in os.walk(extract_dir):
                for fname in sorted(files):
                    if fname.startswith(".") or "__MACOSX" in root:
                        continue
                    if Path(fname).suffix.lower() in supported_exts:
                        files_to_convert.append(os.path.join(root, fname))

            if not files_to_convert:
                await status_msg.edit_text("❌ В архиве не найдено изображений (GIF, WebP, PNG, JPG).")
                return

            if len(files_to_convert) > MAX_BATCH_FILES:
                files_to_convert = files_to_convert[:MAX_BATCH_FILES]

            loop = asyncio.get_running_loop()
            converted_count = 0
            oversized_count = 0

            for idx, fpath in enumerate(files_to_convert, 1):
                try:
                    tgs_bytes, _ = await loop.run_in_executor(
                        None, convert_to_tgs_bytes, fpath, settings
                    )
                    if len(tgs_bytes) > MAX_TGS_BYTES:
                        oversized_count += 1
                    stem = re.sub(r"[^\w\-]", "_", Path(fpath).stem) or f"item_{idx}"
                    out_tgs = os.path.join(out_dir, f"{idx:02d}_{stem}.tgs")
                    with open(out_tgs, "wb") as out_f:
                        out_f.write(tgs_bytes)
                    converted_count += 1
                except Exception as e:
                    logger.error("Ошибка конвертации файла %s: %s", fpath, e)

            if converted_count == 0:
                await status_msg.edit_text("❌ Не удалось сконвертировать ни одного файла из архива.")
                return

            zip_out_name = f"{Path(original_name).stem}_tgs.zip"
            zip_out_path = os.path.join(tmpdir, zip_out_name)
            with zipfile.ZipFile(zip_out_path, "w", zipfile.ZIP_STORED) as zout:
                for fname in sorted(os.listdir(out_dir)):
                    zout.write(os.path.join(out_dir, fname), arcname=fname)

            report_lines = [f"✅ Готово! Сконвертировано файлов: *{converted_count}*."]
            if oversized_count > 0:
                report_lines.append(
                    f"⚠️ У {oversized_count} файл(ов) размер превысил 64 КБ — для них уменьшите сетку до 16x16."
                )

            await status_msg.delete()
            await message.answer_document(
                document=FSInputFile(zip_out_path, filename=zip_out_name),
                caption=chr(10).join(report_lines),
                parse_mode=ParseMode.MARKDOWN,
            )


@router.message(F.animation)
async def handle_animation(message: Message, bot: Bot):
    anim = message.animation
    fname = anim.file_name or f"anim_{anim.file_unique_id}.gif"
    try:
        await process_single_file(bot, message, anim.file_id, fname)
    except Exception as e:
        logger.exception("Ошибка обработки animation")
        await message.answer(f"❌ Ошибка при конвертации анимации: {e}")


@router.message(F.photo)
async def handle_photo(message: Message, bot: Bot):
    photo = message.photo[-1]
    fname = f"photo_{photo.file_unique_id}.jpg"
    try:
        await process_single_file(bot, message, photo.file_id, fname)
    except Exception as e:
        logger.exception("Ошибка обработки photo")
        await message.answer(f"❌ Ошибка при конвертации фото: {e}")


@router.message(F.sticker)
async def handle_sticker(message: Message, bot: Bot):
    st = message.sticker
    if st.is_animated or st.is_video:
        await message.answer("ℹ️ Отправьте GIF, WebP или изображение файлом (документом).")
        return
    fname = f"sticker_{st.file_unique_id}.webp"
    try:
        await process_single_file(bot, message, st.file_id, fname)
    except Exception as e:
        logger.exception("Ошибка обработки sticker")
        await message.answer(f"❌ Ошибка при конвертации стикера: {e}")


@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    doc = message.document
    fname = doc.file_name or f"file_{doc.file_unique_id}"
    ext = Path(fname).suffix.lower()

    try:
        if ext == ".zip":
            await process_zip_archive(bot, message, doc.file_id, fname)
        elif ext in {".gif", ".webp", ".png", ".jpg", ".jpeg", ".apng"}:
            await process_single_file(bot, message, doc.file_id, fname)
        else:
            await message.answer(
                "❌ Неподдерживаемый формат. Отправьте *GIF, WebP, PNG, JPG* или *ZIP-архив*.",
                parse_mode=ParseMode.MARKDOWN,
            )
    except Exception as e:
        logger.exception("Ошибка обработки document")
        await message.answer(f"❌ Ошибка при обработке файла `{fname}`: {e}", parse_mode=ParseMode.MARKDOWN)


# ==============================================================================
# ТОЧКА ВХОДА
# ==============================================================================

async def main():
    if BOT_TOKEN == "YOUR_BOT_TOKEN_HERE" or not BOT_TOKEN:
        logger.warning("ВНИМАНИЕ: Укажите токен бота в переменной окружения BOT_TOKEN!")

    start_keep_alive()

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)

    logger.info("Бот запущен и готов к работе...")
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
