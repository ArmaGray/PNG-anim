import os
import sys
import json
import time
import math
import zipfile
import io
import re
import threading
import traceback
import urllib.request
import urllib.parse
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from effects import STANDARD_EFFECTS, EMOTION_EFFECTS, ALL_EFFECTS
from vectorizer import (
    rasterize_svg_if_needed,
    extract_animation_frames,
    generate_tgs,
)

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"
FILE_BASE = f"https://api.telegram.org/file/bot{BOT_TOKEN}"

USER_IMAGES = {}
USER_ZIP_STATE = {}
LAST_ACTIVITY = time.time()
RENDER_SEMAPHORE = threading.Semaphore(1)


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        pass


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"Health server listening on port {port}")


def _keep_alive_loop():
    ext_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip()
    if not ext_url:
        return
    while True:
        time.sleep(240)
        if time.time() - LAST_ACTIVITY < 900:
            try:
                urllib.request.urlopen(ext_url, timeout=10).read()
            except Exception:
                pass


def tg_request(method, data=None, files=None, timeout=60):
    url = f"{API_BASE}/{method}"
    if files:
        boundary = f"----WebKitFormBoundary{int(time.time() * 1000)}"
        body = bytearray()
        if data:
            for k, v in data.items():
                if v is None:
                    continue
                body.extend(f"--{boundary}\r\n".encode("utf-8"))
                body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
                body.extend(str(v).encode("utf-8"))
                body.extend(b"\r\n")
        for field_name, file_info in files.items():
            filename, content, mime = file_info
            if isinstance(content, str):
                content = content.encode("utf-8")
            elif isinstance(content, bytearray):
                content = bytes(content)
            elif not isinstance(content, bytes):
                content = bytes(content)
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8")
            )
            body.extend(f"Content-Type: {mime}\r\n\r\n".encode("utf-8"))
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode("utf-8"))
        req = urllib.request.Request(
            url,
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
    else:
        payload = json.dumps(data or {}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        print(f"HTTP {e.code} on {method}: {err_body}")
        try:
            return json.loads(err_body)
        except Exception:
            return {"ok": False, "error_code": e.code, "description": err_body}
    except Exception as e:
        print(f"Request error on {method}: {e}")
        return {"ok": False, "description": str(e)}


def download_tg_file(file_id):
    info = tg_request("getFile", {"file_id": file_id})
    if not info.get("ok"):
        raise RuntimeError(info.get("description", "Не удалось получить файл от Telegram"))
    file_path = info["result"]["file_path"]
    url = f"{FILE_BASE}/{file_path}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read(), file_path


def send_message(chat_id, text, reply_markup=None, parse_mode="HTML"):
    payload = {"chat_id": chat_id, "text": text}
    if parse_mode:
        payload["parse_mode"] = parse_mode
    if reply_markup:
        payload["reply_markup"] = reply_markup
    return tg_request("sendMessage", payload)


def edit_message_text(chat_id, message_id, text, reply_markup=None, parse_mode="HTML"):
    payload = {"chat_id": chat_id, "message_id": message_id, "text": text}
    if parse_mode:
        payload["parse_mode"] = parse_mode
    if reply_markup:
        payload["reply_markup"] = reply_markup
    return tg_request("editMessageText", payload)


def edit_message_reply_markup(chat_id, message_id, reply_markup=None):
    payload = {"chat_id": chat_id, "message_id": message_id}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    return tg_request("editMessageReplyMarkup", payload)


def answer_callback_query(callback_id, text=None, show_alert=False):
    payload = {"callback_query_id": callback_id}
    if text:
        payload["text"] = text
    if show_alert:
        payload["show_alert"] = True
    return tg_request("answerCallbackQuery", payload)


def build_effect_keyboard(src_type, expanded=False, category="std", page=0):
    rows = []
    if src_type in ("lottie", "gif_frames"):
        rows.append([{"text": "🎞 Исходная анимация (вектор .TGS)", "callback_data": "eff:none"}])
    else:
        rows.append([{"text": "⚪️ Без анимации (вектор .TGS)", "callback_data": "eff:none"}])

    total_cnt = len(STANDARD_EFFECTS) + len(EMOTION_EFFECTS)
    if not expanded:
        rows.append([{"text": f"🎬 Выбрать анимацию ({total_cnt} эффектов) ▾", "callback_data": "menu:expand:std:0"}])
        return {"inline_keyboard": rows}

    std_label = f"• 🔵 Обычные ({len(STANDARD_EFFECTS)}) •" if category == "std" else f"🔵 Обычные ({len(STANDARD_EFFECTS)})"
    emo_label = f"• 🩷 Эмоции ({len(EMOTION_EFFECTS)}) •" if category == "emo" else f"🩷 Эмоции ({len(EMOTION_EFFECTS)})"
    rows.append([
        {"text": std_label, "callback_data": "menu:expand:std:0"},
        {"text": emo_label, "callback_data": "menu:expand:emo:0"},
    ])

    items = STANDARD_EFFECTS if category == "std" else EMOTION_EFFECTS
    per_page = 10
    total_pages = max(1, math.ceil(len(items) / per_page))
    page = max(0, min(page, total_pages - 1))
    chunk = items[page * per_page : (page + 1) * per_page]

    for i in range(0, len(chunk), 2):
        row = [{"text": chunk[i][1], "callback_data": f"eff:{chunk[i][0]}"}]
        if i + 1 < len(chunk):
            row.append({"text": chunk[i + 1][1], "callback_data": f"eff:{chunk[i + 1][0]}"})
        rows.append(row)

    if total_pages > 1:
        prev_p = (page - 1) % total_pages
        next_p = (page + 1) % total_pages
        rows.append([
            {"text": "⬅️", "callback_data": f"menu:expand:{category}:{prev_p}"},
            {"text": f"{page + 1}/{total_pages}", "callback_data": "noop"},
            {"text": "➡️", "callback_data": f"menu:expand:{category}:{next_p}"},
        ])

    rows.append([{"text": "🔼 Свернуть анимации", "callback_data": "menu:collapse"}])
    return {"inline_keyboard": rows}


def build_zip_keyboard(state):
    count = len(state.get("items", []))
    title = state.get("title", "Sticker Pack")
    emoji = state.get("emoji", "✨")
    return {
        "inline_keyboard": [
            [{"text": f"😀 Собрать набор эмодзи (512×512, {count} шт.)", "callback_data": "zip:build:custom_emoji"}],
            [{"text": f"🎨 Собрать набор стикеров (512×512, {count} шт.)", "callback_data": "zip:build:regular"}],
            [
                {"text": f"✏️ Название: {title[:18]}", "callback_data": "zip:set_title"},
                {"text": f"😀 Эмодзи: {emoji}", "callback_data": "zip:set_emoji"},
            ],
            [{"text": "➕ Добавить ещё архив в очередь", "callback_data": "zip:add_more"}],
            [{"text": "❌ Отменить очередь", "callback_data": "zip:cancel"}],
        ]
    }


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


def extract_zip_items(raw_bytes):
    items = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = sorted(zf.namelist(), key=natural_sort_key)
        for name in names:
            if name.endswith("/") or "__MACOSX" in name or os.path.basename(name).startswith("."):
                continue
            low = name.lower()
            if low.endswith(".json") or low.endswith(".tgs"):
                data = zf.read(name)
                items.append((os.path.basename(name), data))
    return items


def run_single_render(chat_id, uid, effect_id):
    entry = USER_IMAGES.get(uid)
    if not entry:
        send_message(chat_id, "⚠️ Сначала отправьте картинку, стикер, GIF или JSON.")
        return

    src_type = entry[0]
    eff_label = "Исходная анимация" if (effect_id == "none" and src_type in ("lottie", "gif_frames")) else ALL_EFFECTS.get(effect_id, ("", effect_id))[1]
    status_msg = send_message(chat_id, f"⏳ Конвертирую в векторный <b>.TGS</b> ({eff_label})...")
    status_mid = status_msg.get("result", {}).get("message_id")

    with RENDER_SEMAPHORE:
        try:
            t0 = time.time()
            tgs_bytes = generate_tgs(entry, effect_id=effect_id)
            dt = time.time() - t0
            size_kb = len(tgs_bytes) / 1024.0

            if size_kb > 64.0:
                if status_mid:
                    edit_message_text(chat_id, status_mid, f"⚠️ Размер файла получился <b>{size_kb:.1f} КБ</b> (лимит Telegram — 64 КБ). Попробуйте более простой эффект.")
                return

            if status_mid:
                tg_request("deleteMessage", {"chat_id": chat_id, "message_id": status_mid})

            res = tg_request(
                "sendSticker",
                data={"chat_id": chat_id},
                files={"sticker": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
                timeout=90,
            )
            if res.get("ok"):
                send_message(chat_id, f"✅ Готово! Размер: <b>{size_kb:.1f} КБ</b> ({dt:.1f} сек)\nЭффект: <b>{eff_label}</b>")
            else:
                send_message(chat_id, f"❌ Telegram не принял стикер: {res.get('description', 'неизвестная ошибка')}")
        except Exception as e:
            traceback.print_exc()
            err_txt = f"❌ Ошибка генерации: {e}"
            if status_mid:
                edit_message_text(chat_id, status_mid, err_txt)
            else:
                send_message(chat_id, err_txt)


def process_zip_pack(chat_id, uid, sticker_type):
    state = USER_ZIP_STATE.get(uid)
    if not state or not state.get("items"):
        send_message(chat_id, "⚠️ Очередь архивов пуста. Отправьте .zip файл.")
        return

    items = list(state["items"])
    base_title = state.get("title", "Sticker Pack")
    emoji = state.get("emoji", "✨")
    limit = 200 if sticker_type == "custom_emoji" else 50
    type_name = "эмодзи" if sticker_type == "custom_emoji" else "стикеров"

    me = tg_request("getMe")
    bot_username = me.get("result", {}).get("username", "bot")

    status_msg = send_message(chat_id, f"⏳ Начинаю сборку наборов {type_name} из <b>{len(items)}</b> файлов...")
    status_mid = status_msg.get("result", {}).get("message_id")

    with RENDER_SEMAPHORE:
        try:
            total_items = len(items)
            num_packs = (total_items + limit - 1) // limit
            created_links = []
            skipped = 0

            for p_idx in range(num_packs):
                chunk = items[p_idx * limit : (p_idx + 1) * limit]
                pack_title = f"{base_title} ({p_idx + 1}/{num_packs})" if num_packs > 1 else base_title
                pack_title = pack_title[:64]
                pack_name = f"p_{uid}_{int(time.time())}_{p_idx}_by_{bot_username}"

                pack_created = False
                for idx_in_pack, (fname, raw_data) in enumerate(chunk):
                    if idx_in_pack % 5 == 0 and status_mid:
                        edit_message_text(
                            chat_id,
                            status_mid,
                            f"⏳ Набор <b>{p_idx + 1}/{num_packs}</b>: обрабатываю <b>{idx_in_pack + 1}/{len(chunk)}</b> ({fname})...",
                        )
                    try:
                        tgs_bytes = generate_tgs(("lottie", raw_data), effect_id="none")
                        if len(tgs_bytes) > 64 * 1024:
                            skipped += 1
                            continue
                    except Exception as e:
                        print(f"Skip {fname}: {e}")
                        skipped += 1
                        continue

                    if not pack_created:
                        res = tg_request(
                            "createNewStickerSet",
                            data={
                                "user_id": uid,
                                "name": pack_name,
                                "title": pack_title,
                                "sticker_format": "animated",
                                "sticker_type": sticker_type,
                                "stickers": json.dumps([
                                    {
                                        "sticker": "attach://sticker_file",
                                        "format": "animated",
                                        "emoji_list": [emoji],
                                    }
                                ]),
                            },
                            files={"sticker_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
                            timeout=90,
                        )
                        if res.get("ok"):
                            pack_created = True
                            prefix = "addemoji" if sticker_type == "custom_emoji" else "addstickers"
                            created_links.append(f"• <a href=\"https://t.me/{prefix}/{pack_name}\">{pack_title}</a>")
                        else:
                            print(f"createNewStickerSet error on {fname}: {res}")
                            skipped += 1
                    else:
                        res = tg_request(
                            "addStickerToSet",
                            data={
                                "user_id": uid,
                                "name": pack_name,
                                "sticker": json.dumps({
                                    "sticker": "attach://sticker_file",
                                    "format": "animated",
                                    "emoji_list": [emoji],
                                }),
                            },
                            files={"sticker_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
                            timeout=90,
                        )
                        if not res.get("ok"):
                            print(f"addStickerToSet error on {fname}: {res}")
                            skipped += 1
                    time.sleep(0.8)

            USER_ZIP_STATE.pop(uid, None)
            if created_links:
                msg_text = "✅ <b>Готово! Наборы созданы:</b>\n\n" + "\n".join(created_links)
                if skipped:
                    msg_text += f"\n\n⚠️ Пропущено файлов (ошибка или >64 КБ): {skipped}"
            else:
                msg_text = "❌ Не удалось создать ни одного набора. Проверьте, что внутри ZIP лежат корректные файлы Lottie JSON или .TGS до 64 КБ."

            if status_mid:
                edit_message_text(chat_id, status_mid, msg_text)
            else:
                send_message(chat_id, msg_text)
        except Exception as e:
            traceback.print_exc()
            send_message(chat_id, f"❌ Ошибка при сборке набора: {e}")


def handle_update(upd):
    global LAST_ACTIVITY
    LAST_ACTIVITY = time.time()

    if "callback_query" in upd:
        cb = upd["callback_query"]
        cb_id = cb["id"]
        uid = cb["from"]["id"]
        msg = cb.get("message", {})
        chat_id = msg.get("chat", {}).get("id")
        message_id = msg.get("message_id")
        data = cb.get("data", "")

        if data == "noop":
            answer_callback_query(cb_id)
            return

        if data == "menu:collapse":
            answer_callback_query(cb_id)
            entry = USER_IMAGES.get(uid)
            src_type = entry[0] if entry else "image"
            edit_message_reply_markup(chat_id, message_id, build_effect_keyboard(src_type, expanded=False))
            return

        if data.startswith("menu:expand:"):
            answer_callback_query(cb_id)
            parts = data.split(":")
            cat = parts[2] if len(parts) > 2 else "std"
            page = int(parts[3]) if len(parts) > 3 else 0
            entry = USER_IMAGES.get(uid)
            src_type = entry[0] if entry else "image"
            edit_message_reply_markup(chat_id, message_id, build_effect_keyboard(src_type, expanded=True, category=cat, page=page))
            return

        if data.startswith("eff:"):
            effect_id = data.split(":", 1)[1]
            answer_callback_query(cb_id, "Запускаю генерацию...")
            threading.Thread(target=run_single_render, args=(chat_id, uid, effect_id), daemon=True).start()
            return

        if data == "zip:set_title":
            answer_callback_query(cb_id)
            if uid in USER_ZIP_STATE:
                USER_ZIP_STATE[uid]["awaiting"] = "title"
                send_message(chat_id, "✏️ Отправьте новое <b>название набора</b> (до 64 символов):")
            return

        if data == "zip:set_emoji":
            answer_callback_query(cb_id)
            if uid in USER_ZIP_STATE:
                USER_ZIP_STATE[uid]["awaiting"] = "emoji"
                send_message(chat_id, "😀 Отправьте <b>один стандартный эмодзи</b>, который привяжется к стикерам:")
            return

        if data == "zip:add_more":
            answer_callback_query(cb_id)
            if uid in USER_ZIP_STATE:
                USER_ZIP_STATE[uid]["awaiting"] = "zip"
                send_message(chat_id, "📦 Отправьте следующий <b>.ZIP архив</b> (до 20 МБ), я добавлю его в конец очереди.")
            return

        if data == "zip:cancel":
            answer_callback_query(cb_id, "Очередь очищена")
            USER_ZIP_STATE.pop(uid, None)
            edit_message_text(chat_id, message_id, "❌ Сборка архива отменена.")
            return

        if data.startswith("zip:build:"):
            sticker_type = data.split(":", 2)[2]
            answer_callback_query(cb_id, "Запускаю сборку набора...")
            threading.Thread(target=process_zip_pack, args=(chat_id, uid, sticker_type), daemon=True).start()
            return

    if "message" not in upd:
        return

    msg = upd["message"]
    chat_id = msg["chat"]["id"]
    uid = msg["from"]["id"]
    text = (msg.get("text") or "").strip()

    if text.startswith("/start"):
        send_message(
            chat_id,
            "👋 Привет! Я превращаю картинки, стикеры, GIF, видеостикеры и Lottie JSON в векторные <b>.TGS</b> (512×512 до 64 КБ).\n\n"
            "• Отправь <b>картинку / стикер / GIF / JSON</b> — выберем эффект из 70 вариантов или сохраним исходную анимацию.\n"
            "• Отправь <b>.ZIP архив</b> с JSON/TGS — автоматически подгоню все файлы под 512×512 и соберу готовые наборы эмодзи или стикеров!",
        )
        return

    if uid in USER_ZIP_STATE and USER_ZIP_STATE[uid].get("awaiting") in ("title", "emoji") and text:
        mode = USER_ZIP_STATE[uid]["awaiting"]
        USER_ZIP_STATE[uid]["awaiting"] = None
        if mode == "title":
            USER_ZIP_STATE[uid]["title"] = text[:64]
        else:
            USER_ZIP_STATE[uid]["emoji"] = text[:4]
        st = USER_ZIP_STATE[uid]
        send_message(
            chat_id,
            f"✅ Обновлено! В очереди <b>{len(st['items'])}</b> файлов.\nНазвание: <b>{st['title']}</b> | Эмодзи: {st['emoji']}",
            reply_markup=build_zip_keyboard(st),
        )
        return

    file_id = None
    file_name = ""
    mime_type = ""
    is_sticker_video = False
    is_sticker_anim = False

    if "sticker" in msg:
        st = msg["sticker"]
        file_id = st["file_id"]
        is_sticker_video = bool(st.get("is_video"))
        is_sticker_anim = bool(st.get("is_animated"))
        file_name = "sticker.tgs" if is_sticker_anim else ("sticker.webm" if is_sticker_video else "sticker.webp")
    elif "animation" in msg:
        anim = msg["animation"]
        file_id = anim["file_id"]
        file_name = anim.get("file_name") or "anim.mp4"
        mime_type = anim.get("mime_type") or "video/mp4"
    elif "video" in msg:
        vid = msg["video"]
        file_id = vid["file_id"]
        file_name = vid.get("file_name") or "video.mp4"
        mime_type = vid.get("mime_type") or "video/mp4"
    elif "document" in msg:
        doc = msg["document"]
        fsize = doc.get("file_size", 0)
        if fsize > 20 * 1024 * 1024:
            send_message(chat_id, "⚠️ Файл больше 20 МБ — Telegram Bot API не разрешает скачивать такие файлы. Разбейте архив на части до 20 МБ.")
            return
        file_id = doc["file_id"]
        file_name = doc.get("file_name") or "file"
        mime_type = doc.get("mime_type") or ""
    elif "photo" in msg:
        ph = msg["photo"][-1]
        file_id = ph["file_id"]
        file_name = "photo.jpg"

    if not file_id:
        return

    wait_msg = send_message(chat_id, "⏳ Загружаю и анализирую файл...")
    wait_mid = wait_msg.get("result", {}).get("message_id")

    try:
        raw_bytes, tg_path = download_tg_file(file_id)
        low_name = (file_name or tg_path).lower()

        if low_name.endswith(".zip") or "zip" in mime_type:
            new_items = extract_zip_items(raw_bytes)
            if not new_items:
                raise RuntimeError("Внутри архива не найдено файлов .json или .tgs")
            if uid in USER_ZIP_STATE:
                USER_ZIP_STATE[uid]["items"].extend(new_items)
                USER_ZIP_STATE[uid]["awaiting"] = None
            else:
                base_name = os.path.splitext(os.path.basename(file_name))[0] or "Sticker Pack"
                USER_ZIP_STATE[uid] = {
                    "items": new_items,
                    "title": base_name[:64],
                    "emoji": "✨",
                    "awaiting": None,
                }
            st = USER_ZIP_STATE[uid]
            if wait_mid:
                tg_request("deleteMessage", {"chat_id": chat_id, "message_id": wait_mid})
            send_message(
                chat_id,
                f"📦 Загружено файлов в очередь: <b>{len(st['items'])}</b> шт.\n"
                f"Все файлы будут приведены к <b>512×512</b>.\n\n"
                f"Название: <b>{st['title']}</b> | Эмодзи: {st['emoji']}",
                reply_markup=build_zip_keyboard(st),
            )
            return

        if is_sticker_anim or low_name.endswith(".tgs") or low_name.endswith(".json") or "json" in mime_type:
            USER_IMAGES[uid] = ("lottie", raw_bytes)
            src_type = "lottie"
        elif is_sticker_video or low_name.endswith((".gif", ".mp4", ".webm", ".mov")) or mime_type.startswith("video/") or mime_type == "image/gif":
            is_vid = is_sticker_video or low_name.endswith((".mp4", ".webm", ".mov")) or mime_type.startswith("video/")
            frames, total_frames = extract_animation_frames(raw_bytes, is_video=is_vid)
            USER_IMAGES[uid] = ("gif_frames", frames, total_frames)
            src_type = "gif_frames"
        else:
            if low_name.endswith(".svg") or "svg" in mime_type:
                raw_bytes = rasterize_svg_if_needed(raw_bytes)
            USER_IMAGES[uid] = ("image", raw_bytes)
            src_type = "image"

        if wait_mid:
            tg_request("deleteMessage", {"chat_id": chat_id, "message_id": wait_mid})

        send_message(
            chat_id,
            "✅ Файл готов к векторизации! Выберите действие:",
            reply_markup=build_effect_keyboard(src_type, expanded=False),
        )
    except Exception as e:
        traceback.print_exc()
        err_txt = f"❌ Ошибка при чтении файла: {e}"
        if wait_mid:
            edit_message_text(chat_id, wait_mid, err_txt)
        else:
            send_message(chat_id, err_txt)


def main():
    if not BOT_TOKEN:
        print("ERROR: BOT_TOKEN is not set!")
        sys.exit(1)

    start_health_server()
    threading.Thread(target=_keep_alive_loop, daemon=True).start()

    me = tg_request("getMe")
    if me.get("ok"):
        print(f"Authorized as @{me['result'].get('username')}")
    else:
        print(f"Failed to authorize: {me}")

    tg_request("deleteWebhook", {"drop_pending_updates": False})
    print("Starting bot polling...")

    offset = 0
    while True:
        try:
            res = tg_request("getUpdates", {"offset": offset, "timeout": 25}, timeout=35)
            if not res.get("ok"):
                if res.get("error_code") == 409:
                    time.sleep(4)
                else:
                    time.sleep(2)
                continue
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                try:
                    handle_update(upd)
                except Exception as e:
                    print(f"Update handler error: {e}")
                    traceback.print_exc()
        except Exception as e:
            print(f"Polling loop error: {e}")
            time.sleep(3)


if __name__ == "__main__":
    main()
