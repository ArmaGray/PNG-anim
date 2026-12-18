import os
import sys
import json
import time
import math
import zipfile
import io
import re
import gzip
import traceback
import threading
import urllib.request
import urllib.parse
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from vectorizer import (
    rasterize_svg_if_needed,
    extract_animation_frames,
    generate_tgs,
)
from effects import STANDARD_EFFECTS, EMOTION_EFFECTS, ALL_EFFECTS

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"
FILE_BASE = f"https://api.telegram.org/file/bot{BOT_TOKEN}"

USER_IMAGES = {}
USER_MENU_STATE = {}
USER_ZIP_QUEUES = {}
USER_INPUT_STATE = {}
RENDER_SEMAPHORE = threading.Semaphore(1)
LAST_ACTIVITY_TS = time.time()


def touch_activity():
    global LAST_ACTIVITY_TS
    LAST_ACTIVITY_TS = time.time()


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
        return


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
        if time.time() - LAST_ACTIVITY_TS < 900:
            try:
                urllib.request.urlopen(ext_url, timeout=10).read()
            except Exception:
                pass


def _to_bytes(val):
    if isinstance(val, bytes):
        return val
    if isinstance(val, bytearray):
        return bytes(val)
    if isinstance(val, str):
        return val.encode("utf-8")
    if isinstance(val, (tuple, list)):
        for item in val:
            if isinstance(item, (bytes, bytearray)):
                return bytes(item)
    raise TypeError(f"Unsupported payload type for multipart: {type(val)}")


def tg_request(method, params=None, files=None, timeout=60):
    url = f"{API_BASE}/{method}"
    if not files:
        data = urllib.parse.urlencode(params or {}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
    else:
        boundary = f"----WebKitFormBoundary{int(time.time() * 1000)}"
        body = bytearray()
        for k, v in (params or {}).items():
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
        for field_name, file_info in files.items():
            filename = "sticker.tgs"
            mime = "application/x-tgsticker"
            raw_data = b""
            if isinstance(file_info, (tuple, list)):
                if len(file_info) == 3:
                    filename, raw_data, mime = str(file_info[0]), file_info[1], str(file_info[2])
                elif len(file_info) == 2:
                    a, b = file_info[0], file_info[1]
                    if isinstance(a, (bytes, bytearray)):
                        raw_data, mime = a, str(b)
                    elif isinstance(b, (bytes, bytearray)):
                        filename, raw_data = str(a), b
                elif len(file_info) == 1:
                    raw_data = file_info[0]
            else:
                raw_data = file_info

            raw_bytes = _to_bytes(raw_data)
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8")
            )
            body.extend(f"Content-Type: {mime}\r\n\r\n".encode("utf-8"))
            body.extend(raw_bytes)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode("utf-8"))
        req = urllib.request.Request(url, data=bytes(body), method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="replace")
        print(f"HTTP {e.code} on {method}: {err_text}")
        try:
            return json.loads(err_text)
        except Exception:
            return {"ok": False, "description": err_text}
    except Exception as e:
        print(f"Request error on {method}: {e}")
        return {"ok": False, "description": str(e)}


def download_tg_file(file_id):
    info = tg_request("getFile", {"file_id": file_id})
    if not info.get("ok"):
        desc = info.get("description", "getFile failed")
        if "file is too big" in desc.lower():
            raise RuntimeError("Файл превышает лимит Telegram Bot API (20 МБ). Разбейте архив на части до 20 МБ.")
        raise RuntimeError(desc)
    file_path = info["result"]["file_path"]
    dl_url = f"{FILE_BASE}/{file_path}"
    with urllib.request.urlopen(dl_url, timeout=60) as resp:
        return resp.read(), file_path


def send_message(chat_id, text, reply_markup=None, parse_mode="HTML"):
    params = {"chat_id": chat_id, "text": text, "parse_mode": parse_mode}
    if reply_markup:
        params["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
    return tg_request("sendMessage", params)


def edit_message(chat_id, message_id, text, reply_markup=None, parse_mode="HTML"):
    params = {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "parse_mode": parse_mode,
    }
    if reply_markup:
        params["reply_markup"] = json.dumps(reply_markup, ensure_ascii=False)
    return tg_request("editMessageText", params)


def build_effect_keyboard(uid, is_animated_src=False):
    st = USER_MENU_STATE.get(uid, {"expanded": False, "tab": "std", "page": 0})
    expanded = st.get("expanded", False)
    tab = st.get("tab", "std")
    page = st.get("page", 0)

    base_label = "🎞 Исходная анимация (вектор .TGS)" if is_animated_src else "⚪️ Без анимации (вектор .TGS)"
    rows = [[{"text": base_label, "callback_data": "eff:none"}]]

    if not expanded:
        rows.append([{"text": "🎬 Выбрать анимацию (70 эффектов) ▾", "callback_data": "menu:expand"}])
        return {"inline_keyboard": rows}

    rows.append([
        {
            "text": ("• 🔵 Обычные (50) •" if tab == "std" else "🔵 Обычные (50)"),
            "callback_data": "menu:tab:std",
        },
        {
            "text": ("• 🩷 Эмоции (20) •" if tab == "emo" else "🩷 Эмоции (20)"),
            "callback_data": "menu:tab:emo",
        },
    ])

    items = STANDARD_EFFECTS if tab == "std" else EMOTION_EFFECTS
    per_page = 10
    total_pages = max(1, math.ceil(len(items) / per_page))
    page = max(0, min(page, total_pages - 1))
    st["page"] = page
    USER_MENU_STATE[uid] = st

    chunk = items[page * per_page : (page + 1) * per_page]
    for i in range(0, len(chunk), 2):
        row = [{"text": chunk[i][1], "callback_data": f"eff:{chunk[i][0]}"}]
        if i + 1 < len(chunk):
            row.append({"text": chunk[i + 1][1], "callback_data": f"eff:{chunk[i + 1][0]}"})
        rows.append(row)

    nav_row = []
    if total_pages > 1:
        prev_p = (page - 1) % total_pages
        next_p = (page + 1) % total_pages
        nav_row.append({"text": "⬅️", "callback_data": f"menu:page:{prev_p}"})
        nav_row.append({"text": f"{page + 1}/{total_pages}", "callback_data": "menu:noop"})
        nav_row.append({"text": "➡️", "callback_data": f"menu:page:{next_p}"})
    if nav_row:
        rows.append(nav_row)

    rows.append([{"text": "🔼 Свернуть анимации", "callback_data": "menu:collapse"}])
    return {"inline_keyboard": rows}


def build_zip_keyboard(uid):
    q = USER_ZIP_QUEUES.get(uid)
    if not q:
        return None
    title = q.get("title", "MyPack")
    emoji = q.get("emoji", "✨")
    return {
        "inline_keyboard": [
            [{"text": "😀 Собрать набор эмодзи (512×512, до 200 шт.)", "callback_data": "zip:build:custom_emoji"}],
            [{"text": "🎨 Собрать набор стикеров (512×512, до 50 шт.)", "callback_data": "zip:build:regular"}],
            [{"text": "➕ Добавить ещё архив в очередь", "callback_data": "zip:add_more"}],
            [
                {"text": f"✏️ Название: {title[:18]}", "callback_data": "zip:set_title"},
                {"text": f"😀 Эмодзи: {emoji}", "callback_data": "zip:set_emoji"},
            ],
            [{"text": "🗑 Очистить очередь", "callback_data": "zip:clear"}],
        ]
    }


def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def sanitize_pack_title(raw_title):
    clean = re.sub(r"[^a-zA-Zа-яА-ЯёЁ0-9 _\-()\[\]]+", "", raw_title).strip()
    return (clean or "StickerPack")[:60]


def run_single_render(chat_id, uid, effect_id, status_msg_id=None):
    src = USER_IMAGES.get(uid)
    if not src:
        send_message(chat_id, "⚠️ Сначала отправьте картинку, стикер, GIF или JSON.")
        return

    eff_label = ALL_EFFECTS.get(effect_id, ("std", effect_id))[1]
    if status_msg_id:
        edit_message(chat_id, status_msg_id, f"⏳ Собираю <b>.TGS</b> ({eff_label})...")
    else:
        r = send_message(chat_id, f"⏳ Собираю <b>.TGS</b> ({eff_label})...")
        status_msg_id = r.get("result", {}).get("message_id")

    with RENDER_SEMAPHORE:
        try:
            t0 = time.time()
            res_gen = generate_tgs(src, effect_id)
            if isinstance(res_gen, tuple) and len(res_gen) == 2:
                tgs_bytes, stats = res_gen
            else:
                tgs_bytes, stats = _to_bytes(res_gen), ""
            kb = len(tgs_bytes) / 1024.0
            dt = time.time() - t0
            print(f"Rendered uid={uid} eff={effect_id} size={kb:.1f}KB in {dt:.2f}s ({stats})")

            if len(tgs_bytes) > 64 * 1024:
                msg = f"⚠️ Размер файла получился <b>{kb:.1f} КБ</b> (лимит Telegram — 64 КБ). Попробуйте другой эффект."
                if status_msg_id:
                    edit_message(chat_id, status_msg_id, msg)
                else:
                    send_message(chat_id, msg)
                return

            res = tg_request(
                "sendSticker",
                params={"chat_id": chat_id},
                files={"sticker": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
            )
            if not res.get("ok"):
                err = res.get("description", "Ошибка отправки стикера")
                if status_msg_id:
                    edit_message(chat_id, status_msg_id, f"❌ Ошибка Telegram: {err}")
                else:
                    send_message(chat_id, f"❌ Ошибка Telegram: {err}")
                return

            if status_msg_id:
                tg_request("deleteMessage", {"chat_id": chat_id, "message_id": status_msg_id})

            is_anim = src[0] in ("lottie", "gif_frames")
            send_message(
                chat_id,
                f"✅ Готово! Вес: <b>{kb:.1f} КБ</b> ({dt:.1f} сек).\nМожете выбрать другой эффект:",
                reply_markup=build_effect_keyboard(uid, is_animated_src=is_anim),
            )
        except Exception as e:
            traceback.print_exc()
            if status_msg_id:
                edit_message(chat_id, status_msg_id, f"❌ Ошибка генерации: {e}")
            else:
                send_message(chat_id, f"❌ Ошибка генерации: {e}")


def process_zip_pack(chat_id, uid, sticker_type, status_msg_id):
    q = USER_ZIP_QUEUES.get(uid)
    if not q or not q.get("items"):
        edit_message(chat_id, status_msg_id, "⚠️ Очередь архива пуста.")
        return

    items = q["items"]
    base_title = q.get("title", "MyPack")
    emoji = q.get("emoji", "✨")
    me = tg_request("getMe")
    bot_username = me.get("result", {}).get("username", "bot")

    limit = 200 if sticker_type == "custom_emoji" else 50
    total_items = len(items)
    num_packs = (total_items + limit - 1) // limit
    created_links = []

    with RENDER_SEMAPHORE:
        for p_idx in range(num_packs):
            chunk = items[p_idx * limit : (p_idx + 1) * limit]
            pack_title = f"{base_title} ({p_idx + 1}/{num_packs})" if num_packs > 1 else base_title
            pack_name = f"p_{uid}_{int(time.time())}_{p_idx + 1}_by_{bot_username}"

            edit_message(
                chat_id,
                status_msg_id,
                f"⏳ Собираю набор <b>{p_idx + 1}/{num_packs}</b> ({len(chunk)} шт.)...",
            )

            pack_created = False
            added_cnt = 0

            for idx_in_chunk, (fname, raw_bytes) in enumerate(chunk):
                try:
                    if fname.lower().endswith(".tgs") or raw_bytes[:2] == b"\x1f\x8b":
                        raw_json = gzip.decompress(raw_bytes).decode("utf-8")
                    else:
                        raw_json = raw_bytes.decode("utf-8")
                    lottie_obj = json.loads(raw_json)
                    res_gen = generate_tgs(("lottie", lottie_obj), "none")
                    tgs_bytes = res_gen[0] if isinstance(res_gen, tuple) else _to_bytes(res_gen)
                except Exception as e:
                    print(f"Skip {fname}: {e}")
                    continue

                if len(tgs_bytes) > 64 * 1024:
                    print(f"Skip {fname}: too big ({len(tgs_bytes)} bytes)")
                    continue

                sticker_meta = json.dumps({
                    "sticker": "attach://sticker_file",
                    "format": "animated",
                    "emoji_list": [emoji],
                }, ensure_ascii=False)

                if not pack_created:
                    res = tg_request(
                        "createNewStickerSet",
                        params={
                            "user_id": uid,
                            "name": pack_name,
                            "title": pack_title,
                            "sticker_type": sticker_type,
                            "stickers": json.dumps([json.loads(sticker_meta)], ensure_ascii=False),
                        },
                        files={"sticker_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
                    )
                    if res.get("ok"):
                        pack_created = True
                        added_cnt += 1
                    else:
                        print(f"createNewStickerSet failed: {res}")
                        break
                else:
                    res = tg_request(
                        "addStickerToSet",
                        params={
                            "user_id": uid,
                            "name": pack_name,
                            "sticker": sticker_meta,
                        },
                        files={"sticker_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
                    )
                    if res.get("ok"):
                        added_cnt += 1
                    else:
                        print(f"addStickerToSet failed on {fname}: {res}")

                if (idx_in_chunk + 1) % 15 == 0:
                    edit_message(
                        chat_id,
                        status_msg_id,
                        f"⏳ Набор <b>{p_idx + 1}/{num_packs}</b>: загружено {added_cnt}/{len(chunk)}...",
                    )
                time.sleep(0.6)

            if pack_created:
                prefix = "addemoji" if sticker_type == "custom_emoji" else "addstickers"
                created_links.append(f"• <a href='https://t.me/{prefix}/{pack_name}'>{pack_title}</a> ({added_cnt} шт.)")

    USER_ZIP_QUEUES.pop(uid, None)
    if created_links:
        links_text = "\n".join(created_links)
        edit_message(
            chat_id,
            status_msg_id,
            f"✅ <b>Готово! Наборы созданы:</b>\n\n{links_text}",
        )
    else:
        edit_message(
            chat_id,
            status_msg_id,
            "❌ Не удалось создать набор. Проверьте, что внутри архива лежат корректные Lottie JSON / .TGS файлы весом до 64 КБ.",
        )


def handle_zip_upload(chat_id, uid, raw_bytes, orig_filename):
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except Exception:
        send_message(chat_id, "❌ Не удалось открыть ZIP-архив. Убедитесь, что файл не повреждён.")
        return

    found = []
    for name in sorted(zf.namelist(), key=natural_sort_key):
        if name.endswith("/") or "__MACOSX" in name or os.path.basename(name).startswith("."):
            continue
        low = name.lower()
        if low.endswith(".json") or low.endswith(".tgs"):
            found.append((os.path.basename(name), zf.read(name)))

    if not found:
        send_message(chat_id, "⚠️ Внутри ZIP-архива не найдено ни одного файла <code>.json</code> или <code>.tgs</code>.")
        return

    q = USER_ZIP_QUEUES.get(uid)
    if q and q.get("append_mode"):
        q["items"].extend(found)
        q["append_mode"] = False
    else:
        base_name = sanitize_pack_title(os.path.splitext(orig_filename)[0])
        q = {
            "items": found,
            "title": base_name,
            "emoji": "✨",
            "append_mode": False,
        }
    USER_ZIP_QUEUES[uid] = q

    total = len(q["items"])
    send_message(
        chat_id,
        f"📦 В очереди файлов: <b>{total} шт.</b>\n"
        f"Все файлы будут автоматически подогнаны под <b>512×512</b>.\n"
        f"Выберите действие:",
        reply_markup=build_zip_keyboard(uid),
    )


def handle_media_message(msg):
    chat_id = msg["chat"]["id"]
    uid = msg["from"]["id"]
    touch_activity()

    file_id = None
    orig_name = "file"
    is_video = False
    is_lottie_file = False
    is_zip = False

    if "sticker" in msg:
        st = msg["sticker"]
        file_id = st["file_id"]
        if st.get("is_animated"):
            is_lottie_file = True
            orig_name = "sticker.tgs"
        elif st.get("is_video"):
            is_video = True
            orig_name = "sticker.webm"
        else:
            orig_name = "sticker.webp"
    elif "animation" in msg:
        anim = msg["animation"]
        file_id = anim["file_id"]
        orig_name = anim.get("file_name") or "animation.mp4"
        is_video = True
    elif "video" in msg:
        vid = msg["video"]
        file_id = vid["file_id"]
        orig_name = vid.get("file_name") or "video.mp4"
        is_video = True
    elif "photo" in msg:
        ph = msg["photo"][-1]
        file_id = ph["file_id"]
        orig_name = "photo.jpg"
    elif "document" in msg:
        doc = msg["document"]
        file_id = doc["file_id"]
        orig_name = doc.get("file_name") or "document"
        low = orig_name.lower()
        if low.endswith(".zip"):
            is_zip = True
        elif low.endswith(".tgs") or low.endswith(".json"):
            is_lottie_file = True
        elif low.endswith((".mp4", ".webm", ".mov", ".gif")):
            is_video = low.endswith((".mp4", ".webm", ".mov"))

    if not file_id:
        return

    status = send_message(chat_id, "⏳ Загружаю и анализирую файл...")
    status_id = status.get("result", {}).get("message_id")

    try:
        raw_bytes, dl_path = download_tg_file(file_id)
        if is_zip:
            if status_id:
                tg_request("deleteMessage", {"chat_id": chat_id, "message_id": status_id})
            handle_zip_upload(chat_id, uid, raw_bytes, orig_name)
            return

        if is_lottie_file or orig_name.lower().endswith((".tgs", ".json")):
            if orig_name.lower().endswith(".tgs") or raw_bytes[:2] == b"\x1f\x8b":
                raw_json = gzip.decompress(raw_bytes).decode("utf-8")
            else:
                raw_json = raw_bytes.decode("utf-8")
            lottie_obj = json.loads(raw_json)
            USER_IMAGES[uid] = ("lottie", lottie_obj)
            is_anim = True
        elif is_video or orig_name.lower().endswith((".gif", ".mp4", ".webm", ".mov")) or dl_path.lower().endswith((".gif", ".mp4", ".webm")):
            is_vid_flag = is_video or orig_name.lower().endswith((".mp4", ".webm", ".mov")) or dl_path.lower().endswith((".mp4", ".webm"))
            frames, total_frames = extract_animation_frames(raw_bytes, is_video=is_vid_flag)
            USER_IMAGES[uid] = ("gif_frames", frames, total_frames)
            is_anim = True
        else:
            img_bytes = rasterize_svg_if_needed(raw_bytes)
            USER_IMAGES[uid] = ("image", img_bytes)
            is_anim = False

        USER_MENU_STATE[uid] = {"expanded": False, "tab": "std", "page": 0}
        text = "✅ Файл готов! Выберите режим конвертации в <b>.TGS</b>:"
        kb = build_effect_keyboard(uid, is_animated_src=is_anim)
        if status_id:
            edit_message(chat_id, status_id, text, reply_markup=kb)
        else:
            send_message(chat_id, text, reply_markup=kb)
    except Exception as e:
        traceback.print_exc()
        err_text = f"❌ Ошибка при чтении файла: {e}"
        if status_id:
            edit_message(chat_id, status_msg_id if False else status_id, err_text)
        else:
            send_message(chat_id, err_text)


def handle_text_message(msg):
    chat_id = msg["chat"]["id"]
    uid = msg["from"]["id"]
    text = (msg.get("text") or "").strip()
    touch_activity()

    inp = USER_INPUT_STATE.get(uid)
    if inp and not text.startswith("/"):
        USER_INPUT_STATE.pop(uid, None)
        q = USER_ZIP_QUEUES.get(uid)
        if q:
            if inp == "title":
                q["title"] = sanitize_pack_title(text)
            elif inp == "emoji":
                q["emoji"] = text.split()[0][:4] if text else "✨"
            send_message(
                chat_id,
                f"✅ Обновлено! Название: <b>{q['title']}</b>, эмодзи: {q['emoji']}",
                reply_markup=build_zip_keyboard(uid),
            )
            return

    if text.startswith("/start") or text.startswith("/help"):
        send_message(
            chat_id,
            "👋 Отправьте мне <b>картинку</b> (PNG, JPG, WEBP, SVG), <b>стикер</b>, <b>GIF / MP4</b> или <b>Lottie JSON</b> — "
            "я превращу его в векторный <b>.TGS</b> стикер (512×512, до 64 КБ).\n\n"
            "📦 Также можно отправить <b>.ZIP архив</b> с JSON/TGS файлами — я автоматически подгоню их под 512×512 и соберу в готовый набор эмодзи или стикеров!",
        )


def handle_callback(cb):
    cb_id = cb["id"]
    uid = cb["from"]["id"]
    msg = cb.get("message") or {}
    chat_id = msg.get("chat", {}).get("id")
    message_id = msg.get("message_id")
    data = cb.get("data") or ""
    touch_activity()

    tg_request("answerCallbackQuery", {"callback_query_id": cb_id})
    if not chat_id or not message_id:
        return

    if data == "menu:noop":
        return

    if data.startswith("menu:"):
        src = USER_IMAGES.get(uid)
        is_anim = bool(src and src[0] in ("lottie", "gif_frames"))
        st = USER_MENU_STATE.get(uid, {"expanded": False, "tab": "std", "page": 0})
        if data == "menu:expand":
            st["expanded"] = True
        elif data == "menu:collapse":
            st["expanded"] = False
        elif data.startswith("menu:tab:"):
            st["tab"] = data.split(":")[-1]
            st["page"] = 0
            st["expanded"] = True
        elif data.startswith("menu:page:"):
            st["page"] = int(data.split(":")[-1])
            st["expanded"] = True
        USER_MENU_STATE[uid] = st
        edit_message(
            chat_id,
            message_id,
            "Выберите эффект анимации для <b>.TGS</b>:",
            reply_markup=build_effect_keyboard(uid, is_animated_src=is_anim),
        )
        return

    if data.startswith("eff:"):
        effect_id = data.split(":", 1)[1]
        threading.Thread(
            target=run_single_render,
            args=(chat_id, uid, effect_id, message_id),
            daemon=True,
        ).start()
        return

    if data.startswith("zip:"):
        action = data.split(":", 1)[1]
        if action == "clear":
            USER_ZIP_QUEUES.pop(uid, None)
            edit_message(chat_id, message_id, "🗑 Очередь архивов очищена.")
        elif action == "add_more":
            q = USER_ZIP_QUEUES.get(uid)
            if q:
                q["append_mode"] = True
            edit_message(chat_id, message_id, "📥 Отправьте следующий <b>.ZIP архив</b> (до 20 МБ), я добавлю его файлы в конец очереди.")
        elif action == "set_title":
            USER_INPUT_STATE[uid] = "title"
            send_message(chat_id, "✏️ Отправьте сообщением новое <b>название набора</b>:")
        elif action == "set_emoji":
            USER_INPUT_STATE[uid] = "emoji"
            send_message(chat_id, "😀 Отправьте один стандартный <b>эмодзи</b>, который привяжется к элементам набора:")
        elif action.startswith("build:"):
            stype = action.split(":", 1)[1]
            threading.Thread(
                target=process_zip_pack,
                args=(chat_id, uid, stype, message_id),
                daemon=True,
            ).start()


def handle_update(upd):
    try:
        if "callback_query" in upd:
            handle_callback(upd["callback_query"])
        elif "message" in upd:
            msg = upd["message"]
            if any(k in msg for k in ("sticker", "animation", "video", "photo", "document")):
                threading.Thread(target=handle_media_message, args=(msg,), daemon=True).start()
            elif "text" in msg:
                handle_text_message(msg)
    except Exception as e:
        traceback.print_exc()
        print(f"Update handler error: {e}")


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
        print(f"getMe failed: {me}")

    print("Starting bot polling...")
    offset = 0
    while True:
        try:
            res = tg_request(
                "getUpdates",
                params={"offset": offset, "timeout": 25},
                timeout=35,
            )
            if not res.get("ok"):
                desc = str(res.get("description", ""))
                if "Conflict" in desc:
                    time.sleep(5)
                else:
                    time.sleep(2)
                continue
            for upd in res.get("result", []):
                offset = max(offset, upd["update_id"] + 1)
                handle_update(upd)
        except Exception as e:
            print(f"Polling loop error: {e}")
            time.sleep(3)


if __name__ == "__main__":
    main()
