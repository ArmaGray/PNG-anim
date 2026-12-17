import io
import json
import os
import re
import sys
import time
import gzip
import zipfile
import threading
import traceback
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from PIL import Image

from effects import STANDARD_EFFECTS, EMOTION_EFFECTS, ALL_EFFECTS
from vectorizer import (
    rasterize_svg_if_needed,
    extract_animation_frames,
    generate_tgs,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
ALLOWED_RAW = os.environ.get("ALLOWED_USERS", "").strip()
ALLOWED_USERS = {int(x.strip()) for x in ALLOWED_RAW.split(",") if x.strip().isdigit()}

API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"
FILE_BASE = f"https://api.telegram.org/file/bot{BOT_TOKEN}"

USER_IMAGES = {}
USER_ZIPS = {}
USER_STATES = {}
RENDER_SEMAPHORE = threading.Semaphore(1)
BOT_USERNAME = ""


def log(msg):
    print(msg, flush=True)


def is_allowed(user_id):
    return True if not ALLOWED_USERS else (user_id in ALLOWED_USERS)


def natural_sort_key(text):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", text)]


def sanitize_pack_slug(text):
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", text)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "p_" + cleaned
    return cleaned[:32]


def tg_request(method, data=None, files=None, timeout=45):
    url = f"{API_BASE}/{method}"
    if files:
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        body = bytearray()
        if data:
            for k, v in data.items():
                body.extend(f"--{boundary}\r\n".encode("utf-8"))
                body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8"))
        for field_name, (filename, content, mime) in files.items():
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            )
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode("utf-8"))
        req = urllib.request.Request(url, data=bytes(body), method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    elif data is not None:
        payload = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")
    else:
        req = urllib.request.Request(url, method="GET")

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        log(f"HTTP {e.code} on {method}: {err_body}")
        try:
            return json.loads(err_body)
        except Exception:
            return {"ok": False, "description": err_body}
    except Exception as e:
        log(f"Request error on {method}: {e}")
        return {"ok": False, "description": str(e)}


def download_tg_file(file_id):
    info = tg_request("getFile", {"file_id": file_id})
    if not info or not info.get("ok"):
        desc = (info or {}).get("description", "getFile failed")
        raise RuntimeError(desc)
    file_path = info["result"]["file_path"]
    url = f"{FILE_BASE}/{file_path}"
    with urllib.request.urlopen(url, timeout=45) as resp:
        return resp.read(), file_path


def build_keyboard(cat="std", page=0, is_animated_src=False, expanded=False):
    static_btn_text = "🎞 Исходная анимация (вектор .TGS)" if is_animated_src else "⚪️ Без анимации (только вектор)"
    if not expanded:
        return {
            "inline_keyboard": [
                [{"text": static_btn_text, "callback_data": "eff:none"}],
                [{"text": f"🎬 Выбрать анимацию ({len(ALL_EFFECTS)} эффектов) ▾", "callback_data": "expand:std:0"}]
            ]
        }

    effects_list = EMOTION_EFFECTS if cat == "emo" else STANDARD_EFFECTS
    badge = "🩷" if cat == "emo" else "🔵"
    per_page = 10
    total_pages = (len(effects_list) + per_page - 1) // per_page
    page = max(0, min(page, total_pages - 1))
    chunk = effects_list[page * per_page:(page + 1) * per_page]

    rows = [
        [{"text": static_btn_text, "callback_data": "eff:none"}],
        [
            {"text": f"🔵 Обычные ({len(STANDARD_EFFECTS)})" + (" •" if cat == "std" else ""), "callback_data": "cat:std:0"},
            {"text": f"🩷 Эмоции ({len(EMOTION_EFFECTS)})" + (" •" if cat == "emo" else ""), "callback_data": "cat:emo:0"},
        ]
    ]
    for i in range(0, len(chunk), 2):
        rows.append([{"text": f"{badge} {lbl}", "callback_data": f"eff:{eid}"} for eid, lbl in chunk[i:i + 2]])

    nav = []
    if page > 0:
        nav.append({"text": "◀️ Назад", "callback_data": f"cat:{cat}:{page - 1}"})
    nav.append({"text": f"{badge} {page + 1}/{total_pages}", "callback_data": "noop"})
    if page < total_pages - 1:
        nav.append({"text": "Вперёд ▶️", "callback_data": f"cat:{cat}:{page + 1}"})
    rows.append(nav)
    rows.append([{"text": "🔼 Свернуть анимации", "callback_data": "collapse"}])
    return {"inline_keyboard": rows}


def get_menu_text(cat="std", extra_note="", is_animated_src=False, expanded=False):
    if extra_note:
        head = (
            f"✅ {extra_note}\nНажмите кнопку ниже для мгновенной конвертации или откройте список из {len(ALL_EFFECTS)} эффектов:"
            if not expanded else
            f"✅ {extra_note}\nВыберите анимацию или сохранение без изменений:"
        )
    else:
        head = "✅ Файл готов! Выберите режим конвертации:"

    if not expanded:
        return head

    return (
        f"{head}\n\n"
        f"🔵 Обычные эффекты — {len(STANDARD_EFFECTS)} шт." + (" (активно)" if cat == "std" else "") + "\n"
        f"🩷 Эмоции — {len(EMOTION_EFFECTS)} шт." + (" (активно)" if cat == "emo" else "")
    )


def build_zip_keyboard(uid):
    zdata = USER_ZIPS.get(uid)
    if not zdata:
        return {"inline_keyboard": []}
    count = len(zdata["items"])
    title = zdata["title"]
    emoji = zdata["emoji"]
    return {
        "inline_keyboard": [
            [{"text": f"😀 Собрать набор эмодзи (512×512, {count} шт.)", "callback_data": "zipbuild:custom_emoji"}],
            [{"text": f"🎨 Собрать набор стикеров (512×512, {count} шт.)", "callback_data": "zipbuild:regular"}],
            [
                {"text": f"✏️ Название: {title[:16]}", "callback_data": "zipcfg:title"},
                {"text": f"😀 Эмодзи: {emoji}", "callback_data": "zipcfg:emoji"},
            ],
            [{"text": "➕ Добавить ещё архив в очередь", "callback_data": "zipcfg:append"}],
        ]
    }


def get_zip_menu_text(uid):
    zdata = USER_ZIPS.get(uid)
    if not zdata:
        return "❌ Данные архива не найдены. Отправьте .zip файл заново."
    count = len(zdata["items"])
    emoji_packs = max(1, (count + 199) // 200)
    sticker_packs = max(1, (count + 49) // 50)
    return (
        f"📦 В очереди файлов: {count} шт. (JSON/TGS)\n"
        f"📝 Название набора: {zdata['title']}\n"
        f"😀 Базовый эмодзи: {zdata['emoji']}\n\n"
        f"• Как эмодзи (512×512): получится {emoji_packs} пак(а) по 200 шт.\n"
        f"• Как стикеры (512×512): получится {sticker_packs} пак(а) по 50 шт."
    )


def parse_zip_archive(raw_bytes):
    items = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = [
            n for n in zf.namelist()
            if not n.endswith("/")
            and "__MACOSX" not in n
            and not os.path.basename(n).startswith(".")
            and n.lower().endswith((".json", ".tgs"))
        ]
        names.sort(key=natural_sort_key)
        for n in names:
            data = zf.read(n)
            if not data:
                continue
            if n.lower().endswith(".tgs"):
                try:
                    raw_json = gzip.decompress(data).decode("utf-8")
                except Exception:
                    raw_json = data.decode("utf-8", errors="ignore")
            else:
                raw_json = data.decode("utf-8", errors="ignore")
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and "layers" in parsed:
                items.append((os.path.basename(n), parsed))
    return items


def process_zip_pack(chat_id, uid, status_msg_id, sticker_type):
    zdata = USER_ZIPS.get(uid)
    if not zdata or not zdata["items"]:
        tg_request("editMessageText", {
            "chat_id": chat_id,
            "message_id": status_msg_id,
            "text": "⚠️ Очередь файлов пуста. Отправьте .zip архив заново."
        })
        return

    items = list(zdata["items"])
    base_title = zdata["title"]
    base_emoji = zdata["emoji"]
    limit = 200 if sticker_type == "custom_emoji" else 50
    total_items = len(items)
    num_packs = (total_items + limit - 1) // limit
    bot_user = BOT_USERNAME
    if not bot_user:
        me = tg_request("getMe")
        if me and me.get("ok"):
            bot_user = me["result"]["username"]

    created_links = []
    skipped = 0

    for p_idx in range(num_packs):
        chunk = items[p_idx * limit:(p_idx + 1) * limit]
        pack_title = base_title if num_packs == 1 else f"{base_title} ({p_idx + 1}/{num_packs})"
        pack_title = pack_title[:64]
        slug_base = sanitize_pack_slug(base_title)
        short_name = f"{slug_base}_{uid}_{int(time.time())}_{p_idx + 1}_by_{bot_user}"

        pack_created = False
        for item_i, (fname, lottie_obj) in enumerate(chunk):
            if item_i % 10 == 0:
                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": status_msg_id,
                    "text": (
                        f"⏳ Собираю набор {p_idx + 1}/{num_packs}...\n"
                        f"Обработано: {p_idx * limit + item_i} из {total_items}"
                    )
                })

            try:
                tgs_bytes = generate_tgs(("lottie", lottie_obj), "none")
                if len(tgs_bytes) > 64 * 1024:
                    skipped += 1
                    log(f"Skipped {fname}: {len(tgs_bytes)} bytes > 64KB")
                    continue
            except Exception as e:
                skipped += 1
                log(f"Error converting {fname}: {e}")
                continue

            sticker_meta = json.dumps({
                "sticker": "attach://sticker_file",
                "emoji_list": [base_emoji],
                "format": "animated"
            })
            files = {"sticker_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")}

            if not pack_created:
                res = tg_request(
                    "createNewStickerSet",
                    data={
                        "user_id": str(uid),
                        "name": short_name,
                        "title": pack_title,
                        "sticker_type": sticker_type,
                        "stickers": f"[{sticker_meta}]"
                    },
                    files=files,
                    timeout=60
                )
                if res and res.get("ok"):
                    pack_created = True
                    prefix = "addemoji" if sticker_type == "custom_emoji" else "addstickers"
                    created_links.append(f"• {pack_title}: https://t.me/{prefix}/{short_name}")
                else:
                    err_desc = (res or {}).get("description", "Unknown error")
                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": status_msg_id,
                        "text": f"❌ Ошибка при создании набора: {err_desc}"
                    })
                    return
            else:
                res = tg_request(
                    "addStickerToSet",
                    data={
                        "user_id": str(uid),
                        "name": short_name,
                        "sticker": sticker_meta
                    },
                    files=files,
                    timeout=60
                )
                if not res or not res.get("ok"):
                    skipped += 1
                    log(f"addStickerToSet failed for {fname}: {res}")

            time.sleep(1.1)

    summary = "✅ Готово! Ваши наборы собраны (512×512):\n\n" + "\n".join(created_links)
    if skipped:
        summary += f"\n\n⚠️ Пропущено файлов (тяжелее 64 КБ или ошибка): {skipped}"
    tg_request("editMessageText", {
        "chat_id": chat_id,
        "message_id": status_msg_id,
        "text": summary
    })


def handle_update(upd):
    try:
        if "message" in upd:
            msg = upd["message"]
            chat_id = msg["chat"]["id"]
            uid = msg["from"]["id"]
            if not is_allowed(uid):
                return

            text = (msg.get("text") or "").strip()

            if uid in USER_STATES and text and not text.startswith("/"):
                mode = USER_STATES.pop(uid)
                if uid in USER_ZIPS:
                    if mode == "title":
                        USER_ZIPS[uid]["title"] = text[:64]
                    elif mode == "emoji":
                        USER_ZIPS[uid]["emoji"] = text.split()[0][:4]
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": get_zip_menu_text(uid),
                        "reply_markup": build_zip_keyboard(uid)
                    })
                    return

            if text.startswith("/start") or text.startswith("/help"):
                tg_request("sendMessage", {
                    "chat_id": chat_id,
                    "text": (
                        "👋 Отправьте фото, PNG, WEBP, GIF, MP4, стикер или Lottie JSON — "
                        "я превращу его в готовый анимированный .TGS стикер (512×512).\n\n"
                        "📦 Также можно отправить .ZIP архив с JSON/TGS файлами (до 20 МБ), "
                        "чтобы автоматически подогнать их под 512×512 и собрать в готовый пак стикеров или эмодзи!"
                    )
                })
                return

            file_id = None
            file_kind = None
            file_name = "pack"

            if "sticker" in msg:
                st = msg["sticker"]
                file_id = st["file_id"]
                if st.get("is_animated"):
                    file_kind = "tgs"
                elif st.get("is_video"):
                    file_kind = "video"
                else:
                    file_kind = "image"
            elif "animation" in msg:
                file_id = msg["animation"]["file_id"]
                file_kind = "video"
            elif "video" in msg:
                file_id = msg["video"]["file_id"]
                file_kind = "video"
            elif "photo" in msg:
                file_id = msg["photo"][-1]["file_id"]
                file_kind = "image"
            elif "document" in msg:
                doc = msg["document"]
                file_id = doc["file_id"]
                file_name = doc.get("file_name") or "file"
                fsize = doc.get("file_size", 0)
                low = file_name.lower()
                if low.endswith(".zip"):
                    if fsize > 20 * 1024 * 1024:
                        tg_request("sendMessage", {
                            "chat_id": chat_id,
                            "text": "⚠️ Архив больше 20 МБ (ограничение Telegram Bot API). Разбейте его на части до 20 МБ и отправьте по очереди через кнопку добавления."
                        })
                        return
                    file_kind = "zip"
                elif low.endswith(".tgs"):
                    file_kind = "tgs"
                elif low.endswith(".json"):
                    file_kind = "json"
                elif low.endswith((".gif", ".mp4", ".webm")):
                    file_kind = "video"
                else:
                    file_kind = "image"
            elif "entities" in msg:
                custom_ids = [
                    e["custom_emoji_id"]
                    for e in msg["entities"]
                    if e.get("type") == "custom_emoji" and "custom_emoji_id" in e
                ]
                if custom_ids:
                    res = tg_request("getCustomEmojiStickers", {"custom_emoji_ids": custom_ids[:1]})
                    if res and res.get("ok") and res["result"]:
                        st = res["result"][0]
                        file_id = st["file_id"]
                        if st.get("is_animated"):
                            file_kind = "tgs"
                        elif st.get("is_video"):
                            file_kind = "video"
                        else:
                            file_kind = "image"

            if not file_id:
                return

            wait_msg = tg_request("sendMessage", {"chat_id": chat_id, "text": "⏳ Загружаю и анализирую файл..."})
            wait_id = wait_msg["result"]["message_id"]

            try:
                raw_bytes, _ = download_tg_file(file_id)

                if file_kind == "zip":
                    parsed_items = parse_zip_archive(raw_bytes)
                    if not parsed_items:
                        tg_request("editMessageText", {
                            "chat_id": chat_id,
                            "message_id": wait_id,
                            "text": "⚠️ В архиве не найдено валидных .json или .tgs файлов."
                        })
                        return

                    append_mode = (USER_STATES.pop(uid, None) == "append_zip")
                    if append_mode and uid in USER_ZIPS:
                        USER_ZIPS[uid]["items"].extend(parsed_items)
                    else:
                        clean_title = os.path.splitext(file_name)[0][:64] or "My Pack"
                        USER_ZIPS[uid] = {
                            "title": clean_title,
                            "emoji": "✨",
                            "items": parsed_items
                        }

                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": wait_id,
                        "text": get_zip_menu_text(uid),
                        "reply_markup": build_zip_keyboard(uid)
                    })
                    return

                if file_kind in ("tgs", "json"):
                    if file_kind == "tgs":
                        raw_json = gzip.decompress(raw_bytes).decode("utf-8")
                    else:
                        raw_json = raw_bytes.decode("utf-8")
                    lottie_obj = json.loads(raw_json)
                    USER_IMAGES[uid] = ("lottie", lottie_obj)
                    extra_note = "Векторная анимация загружена!"
                    is_anim = True
                elif file_kind == "video":
                    frames, total_frames = extract_animation_frames(raw_bytes, is_video=True)
                    USER_IMAGES[uid] = ("gif_frames", frames, total_frames)
                    extra_note = f"Анимация загружена ({len(frames)} кадр.)!"
                    is_anim = True
                else:
                    img_bytes = rasterize_svg_if_needed(raw_bytes)
                    im = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
                    if getattr(im, "is_animated", False) and getattr(im, "n_frames", 1) > 1:
                        frames, total_frames = extract_animation_frames(img_bytes, is_video=False)
                        USER_IMAGES[uid] = ("gif_frames", frames, total_frames)
                        extra_note = f"GIF-анимация загружена ({len(frames)} кадр.)!"
                        is_anim = True
                    else:
                        USER_IMAGES[uid] = ("image", im)
                        extra_note = "Изображение загружено!"
                        is_anim = False

                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": wait_id,
                    "text": get_menu_text("std", extra_note=extra_note, is_animated_src=is_anim, expanded=False),
                    "reply_markup": build_keyboard("std", 0, is_animated_src=is_anim, expanded=False)
                })
            except Exception as e:
                log(f"File read error: {traceback.format_exc()}")
                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": wait_id,
                    "text": f"❌ Ошибка при чтении файла: {e}"
                })

        elif "callback_query" in upd:
            cq = upd["callback_query"]
            cq_id = cq["id"]
            uid = cq["from"]["id"]
            if not is_allowed(uid):
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                return

            data = cq.get("data", "")
            msg = cq.get("message", {})
            chat_id = msg.get("chat", {}).get("id")
            msg_id = msg.get("message_id")

            if data == "noop":
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                return

            if data.startswith("zipcfg:"):
                action = data.split(":", 1)[1]
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                if uid not in USER_ZIPS:
                    tg_request("sendMessage", {"chat_id": chat_id, "text": "⚠️ Архив не найден, отправьте .zip заново."})
                    return
                if action == "title":
                    USER_STATES[uid] = "title"
                    tg_request("sendMessage", {"chat_id": chat_id, "text": "✏️ Отправьте новое название набора текстом (до 64 символов):"})
                elif action == "emoji":
                    USER_STATES[uid] = "emoji"
                    tg_request("sendMessage", {"chat_id": chat_id, "text": "😀 Отправьте один стандартный эмодзи для элементов набора:"})
                elif action == "append":
                    USER_STATES[uid] = "append_zip"
                    tg_request("sendMessage", {"chat_id": chat_id, "text": "➕ Отправьте следующий .zip архив (до 20 МБ) — я добавлю его файлы в конец очереди."})
                return

            if data.startswith("zipbuild:"):
                stype = data.split(":", 1)[1]
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "Запускаю сборку набора..."})
                if not RENDER_SEMAPHORE.acquire(blocking=False):
                    tg_request("sendMessage", {"chat_id": chat_id, "text": "⏳ Бот сейчас обрабатывает другой файл. Попробуйте через пару секунд."})
                    return
                try:
                    process_zip_pack(chat_id, uid, msg_id, stype)
                finally:
                    RENDER_SEMAPHORE.release()
                return

            is_anim = uid in USER_IMAGES and USER_IMAGES[uid][0] in ("gif_frames", "lottie")

            if data == "collapse":
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": msg_id,
                    "text": get_menu_text("std", is_animated_src=is_anim, expanded=False),
                    "reply_markup": build_keyboard("std", 0, is_animated_src=is_anim, expanded=False)
                })
                return

            if data.startswith("expand:") or data.startswith("cat:"):
                _, cat, page_s = data.split(":")
                page = int(page_s)
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": msg_id,
                    "text": get_menu_text(cat, is_animated_src=is_anim, expanded=True),
                    "reply_markup": build_keyboard(cat, page, is_animated_src=is_anim, expanded=True)
                })
                return

            if data.startswith("eff:"):
                eff_id = data.split(":", 1)[1]
                if uid not in USER_IMAGES:
                    tg_request("answerCallbackQuery", {
                        "callback_query_id": cq_id,
                        "text": "Бот перезапускался — отправьте файл заново.",
                        "show_alert": True
                    })
                    return

                if not RENDER_SEMAPHORE.acquire(blocking=False):
                    tg_request("answerCallbackQuery", {
                        "callback_query_id": cq_id,
                        "text": "Подождите, идёт обработка предыдущего запроса...",
                        "show_alert": True
                    })
                    return

                try:
                    tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "Создаю .TGS стикер..."})
                    src_tuple = USER_IMAGES[uid]
                    log(f"Rendering effect={eff_id} for user={uid}, src_type={src_tuple[0]}")
                    tgs_bytes = generate_tgs(src_tuple, eff_id)
                    kb_size = len(tgs_bytes) / 1024.0

                    if len(tgs_bytes) > 64 * 1024:
                        tg_request("sendMessage", {
                            "chat_id": chat_id,
                            "text": f"⚠️ Анимация слишком сложная ({kb_size:.1f} КБ > 64 КБ). Попробуйте более короткую гифку или другой эффект."
                        })
                        return

                    eff_label = dict(ALL_EFFECTS).get(eff_id, "Без анимации")
                    if eff_id == "none":
                        label_show = "🎞 Исходная анимация" if is_anim else "⚪️ Без анимации"
                    else:
                        label_show = eff_label

                    tg_request(
                        "sendSticker",
                        data={"chat_id": str(chat_id)},
                        files={"sticker": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")},
                        timeout=60
                    )
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": f"🏷 {label_show} ({kb_size:.1f} КБ, TGS)",
                        "reply_markup": build_keyboard("std", 0, is_animated_src=is_anim, expanded=False)
                    })
                finally:
                    RENDER_SEMAPHORE.release()

    except Exception as e:
        log(f"Update handler error: {e}\n{traceback.format_exc()}")


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()


def main():
    global BOT_USERNAME
    if not BOT_TOKEN:
        log("ERROR: BOT_TOKEN is not set!")
        sys.exit(1)

    start_health_server()
    me = tg_request("getMe")
    if me and me.get("ok"):
        BOT_USERNAME = me["result"].get("username", "")
        log(f"Authorized as @{BOT_USERNAME}")

    log("Starting bot polling...")
    offset = 0
    while True:
        try:
            res = tg_request("getUpdates", {"offset": offset, "timeout": 25}, timeout=35)
            if res and res.get("ok"):
                for upd in res.get("result", []):
                    offset = max(offset, upd["update_id"] + 1)
                    handle_update(upd)
            else:
                desc = (res or {}).get("description", "")
                if "Conflict" in desc:
                    time.sleep(3.0)
                else:
                    time.sleep(1.5)
        except Exception as e:
            log(f"Polling loop error: {e}")
            time.sleep(2.0)


if __name__ == "__main__":
    main()
