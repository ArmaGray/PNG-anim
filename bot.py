import os
import re
import io
import sys
import json
import gzip
import time
import zipfile
import threading
import urllib.request
import urllib.error
from http.server import HTTPServer, BaseHTTPRequestHandler

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

try:
    import cairosvg
except Exception:
    cairosvg = None

from effects import STANDARD_EFFECTS, EMOTION_EFFECTS, ALL_EFFECTS
from vectorizer import generate_tgs, extract_animation_frames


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
    threading.Thread(target=server.serve_forever, daemon=True).start()


start_health_server()

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
DEFAULT_ALLOWED = {473133388, 6829293240}
env_users = os.environ.get("ALLOWED_USERS", "").strip()
if env_users:
    for uid in env_users.split(","):
        if uid.strip().isdigit():
            DEFAULT_ALLOWED.add(int(uid.strip()))

ALLOWED_USERS = DEFAULT_ALLOWED
USER_IMAGES = {}
USER_ZIPS = {}
USER_STATES = {}
BOT_USERNAME = None
RENDER_SEMAPHORE = threading.Semaphore(1)


def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def tg_request(method, data=None, files=None, timeout=45):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    if files:
        boundary = f"----WebKitFormBoundary{int(time.time() * 1000000)}"
        body = bytearray()
        if data:
            for k, v in data.items():
                body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
        for field_name, (filename, content, mime) in files.items():
            body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n".encode("utf-8"))
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode("utf-8"))
        req = urllib.request.Request(url, data=bytes(body), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    else:
        req = urllib.request.Request(url, data=json.dumps(data or {}).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        print(f"HTTP {e.code} on {method}: {err_body}", flush=True)
        try:
            parsed = json.loads(err_body)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        raise RuntimeError(f"Telegram HTTP {e.code}: {err_body}")


def get_bot_username():
    global BOT_USERNAME
    if BOT_USERNAME:
        return BOT_USERNAME
    me = tg_request("getMe")
    BOT_USERNAME = me["result"]["username"]
    return BOT_USERNAME


def download_tg_file(file_id):
    info = tg_request("getFile", {"file_id": file_id})
    if not info.get("ok"):
        raise RuntimeError(info.get("description", "Ошибка getFile"))
    file_path = info["result"]["file_path"]
    with urllib.request.urlopen(f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}", timeout=45) as resp:
        return resp.read(), file_path


def extract_zip_lotties(zip_bytes):
    items = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = sorted(zf.namelist(), key=natural_sort_key)
        for name in names:
            base = os.path.basename(name)
            if not base or base.startswith(".") or "__MACOSX" in name:
                continue
            low = base.lower()
            try:
                raw = zf.read(name)
                if low.endswith(".json"):
                    obj = json.loads(raw.decode("utf-8"))
                    if isinstance(obj, dict) and "layers" in obj:
                        items.append((base, obj))
                elif low.endswith(".tgs"):
                    obj = json.loads(gzip.decompress(raw).decode("utf-8"))
                    if isinstance(obj, dict) and "layers" in obj:
                        items.append((base, obj))
            except Exception as e:
                print(f"Skip zip entry {name}: {e}", flush=True)
    return items


def build_zip_keyboard(uid):
    z = USER_ZIPS.get(uid, {})
    append_mode = z.get("append_mode", False)
    append_label = "✅ Режим дозагрузки архивов ВКЛ" if append_mode else "➕ Добавить ещё архив в очередь"
    rows = [
        [{"text": append_label, "callback_data": "zipopt:append"}],
        [{"text": "✏️ Задать название пака", "callback_data": "zipopt:title"}],
        [{"text": "😀 Выбрать базовый эмодзи", "callback_data": "zipopt:emoji"}],
        [{"text": "🚀 Собрать набор эмодзи (512×512, до 200 шт.)", "callback_data": "zippack:custom_emoji"}],
        [{"text": "🎨 Собрать набор стикеров (512×512, до 50 шт.)", "callback_data": "zippack:regular"}],
    ]
    if z.get("archives_count", 1) > 1:
        rows.append([{"text": "🗑 Очистить очередь архивов", "callback_data": "zipopt:clear"}])
    return {"inline_keyboard": rows}


def get_zip_menu_text(uid):
    z = USER_ZIPS.get(uid)
    if not z:
        return "⚠️ Архив не найден."
    arch_cnt = z.get("archives_count", 1)
    append_hint = (
        "\n📥 Ожидание следующего архива: просто отправьте ещё один .ZIP (до 20 МБ), и его файлы добавятся в конец очереди!"
        if z.get("append_mode")
        else ""
    )
    return (
        f"📦 Очередь архивов готова!\n"
        f"• Загружено архивов: {arch_cnt} шт.\n"
        f"• Всего файлов в очереди: {len(z['items'])} шт.\n"
        f"• Название набора: «{z['title']}»\n"
        f"• Базовый эмодзи: {z['emoji']}\n"
        f"{append_hint}\n"
        "Все анимации будут автоматически подогнаны под 512×512. Настройте параметры или запустите сборку:"
    )


def extract_first_emoji(text):
    cleaned = text.strip()
    if not cleaned:
        return None
    for ch in cleaned:
        cp = ord(ch)
        if cp > 0x2000 and ch not in ("\ufe0f", "\u200d"):
            idx = cleaned.index(ch)
            cluster = ch
            for nxt in cleaned[idx + 1:]:
                ncp = ord(nxt)
                if nxt in ("\ufe0f", "\u200d") or (0x1F3FB <= ncp <= 0x1F3FF) or (ncp > 0x2000 and cluster.endswith("\u200d")):
                    cluster += nxt
                else:
                    break
            return cluster
    return None


def process_zip_pack(uid, chat_id, msg_id, pack_type):
    zip_data = USER_ZIPS.get(uid)
    if not zip_data or not zip_data.get("items"):
        tg_request("editMessageText", {"chat_id": chat_id, "message_id": msg_id, "text": "⚠️ Очередь архивов пуста (возможно, бот перезапустился). Отправьте ZIP заново."})
        return

    items = zip_data["items"]
    archive_title = zip_data["title"]
    base_emoji = zip_data.get("emoji", "✨")
    limit = 200 if pack_type == "custom_emoji" else 50
    total_items = len(items)
    num_packs = (total_items + limit - 1) // limit

    try:
        bot_uname = get_bot_username()
    except Exception as e:
        tg_request("editMessageText", {"chat_id": chat_id, "message_id": msg_id, "text": f"❌ Не удалось получить имя бота: {e}"})
        return

    created_links = []
    skipped_files = []
    ts_base = int(time.time())

    for pack_idx in range(num_packs):
        chunk = items[pack_idx * limit:(pack_idx + 1) * limit]
        pack_name = f"p_{uid}_{ts_base}_{pack_idx + 1}_by_{bot_uname}"
        pack_title = archive_title if num_packs == 1 else f"{archive_title} ({pack_idx + 1}/{num_packs})"
        if len(pack_title) > 64:
            pack_title = pack_title[:64]

        pack_created = False
        added_in_pack = 0

        for idx_in_chunk, (fname, lottie_obj) in enumerate(chunk):
            if idx_in_chunk % 5 == 0:
                try:
                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": f"⏳ Собираю набор {pack_idx + 1}/{num_packs} («{pack_title}»)...\nОбработано: {pack_idx * limit + idx_in_chunk}/{total_items}"
                    })
                except Exception:
                    pass

            try:
                tgs_bytes = generate_tgs(("lottie", lottie_obj), "none")
                if len(tgs_bytes) > 65536:
                    skipped_files.append(f"{fname} ({len(tgs_bytes)/1024:.1f} КБ > 64 КБ)")
                    continue

                for attempt in range(3):
                    if not pack_created:
                        res = tg_request(
                            "createNewStickerSet",
                            data={
                                "user_id": uid,
                                "name": pack_name,
                                "title": pack_title,
                                "sticker_type": pack_type,
                                "stickers": json.dumps([{"sticker": "attach://stk_file", "emoji_list": [base_emoji], "format": "animated"}], ensure_ascii=False)
                            },
                            files={"stk_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")}
                        )
                    else:
                        res = tg_request(
                            "addStickerToSet",
                            data={
                                "user_id": uid,
                                "name": pack_name,
                                "sticker": json.dumps({"sticker": "attach://stk_file", "emoji_list": [base_emoji], "format": "animated"}, ensure_ascii=False)
                            },
                            files={"stk_file": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")}
                        )

                    if res.get("ok"):
                        pack_created = True
                        added_in_pack += 1
                        break
                    else:
                        err_code = res.get("error_code")
                        retry_after = res.get("parameters", {}).get("retry_after")
                        if err_code == 429 and retry_after:
                            time.sleep(int(retry_after) + 1)
                        else:
                            skipped_files.append(f"{fname} ({res.get('description', 'ошибка')})")
                            break

                time.sleep(1.5)
            except Exception as e:
                skipped_files.append(f"{fname} ({e})")

        if pack_created:
            prefix = "https://t.me/addemoji/" if pack_type == "custom_emoji" else "https://t.me/addstickers/"
            created_links.append(f"• {prefix}{pack_name} ({added_in_pack} шт.)")

    if created_links:
        USER_ZIPS.pop(uid, None)
        type_label = "Набор эмодзи" if pack_type == "custom_emoji" else "Набор стикеров"
        report = f"✅ {type_label} «{archive_title}» готов (512×512)!\n\n" + "\n".join(created_links)
        if skipped_files:
            report += f"\n\n⚠️ Пропущено ({len(skipped_files)} шт.):\n" + "\n".join(skipped_files[:10])
    else:
        report = "❌ Не удалось создать набор.\n" + ("\n".join(skipped_files[:10]) if skipped_files else "Проверьте файлы внутри архива.")

    tg_request("editMessageText", {"chat_id": chat_id, "message_id": msg_id, "text": report})


def build_keyboard(cat="collapsed", page=0, is_animated_src=False):
    static_btn_text = "🎞 Исходная анимация (вектор .TGS)" if is_animated_src else "⚪️ Без анимации (только вектор)"
    total_all = len(STANDARD_EFFECTS) + len(EMOTION_EFFECTS)

    if cat == "collapsed":
        return {
            "inline_keyboard": [
                [{"text": static_btn_text, "callback_data": "eff:none"}],
                [{"text": f"🎬 Выбрать анимацию ({total_all} эффектов) ▾", "callback_data": "cat:std:0"}],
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
        ],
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
    rows.append([{"text": "🔼 Свернуть анимации", "callback_data": "cat:collapsed:0"}])
    return {"inline_keyboard": rows}


def get_menu_text(cat="collapsed", extra_note="", is_animated_src=False):
    if cat == "collapsed":
        if extra_note:
            return f"✅ {extra_note}\nНажмите кнопку ниже для мгновенной конвертации или откройте список из 70 эффектов:"
        return "✅ Файл готов! Выберите быструю конвертацию или откройте эффекты:"

    if extra_note:
        head = (
            f"✅ {extra_note}\nВыберите «Исходную анимацию» или добавьте эффект:"
            if is_animated_src
            else f"✅ {extra_note}\nВыберите анимацию или сохранение без изменений:"
        )
    else:
        head = "✅ Файл готов! Выберите режим конвертации:"
    return (
        f"{head}\n\n"
        f"🔵 Обычные эффекты — {len(STANDARD_EFFECTS)} шт." + (" (активно)" if cat == "std" else "") + "\n"
        f"🩷 Эмоции — {len(EMOTION_EFFECTS)} шт." + (" (активно)" if cat == "emo" else "")
    )


def handle_update(upd):
    try:
        if "message" in upd:
            msg = upd["message"]
            uid = msg.get("from", {}).get("id")
            chat_id = msg["chat"]["id"]
            if uid not in ALLOWED_USERS:
                return

            text_val = msg.get("text", "")
            if text_val.startswith("/start"):
                USER_STATES.pop(uid, None)
                tg_request("sendMessage", {
                    "chat_id": chat_id,
                    "text": (
                        "👋 Отправьте:\n"
                        "• ZIP-архив (или серию ZIP до 20 МБ) с JSON/.TGS — подгоню каждый под 512×512 и соберу паки по порядку\n"
                        "• GIF / MP4 — конвертирую в векторный анимированный .TGS\n"
                        "• Стикер или премиум-эмодзи — перенесу в .TGS\n"
                        "• PNG, WEBP, JPG, SVG, JSON — векторизую или добавлю любой из 70 эффектов"
                    )
                })
                return

            if text_val and not text_val.startswith("/") and uid in USER_STATES and uid in USER_ZIPS:
                state_info = USER_STATES.pop(uid)
                mode_st = state_info.get("mode")
                if mode_st == "await_title":
                    new_title = text_val.strip()[:64]
                    if new_title:
                        USER_ZIPS[uid]["title"] = new_title
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": get_zip_menu_text(uid),
                        "reply_markup": build_zip_keyboard(uid)
                    })
                    return
                elif mode_st == "await_emoji":
                    chosen_emoji = extract_first_emoji(text_val)
                    if not chosen_emoji:
                        USER_STATES[uid] = state_info
                        tg_request("sendMessage", {
                            "chat_id": chat_id,
                            "text": "⚠️ Не удалось распознать стандартный эмодзи. Отправьте один обычный смайлик (например, 🐱, ❤️ или 🔥):"
                        })
                        return
                    USER_ZIPS[uid]["emoji"] = chosen_emoji
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": get_zip_menu_text(uid),
                        "reply_markup": build_zip_keyboard(uid)
                    })
                    return

            file_id, mode, doc_name = None, None, "Pack"
            extra_note = ""

            if "photo" in msg:
                file_id, mode = msg["photo"][-1]["file_id"], "raster"
            elif "animation" in msg:
                file_id, mode = msg["animation"]["file_id"], "video_anim"
            elif "video" in msg:
                file_id, mode = msg["video"]["file_id"], "video_anim"
            elif "document" in msg:
                doc = msg["document"]
                mime = doc.get("mime_type", "").lower()
                fname = doc.get("file_name", "")
                low_fname = fname.lower()
                fsize = doc.get("file_size", 0)
                if fname:
                    doc_name = os.path.splitext(fname)[0] or "Pack"
                if low_fname.endswith(".zip") or "zip" in mime:
                    if fsize and fsize > 20 * 1024 * 1024:
                        tg_request("sendMessage", {
                            "chat_id": chat_id,
                            "text": f"⚠️ Архив весит {fsize / (1024*1024):.1f} МБ — Telegram запрещает ботам скачивать файлы больше 20 МБ.\nРазбейте его на части по 15–18 МБ и отправьте по очереди через кнопку «➕ Добавить ещё архив в очередь»."
                        })
                        return
                    file_id, mode = doc["file_id"], "zip"
                elif low_fname.endswith(".json") or "json" in mime:
                    file_id, mode = doc["file_id"], "json"
                elif low_fname.endswith(".tgs") or "tgsticker" in mime:
                    file_id, mode = doc["file_id"], "tgs"
                elif low_fname.endswith(".svg") or "svg" in mime:
                    file_id, mode = doc["file_id"], "svg"
                elif low_fname.endswith(".gif") or mime == "image/gif":
                    file_id, mode = doc["file_id"], "gif"
                elif low_fname.endswith((".mp4", ".webm")) or mime.startswith("video/"):
                    file_id, mode = doc["file_id"], "video_anim"
                elif mime.startswith("image/") or low_fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
                    file_id, mode = doc["file_id"], "raster"
            elif "sticker" in msg:
                stk = msg["sticker"]
                if stk.get("is_animated"):
                    file_id, mode = stk["file_id"], "tgs"
                    extra_note = "Анимированный стикер считан!"
                elif stk.get("is_video"):
                    file_id, mode = stk["file_id"], "video_anim"
                    extra_note = "Видеостикер считан!"
                else:
                    file_id, mode = stk["file_id"], "raster"
                    extra_note = "Стикер считан!"
            elif "entities" in msg:
                custom_ids = [
                    ent["custom_emoji_id"]
                    for ent in msg["entities"]
                    if ent.get("type") == "custom_emoji" and ent.get("custom_emoji_id")
                ]
                if custom_ids:
                    res = tg_request("getCustomEmojiStickers", {"custom_emoji_ids": [custom_ids[0]]})
                    stickers = res.get("result", [])
                    if stickers:
                        stk = stickers[0]
                        if stk.get("is_animated"):
                            file_id, mode = stk["file_id"], "tgs"
                            extra_note = "Анимированный премиум-эмодзи считан!"
                        elif stk.get("is_video"):
                            file_id, mode = stk["file_id"], "video_anim"
                            extra_note = "Видео-эмодзи считан!"
                        else:
                            file_id, mode = stk["file_id"], "raster"
                            extra_note = "Премиум-эмодзи считан!"

            if file_id:
                USER_STATES.pop(uid, None)
                wait_msg = tg_request("sendMessage", {"chat_id": chat_id, "text": "⏳ Загружаю и анализирую файл..."})
                wait_msg_id = wait_msg["result"]["message_id"]
                try:
                    raw_bytes, fpath = download_tg_file(file_id)
                    fpath_l = fpath.lower()

                    if mode == "zip" or fpath_l.endswith(".zip"):
                        items = extract_zip_lotties(raw_bytes)
                        if not items:
                            tg_request("editMessageText", {
                                "chat_id": chat_id,
                                "message_id": wait_msg_id,
                                "text": "❌ В ZIP-архиве не найдено валидных JSON или .TGS файлов."
                            })
                            return

                        existing = USER_ZIPS.get(uid)
                        if existing and existing.get("append_mode"):
                            existing["items"].extend(items)
                            existing["archives_count"] = existing.get("archives_count", 1) + 1
                            existing["append_mode"] = False
                        else:
                            USER_ZIPS[uid] = {
                                "items": items,
                                "title": doc_name[:64],
                                "emoji": "✨",
                                "archives_count": 1,
                                "append_mode": False,
                            }

                        tg_request("editMessageText", {
                            "chat_id": chat_id,
                            "message_id": wait_msg_id,
                            "text": get_zip_menu_text(uid),
                            "reply_markup": build_zip_keyboard(uid)
                        })
                        return

                    if mode == "json" or fpath_l.endswith(".json"):
                        USER_IMAGES[uid] = ("lottie", json.loads(raw_bytes.decode("utf-8")))
                        if not extra_note:
                            extra_note = "JSON-анимация загружена!"
                    elif mode == "tgs" or fpath_l.endswith(".tgs"):
                        USER_IMAGES[uid] = ("lottie", json.loads(gzip.decompress(raw_bytes).decode("utf-8")))
                        if not extra_note:
                            extra_note = "TGS-стикер загружен!"
                    elif mode == "gif" or fpath_l.endswith(".gif"):
                        frames, total_f = extract_animation_frames(raw_bytes, is_video=False)
                        if len(frames) > 1:
                            USER_IMAGES[uid] = ("gif_frames", (frames, total_f))
                            extra_note = f"GIF загружена ({len(frames)} кадр.)!"
                        else:
                            USER_IMAGES[uid] = ("raster", raw_bytes)
                    elif mode == "video_anim" or fpath_l.endswith((".mp4", ".webm")):
                        frames, total_f = extract_animation_frames(raw_bytes, is_video=True)
                        if len(frames) > 1:
                            USER_IMAGES[uid] = ("gif_frames", (frames, total_f))
                            extra_note = f"Анимация загружена ({len(frames)} кадр.)!"
                        elif frames:
                            buf = io.BytesIO()
                            frames[0].save(buf, format="PNG")
                            USER_IMAGES[uid] = ("raster", buf.getvalue())
                    elif mode == "svg" or fpath_l.endswith(".svg"):
                        if cairosvg is None:
                            tg_request("editMessageText", {
                                "chat_id": chat_id,
                                "message_id": wait_msg_id,
                                "text": "❌ SVG не поддерживается (нет cairosvg). Отправьте PNG или JSON."
                            })
                            return
                        USER_IMAGES[uid] = ("raster", cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512))
                    else:
                        USER_IMAGES[uid] = ("raster", raw_bytes)

                    is_anim = USER_IMAGES[uid][0] in ("gif_frames", "lottie")
                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": wait_msg_id,
                        "text": get_menu_text("collapsed", extra_note=extra_note, is_animated_src=is_anim),
                        "reply_markup": build_keyboard("collapsed", 0, is_animated_src=is_anim)
                    })
                except Exception as e:
                    print("Error processing incoming media:", e, flush=True)
                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": wait_msg_id,
                        "text": f"❌ Ошибка при чтении файла: {e}"
                    })

        elif "callback_query" in upd:
            cq = upd["callback_query"]
            uid, cq_id, data = cq["from"]["id"], cq["id"], cq.get("data", "")
            msg = cq.get("message", {})
            chat_id, msg_id = msg.get("chat", {}).get("id"), msg.get("message_id")
            if uid not in ALLOWED_USERS:
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⛔ Нет доступа", "show_alert": True})
                return
            if data == "noop":
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                return

            if data.startswith("zipopt:"):
                opt = data.split(":", 1)[1]
                if uid not in USER_ZIPS:
                    tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⚠️ Архив не найден! Отправьте ZIP заново.", "show_alert": True})
                    return
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                if opt == "append":
                    USER_ZIPS[uid]["append_mode"] = not USER_ZIPS[uid].get("append_mode", False)
                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": get_zip_menu_text(uid),
                        "reply_markup": build_zip_keyboard(uid)
                    })
                elif opt == "clear":
                    USER_ZIPS.pop(uid, None)
                    USER_STATES.pop(uid, None)
                    tg_request("editMessageText", {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": "🗑 Очередь архивов очищена. Отправьте новый .ZIP файл."
                    })
                elif opt == "title":
                    USER_STATES[uid] = {"mode": "await_title", "msg_id": msg_id}
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": f"✏️ Отправьте ответным сообщением новое название для набора (до 64 символов).\nТекущее: «{USER_ZIPS[uid]['title']}»"
                    })
                elif opt == "emoji":
                    USER_STATES[uid] = {"mode": "await_emoji", "msg_id": msg_id}
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": f"😀 Отправьте стандартный эмодзи, который будет назначен элементам пака.\nТекущий: {USER_ZIPS[uid]['emoji']}"
                    })
                return

            if data.startswith("zippack:"):
                pack_type = data.split(":", 1)[1]
                if uid not in USER_ZIPS:
                    tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⚠️ Архив не найден! Отправьте ZIP заново.", "show_alert": True})
                    return
                USER_STATES.pop(uid, None)
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "📦 Запускаю сборку набора..."})
                with RENDER_SEMAPHORE:
                    process_zip_pack(uid, chat_id, msg_id, pack_type)
                return

            is_anim = uid in USER_IMAGES and USER_IMAGES[uid][0] in ("gif_frames", "lottie")

            if data.startswith("cat:"):
                _, cat, page_str = data.split(":", 2)
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": msg_id,
                    "text": get_menu_text(cat, is_animated_src=is_anim),
                    "reply_markup": build_keyboard(cat, int(page_str), is_animated_src=is_anim)
                })
                return

            if data.startswith("eff:"):
                eff_id = data.split(":", 1)[1]
                if uid not in USER_IMAGES:
                    tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⚠️ Бот перезапускался или файл не найден. Отправьте стикер/гифку заново!", "show_alert": True})
                    return
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "🎬 Создаю векторный .TGS стикер..."})
                print(f"Rendering effect={eff_id} for user={uid}, src_type={USER_IMAGES[uid][0]}", flush=True)
                with RENDER_SEMAPHORE:
                    tgs_bytes = generate_tgs(USER_IMAGES[uid], eff_id)
                kb_size = len(tgs_bytes) / 1024.0
                print(f"Done rendering: {kb_size:.1f} KB", flush=True)

                cat_id, eff_label = ALL_EFFECTS.get(eff_id, ("std", eff_id))
                if eff_id == "none":
                    label_show = "🎞 Исходная анимация" if is_anim else eff_label
                    caption_text = f"{label_show} ({kb_size:.1f} КБ, TGS)"
                    menu_cat = "collapsed"
                else:
                    cat_badge = "🩷 Эмоция" if cat_id == "emo" else "🔵 Обычный"
                    caption_text = f"{cat_badge}: {eff_label} ({kb_size:.1f} КБ, 60 FPS)"
                    menu_cat = cat_id

                if len(tgs_bytes) > 64 * 1024:
                    tg_request("sendMessage", {
                        "chat_id": chat_id,
                        "text": f"⚠️ Анимация слишком сложная ({kb_size:.1f} КБ > 64 КБ). Попробуйте более короткую гифку или другой эффект.",
                        "reply_markup": build_keyboard(menu_cat, 0, is_animated_src=is_anim)
                    })
                    return

                tg_request("sendSticker", data={"chat_id": chat_id}, files={"sticker": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")})
                tg_request("sendMessage", {"chat_id": chat_id, "text": caption_text, "reply_markup": build_keyboard(menu_cat, 0, is_animated_src=is_anim)})
    except Exception as e:
        print("Update handler error:", e, flush=True)


def run_bot():
    if not BOT_TOKEN:
        print("BOT_TOKEN is empty!", flush=True)
        while True:
            time.sleep(60)
    print("Starting bot polling...", flush=True)
    try:
        tg_request("deleteWebhook", {"drop_pending_updates": True})
    except Exception as e:
        print("deleteWebhook warning:", e, flush=True)
    offset = 0
    while True:
        try:
            updates = tg_request("getUpdates", {"offset": offset, "timeout": 25}, timeout=35)
            for upd in updates.get("result", []):
                offset = upd["update_id"] + 1
                threading.Thread(target=handle_update, args=(upd,), daemon=True).start()
        except Exception as e:
            err_str = str(e)
            if "409" in err_str:
                print("Conflict 409 (old instance still running), waiting 3s...", flush=True)
                time.sleep(3)
            else:
                print("Loop error:", err_str, flush=True)
                time.sleep(1)


if __name__ == "__main__":
    run_bot()
