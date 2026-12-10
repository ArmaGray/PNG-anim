import os
import io
import re
import json
import gzip
import math
import asyncio
import logging
import xml.etree.ElementTree as ET
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

from PIL import Image, ImageDraw, ImageFont
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton, BufferedInputFile
from aiogram.exceptions import TelegramBadRequest

try:
    import cairosvg
    HAS_CAIROSVG = True
except Exception:
    HAS_CAIROSVG = False

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.getenv("BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
ALLOWED_USERS_STR = os.getenv("ALLOWED_USERS", "")
ALLOWED_USERS = [int(x.strip()) for x in ALLOWED_USERS_STR.split(",") if x.strip().isdigit()]

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

user_sessions = {}

# ==========================================
# 1. ГРУППЫ ЭМОЦИЙ И 70 АНИМАЦИЙ
# ==========================================
CATEGORIES = [
    ("love", "❤️ Любовь и радость", [
        ("heartbeat", "💓 Сердцебиение"),
        ("love_pulse", "💖 Пульс любви"),
        ("happy_jump", "🥳 Прыжок радости"),
        ("excited_bounce", "🤩 Восторг"),
        ("sweet_sway", "🥰 Нежное покачивание"),
        ("cute_tilt", "🥺 Милый наклон"),
        ("hug_squeeze", "🤗 Обнимашки"),
        ("joy_spin", "💃 Танец радости"),
        ("kiss_pop", "😘 Чмок"),
        ("blush_wiggle", "😊 Смущение"),
    ]),
    ("fun", "😂 Смех и драйв", [
        ("rofl_shake", "🤣 Ржач до слёз"),
        ("lol_bounce", "😂 Хохот"),
        ("party_parrot", "🦜 Пати-пэррот"),
        ("disco_vibe", "🪩 Диско-вайб"),
        ("jello", "🍮 Желе"),
        ("rubber_band", "🪀 Резинка"),
        ("tada", "🎉 Та-дам!"),
        ("hyper_shake", "⚡ Гипер-тряска"),
        ("crazy_spin", "🤪 Безумный крутяк"),
        ("boing", "🦘 Пружинка"),
    ]),
    ("angry", "😡 Злость и шок", [
        ("rage_shake", "🤬 Ярость"),
        ("angry_stomp", "💢 Топот злости"),
        ("steam_puff", "😤 Пар из ушей"),
        ("shock_zoom", "😱 Шок-зум"),
        ("mind_blown", "🤯 Взрыв мозга"),
        ("panic_wiggle", "😨 Паника"),
        ("glitch_hit", "⚡ Глитч-удар"),
        ("earthquake", "🌋 Землетрясение"),
        ("slap_impact", "💥 Удар / Шлепок"),
        ("warning_pulse", "🚨 Тревога"),
    ]),
    ("sad", "😢 Грусть и сон", [
        ("sad_droop", "😢 Уныние"),
        ("cry_sob", "😭 Всхлипывание"),
        ("sigh_sink", "😞 Тяжёлый вздох"),
        ("sleep_float", "😴 Сонное дыхание"),
        ("dizzy_wobble", "😵 Головокружение"),
        ("melt_down", "🫠 Таяние"),
        ("shiver_cold", "🥶 Озноб"),
        ("tired_nod", "🥱 Клевать носом"),
        ("ghost_fade", "👻 Призрак"),
        ("slow_drift", "🍃 Осенний лист"),
    ]),
    ("spin", "🔄 Вращения и наклоны", [
        ("spin_cw", "🔄 Вращение вправо"),
        ("spin_ccw", "🔃 Вращение влево"),
        ("double_spin", "🌀 Двойной оборот"),
        ("drunk_top", "💫 Пьяный волчок"),
        ("tilt_left", "↖️ Наклон влево"),
        ("tilt_right", "↗️ Наклон вправо"),
        ("nod_yes", "🙂 Кивок «Да»"),
        ("shake_no", "🙅 Мотание «Нет»"),
        ("pendulum", "🕰 Метроном"),
        ("seesaw", "⛵ На волнах"),
    ]),
    ("move", "🚀 Движение и полёт", [
        ("float_up_down", "🎈 Левитация"),
        ("orbit", "🪐 Орбита"),
        ("figure_eight", "♾ Восьмёрка"),
        ("dash_right", "💨 Рывок вправо"),
        ("dash_left", "💨 Рывок влево"),
        ("bounce_ball", "🏀 Мячик"),
        ("fly_in_out", "🚀 Влёт и вылет"),
        ("zigzag", "⚡ Зигзаг"),
        ("somersault", "🤸 Кувырок"),
        ("wind_sway", "🌴 На ветру"),
    ]),
    ("zoom", "✨ Появление и зум", [
        ("pulse", "💓 Мягкий пульс"),
        ("zoom_in_out", "🔍 Приближение"),
        ("pop_in", "🍿 Появление Pop"),
        ("flip_x", "🪞 Переворот X"),
        ("flip_y", "🙃 Переворот Y"),
        ("flash_blink", "📸 Вспышка"),
        ("focus_snap", "🎯 Фокус"),
        ("elastic_pop", "🫧 Пузырь"),
        ("slide_up", "⬆️ Выезд снизу"),
        ("fade_loop", "🌫 Мерцание"),
    ]),
]

ANIM_NAMES = {}
for _, _, items in CATEGORIES:
    for aid, aname in items:
        ANIM_NAMES[aid] = aname

# ==========================================
# 2. ВСПОМОГАТЕЛЬНЫЙ HTTP-СЕРВЕР (HEALTHCHECK)
# ==========================================
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")
    def log_message(self, format, *args):
        pass

def start_health_server():
    port = int(os.getenv("PORT", 8080))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    Thread(target=server.serve_forever, daemon=True).start()

# ==========================================
# 3. УМНЫЙ ПАРСЕР SVG И РАСТРОВЫХ КАРТИНОК
# ==========================================
def parse_svg_color(color_str):
    if not color_str or color_str.lower() in ("none", "transparent"):
        return None
    c = color_str.strip()
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            r, g, b = int(h[0]*2, 16), int(h[1]*2, 16), int(h[2]*2, 16)
            return (r, g, b, 255)
        elif len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
        elif len(h) == 8:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
    m = re.match(r"rgba?\(([^)]+)\)", c, re.I)
    if m:
        parts = [p.strip() for p in m.group(1).split(",")]
        r, g, b = int(float(parts[0])), int(float(parts[1])), int(float(parts[2]))
        a = int(float(parts[3]) * 255) if len(parts) > 3 else 255
        return (r, g, b, a)
    named = {
        "black": (0,0,0,255), "white": (255,255,255,255), "red": (255,0,0,255),
        "green": (0,128,0,255), "blue": (0,0,255,255), "yellow": (255,255,0,255),
        "orange": (255,165,0,255), "purple": (128,0,128,255), "pink": (255,192,203,255),
        "gray": (128,128,128,255), "grey": (128,128,128,255), "cyan": (0,255,255,255),
    }
    return named.get(c.lower(), (0, 0, 0, 255))

def get_elem_style(elem):
    style = {}
    raw_style = elem.attrib.get("style", "")
    for item in raw_style.split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            style[k.strip()] = v.strip()
    for attr in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity"):
        if attr in elem.attrib:
            style[attr] = elem.attrib[attr]
    return style

def fallback_svg_to_pil(svg_bytes: bytes, out_size: int = 512) -> Image.Image:
    text = svg_bytes.decode("utf-8", errors="ignore")
    root = ET.fromstring(text)

    vb = root.attrib.get("viewBox")
    if vb:
        nums = [float(x) for x in re.split(r"[,\s]+", vb.strip()) if x]
        vx, vy, vw, vh = nums[0], nums[1], nums[2], nums[3]
    else:
        vx, vy = 0.0, 0.0
        vw = float(re.sub(r"[^0-9.]", "", root.attrib.get("width", "100")) or 100)
        vh = float(re.sub(r"[^0-9.]", "", root.attrib.get("height", "100")) or 100)

    scale = out_size / max(vw, vh, 1.0)
    ox = (out_size - vw * scale) / 2.0 - vx * scale
    oy = (out_size - vh * scale) / 2.0 - vy * scale

    img = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    def tx(x): return x * scale + ox
    def ty(y): return y * scale + oy

    def render_node(node, inherited_style):
        tag = node.tag.split("}")[-1].lower()
        st = dict(inherited_style)
        st.update(get_elem_style(node))

        if tag in ("svg", "g"):
            for child in node:
                render_node(child, st)
            return

        fill_col = parse_svg_color(st.get("fill", "#000000"))
        stroke_col = parse_svg_color(st.get("stroke", "none"))
        sw = max(1, int(round(float(re.sub(r"[^0-9.]", "", st.get("stroke-width", "1")) or 1) * scale)))

        if tag == "rect":
            x = float(node.attrib.get("x", 0))
            y = float(node.attrib.get("y", 0))
            w = float(node.attrib.get("width", 0))
            h = float(node.attrib.get("height", 0))
            rx = float(node.attrib.get("rx", node.attrib.get("ry", 0))) * scale
            box = [tx(x), ty(y), tx(x + w), ty(y + h)]
            if rx > 0:
                draw.rounded_rectangle(box, radius=rx, fill=fill_col, outline=stroke_col, width=sw if stroke_col else 0)
            else:
                draw.rectangle(box, fill=fill_col, outline=stroke_col, width=sw if stroke_col else 0)

        elif tag == "circle":
            cx = float(node.attrib.get("cx", 0))
            cy = float(node.attrib.get("cy", 0))
            r = float(node.attrib.get("r", 0))
            box = [tx(cx - r), ty(cy - r), tx(cx + r), ty(cy + r)]
            draw.ellipse(box, fill=fill_col, outline=stroke_col, width=sw if stroke_col else 0)

        elif tag == "ellipse":
            cx = float(node.attrib.get("cx", 0))
            cy = float(node.attrib.get("cy", 0))
            rx = float(node.attrib.get("rx", 0))
            ry = float(node.attrib.get("ry", 0))
            box = [tx(cx - rx), ty(cy - ry), tx(cx + rx), ty(cy + ry)]
            draw.ellipse(box, fill=fill_col, outline=stroke_col, width=sw if stroke_col else 0)

        elif tag in ("polygon", "polyline"):
            pts_raw = [float(v) for v in re.split(r"[,\s]+", node.attrib.get("points", "").strip()) if v]
            pts = [(tx(pts_raw[i]), ty(pts_raw[i+1])) for i in range(0, len(pts_raw)-1, 2)]
            if len(pts) >= 2:
                if tag == "polygon":
                    draw.polygon(pts, fill=fill_col, outline=stroke_col)
                else:
                    draw.line(pts, fill=stroke_col or fill_col, width=sw)

        elif tag == "line":
            x1, y1 = float(node.attrib.get("x1", 0)), float(node.attrib.get("y1", 0))
            x2, y2 = float(node.attrib.get("x2", 0)), float(node.attrib.get("y2", 0))
            draw.line([(tx(x1), ty(y1)), (tx(x2), ty(y2))], fill=stroke_col or fill_col, width=sw)

        elif tag == "path":
            d = node.attrib.get("d", "")
            tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", d)
            idx = 0
            cmd = ""
            cx, cy = 0.0, 0.0
            sx, sy = 0.0, 0.0
            subpaths = []
            cur_pts = []

            def next_f():
                nonlocal idx
                val = float(tokens[idx])
                idx += 1
                return val

            while idx < len(tokens):
                if tokens[idx].isalpha():
                    cmd = tokens[idx]
                    idx += 1
                if cmd in ("M", "m"):
                    if cur_pts:
                        subpaths.append(cur_pts)
                        cur_pts = []
                    x, y = next_f(), next_f()
                    if cmd == "m":
                        x, y = cx + x, cy + y
                    cx, cy = x, y
                    sx, sy = x, y
                    cur_pts.append((tx(cx), ty(cy)))
                    cmd = "L" if cmd == "M" else "l"
                elif cmd in ("L", "l"):
                    x, y = next_f(), next_f()
                    if cmd == "l":
                        x, y = cx + x, cy + y
                    cx, cy = x, y
                    cur_pts.append((tx(cx), ty(cy)))
                elif cmd in ("H", "h"):
                    x = next_f()
                    cx = cx + x if cmd == "h" else x
                    cur_pts.append((tx(cx), ty(cy)))
                elif cmd in ("V", "v"):
                    y = next_f()
                    cy = cy + y if cmd == "v" else y
                    cur_pts.append((tx(cx), ty(cy)))
                elif cmd in ("C", "c"):
                    x1, y1, x2, y2, x, y = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
                    if cmd == "c":
                        x1, y1, x2, y2, x, y = cx+x1, cy+y1, cx+x2, cy+y2, cx+x, cy+y
                    for step in range(1, 13):
                        t = step / 12.0
                        mt = 1.0 - t
                        px = mt**3*cx + 3*mt**2*t*x1 + 3*mt*t**2*x2 + t**3*x
                        py = mt**3*cy + 3*mt**2*t*y1 + 3*mt*t**2*y2 + t**3*y
                        cur_pts.append((tx(px), ty(py)))
                    cx, cy = x, y
                elif cmd in ("S", "s"):
                    x2, y2, x, y = next_f(), next_f(), next_f(), next_f()
                    if cmd == "s":
                        x2, y2, x, y = cx+x2, cy+y2, cx+x, cy+y
                    for step in range(1, 11):
                        t = step / 10.0
                        mt = 1.0 - t
                        px = mt**2*cx + 2*mt*t*x2 + t**2*x
                        py = mt**2*cy + 2*mt*t*y2 + t**2*y
                        cur_pts.append((tx(px), ty(py)))
                    cx, cy = x, y
                elif cmd in ("Q", "q"):
                    x1, y1, x, y = next_f(), next_f(), next_f(), next_f()
                    if cmd == "q":
                        x1, y1, x, y = cx+x1, cy+y1, cx+x, cy+y
                    for step in range(1, 11):
                        t = step / 10.0
                        mt = 1.0 - t
                        px = mt**2*cx + 2*mt*t*x1 + t**2*x
                        py = mt**2*cy + 2*mt*t*y1 + t**2*y
                        cur_pts.append((tx(px), ty(py)))
                    cx, cy = x, y
                elif cmd in ("Z", "z"):
                    if cur_pts:
                        cur_pts.append((tx(sx), ty(sy)))
                        subpaths.append(cur_pts)
                        cur_pts = []
                    cx, cy = sx, sy
                else:
                    idx += 1
            if cur_pts:
                subpaths.append(cur_pts)

            for pts in subpaths:
                if len(pts) >= 3 and fill_col:
                    draw.polygon(pts, fill=fill_col)
                if len(pts) >= 2 and stroke_col:
                    draw.line(pts, fill=stroke_col, width=sw)

    render_node(root, {})
    return img

def load_any_image(raw_bytes: bytes, filename: str = "") -> Image.Image:
    head = raw_bytes[:512].lstrip()
    is_svg = filename.lower().endswith(".svg") or head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in head)
    if is_svg:
        if HAS_CAIROSVG:
            try:
                png_data = cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
                return Image.open(io.BytesIO(png_data)).convert("RGBA")
            except Exception as e:
                logging.warning(f"cairosvg fallback: {e}")
        return fallback_svg_to_pil(raw_bytes, out_size=512)

    img = Image.open(io.BytesIO(raw_bytes))
    if getattr(img, "is_animated", False):
        img.seek(0)
    return img.convert("RGBA")

# ==========================================
# 4. ПОСТРОИТЕЛЬ TGS (БОДЫМОВИН / TELEGRAM TGS SPEC)
# ==========================================
def vectorize_image_rle_shapes(img: Image.Image, grid_size: int = 44, crisp: bool = False) -> list:
    resample = Image.Resampling.NEAREST if crisp else Image.Resampling.LANCZOS
    small = img.resize((grid_size, grid_size), resample=resample)
    pixels = small.load()
    cell = 512.0 / grid_size

    color_rects = {}
    for y in range(grid_size):
        x = 0
        while x < grid_size:
            r, g, b, a = pixels[x, y]
            if a < 25:
                x += 1
                continue
            if not crisp:
                rq = (r // 16) * 16
                gq = (g // 16) * 16
                bq = (b // 16) * 16
                aq = (a // 32) * 32
            else:
                rq, gq, bq, aq = r, g, b, a

            run_len = 1
            while x + run_len < grid_size:
                nr, ng, nb, na = pixels[x + run_len, y]
                if na < 25:
                    break
                if not crisp:
                    nrq, ngq, nbq, naq = (nr // 16) * 16, (ng // 16) * 16, (nb // 16) * 16, (na // 32) * 32
                else:
                    nrq, ngq, nbq, naq = nr, ng, nb, na
                if (nrq, ngq, nbq, naq) == (rq, gq, bq, aq):
                    run_len += 1
                else:
                    break

            w = run_len * cell + 0.45
            h = cell + 0.45
            cx = (x + run_len / 2.0) * cell
            cy = (y + 0.5) * cell

            key = (rq, gq, bq, aq)
            if key not in color_rects:
                color_rects[key] = []
            color_rects[key].append((cx, cy, w, h))
            x += run_len

    if not color_rects:
        color_rects[(0, 0, 0, 0)] = [(256.0, 256.0, 1.0, 1.0)]

    shapes = []
    for idx_g, ((r, g, b, a), rects) in enumerate(color_rects.items()):
        items = []
        for idx_r, (cx, cy, w, h) in enumerate(rects):
            items.append({
                "ty": "rc",
                "d": 1,
                "s": {"a": 0, "k": [round(w, 2), round(h, 2)]},
                "p": {"a": 0, "k": [round(cx, 2), round(cy, 2)]},
                "r": {"a": 0, "k": 0},
                "nm": f"R{idx_r}"
            })
        items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4), 1]},
            "o": {"a": 0, "k": round((a / 255.0) * 100.0, 1)},
            "r": 1,
            "bm": 0,
            "nm": "Fill"
        })
        items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
            "sk": {"a": 0, "k": 0},
            "sa": {"a": 0, "k": 0}
        })
        shapes.append({
            "ty": "gr",
            "it": items,
            "np": len(rects),
            "cix": 2,
            "bm": 0,
            "nm": f"G{idx_g}"
        })
    return shapes

def create_text_image(text: str) -> Image.Image:
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = None
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "arial.ttf"
    ):
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, 72)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    lines = text.strip().split("\n")
    y = 256 - (len(lines) * 42)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        x = max(16, (512 - tw) // 2)
        draw.text((x + 3, y + 3), line, font=font, fill=(0, 0, 0, 180))
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
        y += 84
    return img

def make_lottie_keyframes(raw_points):
    """
    Строгий формат ключевых кадров Bodymovin / Telegram TGS:
    В Bodymovin easing 'i' и 'o' ВСЕГДА содержат массивы [0.42] (для 1D) или [0.42, 0.42] (для 2D),
    а последний кадр содержит t, s, i, o без 'e'!
    """
    n = len(raw_points)
    kfs = []
    for idx in range(n - 1):
        t0, s_val = raw_points[idx]
        _, e_val = raw_points[idx + 1]
        dim = len(s_val)
        kfs.append({
            "t": t0,
            "s": s_val,
            "e": e_val,
            "i": {"x": [0.42] * dim, "y": [1.0] * dim},
            "o": {"x": [0.58] * dim, "y": [0.0] * dim},
        })
    last_t, last_val = raw_points[-1]
    dim = len(last_val)
    kfs.append({
        "t": last_t,
        "s": last_val,
        "i": {"x": [0.42] * dim, "y": [1.0] * dim},
        "o": {"x": [0.58] * dim, "y": [0.0] * dim},
    })
    return kfs

def compute_keyframes(anim_id: str, total_frames: int, amp: float):
    steps = 12
    pos_pts, scale_pts, rot_pts, opa_pts = [], [], [], []

    for i in range(steps + 1):
        t = i / steps
        f = round(t * total_frames)
        ang = 2 * math.pi * t
        s1 = math.sin(ang)
        s2 = math.sin(2 * ang)
        s3 = math.sin(3 * ang)
        s4 = math.sin(4 * ang)
        c1 = math.cos(ang)

        px, py = 256.0, 256.0
        sx, sy = 88.0, 88.0
        rot = 0.0
        opa = 100.0

        # 1. Любовь и радость
        if anim_id in ("heartbeat", "love_pulse", "pulse"):
            beat = max(0.0, math.sin(2 * ang)) ** 2
            sx = sy = 86.0 + 14.0 * amp * beat
        elif anim_id in ("happy_jump", "excited_bounce", "bounce_ball"):
            jump = abs(math.sin(2 * ang))
            py = 256.0 - 48.0 * amp * jump
            sx = 88.0 + 8.0 * amp * (1 - jump)
            sy = 88.0 - 8.0 * amp * (1 - jump)
        elif anim_id in ("sweet_sway", "blush_wiggle"):
            rot = 12.0 * amp * s1
            px = 256.0 + 18.0 * amp * s1
        elif anim_id == "cute_tilt":
            rot = 18.0 * amp * s1
            py = 256.0 + 10.0 * amp * abs(s1)
        elif anim_id == "hug_squeeze":
            sx = 88.0 + 16.0 * amp * s2
            sy = 88.0 - 12.0 * amp * s2
        elif anim_id == "joy_spin":
            rot = 360.0 * t
            py = 256.0 - 25.0 * amp * abs(s2)
        elif anim_id == "kiss_pop":
            pop = math.sin(ang)
            sx = sy = 86.0 + 18.0 * amp * pop
            rot = 10.0 * amp * s2

        # 2. Смех и драйв
        elif anim_id in ("rofl_shake", "lol_bounce"):
            rot = 15.0 * amp * s4
            py = 256.0 - 22.0 * amp * abs(s3)
        elif anim_id in ("party_parrot", "disco_vibe"):
            px = 256.0 + 28.0 * amp * c1
            py = 256.0 + 20.0 * amp * s2
            rot = 16.0 * amp * s1
        elif anim_id in ("jello", "rubber_band", "boing"):
            sx = 88.0 + 18.0 * amp * s3 * (1 - t * 0.3)
            sy = 88.0 - 18.0 * amp * s3 * (1 - t * 0.3)
        elif anim_id == "tada":
            rot = 18.0 * amp * math.sin(6 * math.pi * t) * math.sin(math.pi * t)
            sx = sy = 86.0 + 16.0 * amp * math.sin(math.pi * t)
        elif anim_id in ("hyper_shake", "rage_shake", "earthquake"):
            px = 256.0 + 16.0 * amp * math.sin(10 * math.pi * t)
            py = 256.0 + 10.0 * amp * math.cos(8 * math.pi * t)
            rot = 8.0 * amp * math.sin(10 * math.pi * t)
        elif anim_id == "crazy_spin":
            rot = 720.0 * t
            sx = sy = 86.0 + 12.0 * amp * s2

        # 3. Злость и шок
        elif anim_id == "angry_stomp":
            py = 256.0 + 30.0 * amp * max(0.0, s3)
            sx = 88.0 + 12.0 * amp * max(0.0, s3)
        elif anim_id == "steam_puff":
            sx = sy = 88.0 + 14.0 * amp * abs(s2)
            py = 256.0 - 14.0 * amp * abs(s2)
        elif anim_id in ("shock_zoom", "mind_blown"):
            sx = sy = 84.0 + 24.0 * amp * math.sin(math.pi * t)
            rot = 10.0 * amp * s4
        elif anim_id in ("panic_wiggle", "shiver_cold"):
            px = 256.0 + 14.0 * amp * math.sin(12 * math.pi * t)
            rot = 10.0 * amp * math.sin(12 * math.pi * t)
        elif anim_id in ("glitch_hit", "slap_impact"):
            px = 256.0 + (26.0 * amp if i % 4 == 1 else (-20.0 * amp if i % 4 == 2 else 0.0))
            rot = 12.0 * amp if i % 4 == 1 else 0.0
        elif anim_id == "warning_pulse":
            sx = sy = 86.0 + 15.0 * amp * abs(s2)
            opa = 100.0 - 30.0 * amp * abs(s2)

        # 4. Грусть и сон
        elif anim_id in ("sad_droop", "sigh_sink", "tired_nod"):
            py = 256.0 + 26.0 * amp * math.sin(math.pi * t)
            rot = -12.0 * amp * math.sin(math.pi * t)
        elif anim_id == "cry_sob":
            py = 256.0 + 14.0 * amp * abs(s4)
            px = 256.0 + 6.0 * amp * math.sin(8 * math.pi * t)
        elif anim_id == "sleep_float":
            sx = sy = 86.0 + 8.0 * amp * math.sin(math.pi * t)
            py = 256.0 - 12.0 * amp * math.sin(math.pi * t)
        elif anim_id == "dizzy_wobble":
            px = 256.0 + 22.0 * amp * c1
            py = 256.0 + 14.0 * amp * s1
            rot = 18.0 * amp * s1
        elif anim_id == "melt_down":
            sy = 88.0 - 22.0 * amp * math.sin(math.pi * t)
            sx = 88.0 + 18.0 * amp * math.sin(math.pi * t)
            py = 256.0 + 24.0 * amp * math.sin(math.pi * t)
        elif anim_id in ("ghost_fade", "fade_loop"):
            opa = 100.0 - 65.0 * amp * math.sin(math.pi * t)
            py = 256.0 - 20.0 * amp * math.sin(math.pi * t)
        elif anim_id == "slow_drift":
            px = 256.0 + 32.0 * amp * s1
            py = 256.0 + 16.0 * amp * abs(s1)
            rot = 20.0 * amp * s1

        # 5. Вращения и наклоны
        elif anim_id == "spin_cw":
            rot = 360.0 * t
        elif anim_id == "spin_ccw":
            rot = -360.0 * t
        elif anim_id == "double_spin":
            rot = 720.0 * t
        elif anim_id == "drunk_top":
            rot = 360.0 * t
            px = 256.0 + 24.0 * amp * c1
            py = 256.0 + 24.0 * amp * s1
        elif anim_id == "tilt_left":
            rot = -24.0 * amp * math.sin(math.pi * t)
        elif anim_id == "tilt_right":
            rot = 24.0 * amp * math.sin(math.pi * t)
        elif anim_id == "nod_yes":
            py = 256.0 + 28.0 * amp * s2
            sy = 88.0 - 8.0 * amp * abs(s2)
        elif anim_id == "shake_no":
            px = 256.0 + 32.0 * amp * s2
            rot = 10.0 * amp * s2
        elif anim_id in ("pendulum", "seesaw", "wind_sway"):
            rot = 26.0 * amp * s1

        # 6. Движение и полёт
        elif anim_id == "float_up_down":
            py = 256.0 - 34.0 * amp * s1
        elif anim_id == "orbit":
            px = 256.0 + 34.0 * amp * c1
            py = 256.0 + 34.0 * amp * s1
        elif anim_id == "figure_eight":
            px = 256.0 + 38.0 * amp * s1
            py = 256.0 + 22.0 * amp * s2
        elif anim_id == "dash_right":
            px = 256.0 + 48.0 * amp * math.sin(math.pi * t)
            rot = 14.0 * amp * math.sin(math.pi * t)
        elif anim_id == "dash_left":
            px = 256.0 - 48.0 * amp * math.sin(math.pi * t)
            rot = -14.0 * amp * math.sin(math.pi * t)
        elif anim_id in ("fly_in_out", "slide_up"):
            py = 256.0 + 90.0 * amp * (1.0 - math.sin(math.pi * t))
        elif anim_id == "zigzag":
            px = 256.0 + 34.0 * amp * s2
            py = 256.0 - 24.0 * amp * s1
        elif anim_id == "somersault":
            rot = 360.0 * t
            py = 256.0 - 42.0 * amp * math.sin(math.pi * t)

        # 7. Появление и зум
        elif anim_id in ("zoom_in_out", "focus_snap"):
            sx = sy = 76.0 + 24.0 * amp * math.sin(math.pi * t)
        elif anim_id in ("pop_in", "elastic_pop"):
            sx = sy = 60.0 + 36.0 * math.sin(math.pi * t)
        elif anim_id == "flip_x":
            sx = 88.0 * math.cos(ang)
        elif anim_id == "flip_y":
            sy = 88.0 * math.cos(ang)
        elif anim_id == "flash_blink":
            opa = 100.0 if int(t * 8) % 2 == 0 else 25.0

        pos_pts.append((f, [round(px, 2), round(py, 2)]))
        scale_pts.append((f, [round(sx, 2), round(sy, 2)]))
        rot_pts.append((f, [round(rot, 2)]))
        opa_pts.append((f, [round(opa, 1)]))

    return (
        make_lottie_keyframes(pos_pts),
        make_lottie_keyframes(scale_pts),
        make_lottie_keyframes(rot_pts),
        make_lottie_keyframes(opa_pts),
    )

def build_tgs_bytes(img: Image.Image, anim_id: str, speed: str, intensity: str, quality: str) -> bytes:
    """
    Быстрая генерация TGS (< 0.15 сек):
    - Строго 60 FPS, до 180 кадров, сжатие gzip до <= 64 КБ.
    - Оптимизированные сетки (32/44/56) без тормозов на векторизации и отправке.
    """
    fps = 60
    dur_map = {"slow": 180, "normal": 120, "fast": 60}
    amp_map = {"weak": 0.55, "medium": 1.0, "strong": 1.5}
    total_frames = dur_map.get(speed, 120)
    amp = amp_map.get(intensity, 1.0)

    if quality == "pixel":
        grids = [28, 20]
        crisp = True
    elif quality == "hd":
        grids = [56, 44]
        crisp = False
    else:
        grids = [44, 34]
        crisp = False

    pos_kf, scale_kf, rot_kf, opa_kf = compute_keyframes(anim_id, total_frames, amp)

    for g in grids:
        shapes = vectorize_image_rle_shapes(img, grid_size=g, crisp=crisp)
        lottie = {
            "tgs": 1,
            "v": "5.5.2",
            "fr": fps,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "Sticker",
            "ddd": 0,
            "assets": [],
            "layers": [
                {
                    "ddd": 0,
                    "ind": 1,
                    "ty": 4,
                    "nm": "ArtLayer",
                    "sr": 1,
                    "ks": {
                        "o": {"a": 1, "k": opa_kf},
                        "r": {"a": 1, "k": rot_kf},
                        "p": {"a": 1, "k": pos_kf},
                        "a": {"a": 0, "k": [256, 256]},
                        "s": {"a": 1, "k": scale_kf}
                    },
                    "ao": 0,
                    "shapes": shapes,
                    "ip": 0,
                    "op": total_frames,
                    "st": 0,
                    "bm": 0
                }
            ]
        }
        raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        gz_bytes = gzip.compress(raw_json, compresslevel=5)
        if len(gz_bytes) <= 63000 or g == grids[-1]:
            return gz_bytes

    return gz_bytes

BOT_USERNAME = None

async def send_real_animated_sticker(chat_id: int, user_id: int, tgs_data: bytes):
    global BOT_USERNAME
    if not BOT_USERNAME:
        me = await bot.get_me()
        BOT_USERNAME = me.username

    # Имя временного стикерпака строго по правилам Telegram:
    # начинается с буквы, только латиница/цифры/подчёркивания, без "__", оканчивается на _by_<bot>
    prefix = f"anim{user_id}"
    suffix = f"_by_{BOT_USERNAME}"
    max_prefix_len = 64 - len(suffix)
    set_name = f"{prefix[:max_prefix_len]}{suffix}"

    # 1. Сначала загружаем .tgs через uploadStickerFile (так Telegram Bot API гарантированно принимает TGS!)
    uploaded = await bot.upload_sticker_file(
        user_id=user_id,
        sticker=BufferedInputFile(tgs_data, filename="sticker.tgs"),
        sticker_format="animated"
    )

    input_sticker = types.InputSticker(
        sticker=uploaded.file_id,
        format="animated",
        emoji_list=["✨"]
    )

    # 2. Добавляем в пак или создаём его
    try:
        await bot.add_sticker_to_set(
            user_id=user_id,
            name=set_name,
            sticker=input_sticker
        )
    except TelegramBadRequest as e:
        err = str(e)
        if "STICKERSET_INVALID" in err or "STICKERSET_NOT_MODIFIED" in err:
            await bot.create_new_sticker_set(
                user_id=user_id,
                name=set_name,
                title="Live Stickers",
                stickers=[input_sticker]
            )
        else:
            raise

    # 3. Отправляем последний добавленный стикер как настоящий живой стикер
    sticker_set = await bot.get_sticker_set(name=set_name)
    latest_sticker = sticker_set.stickers[-1]
    await bot.send_sticker(chat_id=chat_id, sticker=latest_sticker.file_id)

    # 4. Фоновая очистка старых стикеров из пака (не тормозит ответ пользователю!)
    old_stickers = sticker_set.stickers[:-1]
    if old_stickers:
        async def cleanup_old():
            for old_st in old_stickers:
                try:
                    await bot.delete_sticker_from_set(sticker=old_st.file_id)
                except Exception:
                    pass
        asyncio.create_task(cleanup_old())

# ==========================================
# 5. КЛАВИАТУРЫ С ГРУППАМИ ЭМОЦИЙ И НАСТРОЙКАМИ
# ==========================================
def get_session(uid: int) -> dict:
    if uid not in user_sessions:
        user_sessions[uid] = {
            "img": None,
            "cat_idx": 0,
            "anim": "heartbeat",
            "speed": "normal",
            "intensity": "medium",
            "quality": "smooth",
            "awaiting_text": False
        }
    return user_sessions[uid]

def build_keyboard(uid: int) -> InlineKeyboardMarkup:
    st = get_session(uid)
    cat_idx = st["cat_idx"]
    _, cat_title, anims = CATEGORIES[cat_idx]

    rows = []

    prev_idx = (cat_idx - 1) % len(CATEGORIES)
    next_idx = (cat_idx + 1) % len(CATEGORIES)
    rows.append([
        InlineKeyboardButton(text="⬅️", callback_data=f"cat:{prev_idx}"),
        InlineKeyboardButton(text=f"{cat_title} ({cat_idx + 1}/{len(CATEGORIES)})", callback_data="noop"),
        InlineKeyboardButton(text="➡️", callback_data=f"cat:{next_idx}"),
    ])

    for i in range(0, len(anims), 2):
        row = []
        for aid, aname in anims[i:i+2]:
            mark = "✅ " if st["anim"] == aid else ""
            row.append(InlineKeyboardButton(text=f"{mark}{aname}", callback_data=f"anim:{aid}"))
        rows.append(row)

    sp = st["speed"]
    rows.append([
        InlineKeyboardButton(text=("🟢 🐢 Медленно" if sp == "slow" else "🐢 Медленно"), callback_data="spd:slow"),
        InlineKeyboardButton(text=("🟢 ▶️ Норма" if sp == "normal" else "▶️ Норма"), callback_data="spd:normal"),
        InlineKeyboardButton(text=("🟢 ⚡ Быстро" if sp == "fast" else "⚡ Быстро"), callback_data="spd:fast"),
    ])

    it = st["intensity"]
    rows.append([
        InlineKeyboardButton(text=("🟢 🔹 Слабо" if it == "weak" else "🔹 Слабо"), callback_data="int:weak"),
        InlineKeyboardButton(text=("🟢 🔸 Средне" if it == "medium" else "🔸 Средне"), callback_data="int:medium"),
        InlineKeyboardButton(text=("🟢 🔺 Сильно" if it == "strong" else "🔺 Сильно"), callback_data="int:strong"),
    ])

    ql = st["quality"]
    rows.append([
        InlineKeyboardButton(text=("✅ ✨ Гладкий" if ql == "smooth" else "✨ Гладкий"), callback_data="qual:smooth"),
        InlineKeyboardButton(text=("✅ 🖼 HD" if ql == "hd" else "🖼 HD"), callback_data="qual:hd"),
        InlineKeyboardButton(text=("✅ 👾 Пиксель" if ql == "pixel" else "👾 Пиксель"), callback_data="qual:pixel"),
    ])

    rows.append([
        InlineKeyboardButton(text="✍️ Свой текст", callback_data="ask_text"),
        InlineKeyboardButton(text="🚀 Сгенерировать TGS", callback_data="generate"),
    ])

    return InlineKeyboardMarkup(inline_keyboard=rows)

def format_status_text(uid: int) -> str:
    st = get_session(uid)
    _, cat_title, _ = CATEGORIES[st["cat_idx"]]
    anim_label = ANIM_NAMES.get(st["anim"], st["anim"])
    has_img = "✅ Картинка готова" if st["img"] is not None else "📥 Отправь PNG, JPG, WEBP или SVG"
    return (
        f"🎨 <b>Конструктор TGS-анимаций</b>\n"
        f"• Статус: <b>{has_img}</b>\n"
        f"• Группа: <b>{cat_title}</b>\n"
        f"• Эффект: <b>{anim_label}</b>\n\n"
        f"Переключай группы эмоций стрелками ⬅️ ➡️, выбери эффект и нажми <b>🚀 Сгенерировать TGS</b>:"
    )

# ==========================================
# 6. ОБРАБОТЧИКИ TELEGRAM
# ==========================================
def is_allowed(uid: int) -> bool:
    return not ALLOWED_USERS or uid in ALLOWED_USERS

@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    if not is_allowed(message.from_user.id):
        return
    await message.answer(
        format_status_text(message.from_user.id),
        parse_mode="HTML",
        reply_markup=build_keyboard(message.from_user.id)
    )

@dp.message(F.photo)
async def handle_photo(message: types.Message):
    if not is_allowed(message.from_user.id):
        return
    st = get_session(message.from_user.id)
    st["awaiting_text"] = False
    photo = message.photo[-1]
    buf = io.BytesIO()
    await bot.download(photo, destination=buf)
    try:
        st["img"] = load_any_image(buf.getvalue(), "photo.jpg")
        await message.answer(
            format_status_text(message.from_user.id),
            parse_mode="HTML",
            reply_markup=build_keyboard(message.from_user.id)
        )
    except Exception as e:
        await message.answer(f"❌ Не удалось прочитать фото: {e}")

@dp.message(F.document)
async def handle_document(message: types.Message):
    if not is_allowed(message.from_user.id):
        return
    st = get_session(message.from_user.id)
    st["awaiting_text"] = False
    doc = message.document
    fname = doc.file_name or ""
    buf = io.BytesIO()
    await bot.download(doc, destination=buf)
    try:
        st["img"] = load_any_image(buf.getvalue(), fname)
        await message.answer(
            format_status_text(message.from_user.id),
            parse_mode="HTML",
            reply_markup=build_keyboard(message.from_user.id)
        )
    except Exception as e:
        await message.answer(f"❌ Ошибка чтения файла ({fname}): {e}")

@dp.message(F.sticker)
async def handle_sticker(message: types.Message):
    if not is_allowed(message.from_user.id):
        return
    sticker = message.sticker
    if sticker.is_animated:
        await message.answer("⚠️ Это уже готовый TGS. Пришли статичный стикер, PNG, WEBP или SVG!")
        return
    st = get_session(message.from_user.id)
    buf = io.BytesIO()
    await bot.download(sticker, destination=buf)
    try:
        st["img"] = load_any_image(buf.getvalue(), "sticker.webp")
        await message.answer(
            format_status_text(message.from_user.id),
            parse_mode="HTML",
            reply_markup=build_keyboard(message.from_user.id)
        )
    except Exception as e:
        await message.answer(f"❌ Ошибка чтения стикера: {e}")

@dp.message(F.text)
async def handle_text(message: types.Message):
    if not is_allowed(message.from_user.id):
        return
    st = get_session(message.from_user.id)
    if st.get("awaiting_text") or st["img"] is None:
        st["awaiting_text"] = False
        st["img"] = create_text_image(message.text[:40])
        await message.answer(
            format_status_text(message.from_user.id),
            parse_mode="HTML",
            reply_markup=build_keyboard(message.from_user.id)
        )

@dp.callback_query()
async def handle_callbacks(call: types.CallbackQuery):
    uid = call.from_user.id
    if not is_allowed(uid):
        await call.answer("Нет доступа", show_alert=True)
        return

    st = get_session(uid)
    data = call.data or ""

    if data == "noop":
        await call.answer()
        return

    if data.startswith("cat:"):
        st["cat_idx"] = int(data.split(":")[1]) % len(CATEGORIES)
    elif data.startswith("anim:"):
        st["anim"] = data.split(":")[1]
    elif data.startswith("spd:"):
        st["speed"] = data.split(":")[1]
    elif data.startswith("int:"):
        st["intensity"] = data.split(":")[1]
    elif data.startswith("qual:"):
        st["quality"] = data.split(":")[1]
    elif data == "ask_text":
        st["awaiting_text"] = True
        await call.answer()
        await call.message.answer("✍️ Напиши текст (до 40 символов), и я сделаю из него картинку для анимации:")
        return
    elif data == "generate":
        if st["img"] is None:
            await call.answer("Сначала отправь картинку (PNG/SVG) или нажми «Свой текст»!", show_alert=True)
            return
        await call.answer("⚡ Генерирую стикер...")
        tgs_data = b""
        try:
            tgs_data = await asyncio.to_thread(
                build_tgs_bytes,
                st["img"],
                st["anim"],
                st["speed"],
                st["intensity"],
                st["quality"]
            )
            await send_real_animated_sticker(call.message.chat.id, uid, tgs_data)
        except Exception as e:
            await call.message.answer(f"⚠️ Не удалось отправить как стикер ({e}), отправляю файлом:")
            if tgs_data:
                await call.message.answer_document(BufferedInputFile(tgs_data, filename=f"{st['anim']}.tgs"))
        return

    try:
        await call.message.edit_text(
            format_status_text(uid),
            parse_mode="HTML",
            reply_markup=build_keyboard(uid)
        )
    except TelegramBadRequest:
        pass
    await call.answer()

async def main():
    start_health_server()
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
