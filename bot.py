import os
import io
import json
import gzip
import math
import time
import threading
import urllib.request
from http.server import HTTPServer, BaseHTTPRequestHandler
from PIL import Image, ImageFilter

try:
    import cairosvg
except Exception:
    cairosvg = None

# ==========================================
# 1. HTTP-ПОРТ ДЛЯ RENDER
# ==========================================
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

start_health_server()

# ==========================================
# 2. КОНФИГУРАЦИЯ И ЭФФЕКТЫ
# ==========================================
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
DEFAULT_ALLOWED = {473133388, 6829293240}
env_users = os.environ.get("ALLOWED_USERS", "").strip()
if env_users:
    for uid in env_users.split(","):
        if uid.strip().isdigit():
            DEFAULT_ALLOWED.add(int(uid.strip()))

ALLOWED_USERS = DEFAULT_ALLOWED
USER_IMAGES = {}

STANDARD_EFFECTS = [
    ("pulse", "💓 Пульс"), ("bounce", "🏀 Прыжок"), ("spin", "🌀 Вращение"),
    ("shake", "🫨 Тряска"), ("float", "🎈 Парение"), ("jelly", "🍮 Желе"),
    ("pendulum", "🔔 Маятник"), ("heartbeat", "❤️ Сердцебиение"), ("wobble", "🥴 Покачивание"),
    ("zoom_in", "🔍 Наезд"), ("zoom_out", "🔭 Отдаление"), ("swing", "🪢 Качели"),
    ("tada", "🎉 Та-дам!"), ("rubber", "🧶 Резинка"), ("jello_h", "🌊 Волна по X"),
    ("jello_v", "🌋 Волна по Y"), ("flip_h", "🪞 Отражение X"), ("flip_v", "🙃 Отражение Y"),
    ("pop", "💥 Всплытие"), ("drop", "⬇️ Падение"), ("rise", "⬆️ Взлёт"),
    ("slide_l", "⬅️ Выезд слева"), ("slide_r", "➡️ Выезд справа"), ("spin_pulse", "💫 Вихрь-пульс"),
    ("twist", "🌪 Скручивание"), ("dance", "💃 Танец"), ("vibrate", "📳 Вибрация"),
    ("glitch", "👾 Глитч"), ("blink", "✨ Мерцание"), ("fade_pulse", "👻 Призрак"),
    ("breathe", "🧘 Дыхание"), ("nod", "🙂 Кивок"), ("headshake", "🙅 Нет-нет"),
    ("hop", "🐇 Подскок"), ("roll", "🛞 Перекат"), ("orbit", "🪐 Орбита"),
    ("figure8", "♾ Восьмёрка"), ("zigzag", "⚡ Зигзаг"), ("spiral", "🐚 Спираль"),
    ("spring", "🌀 Пружина"), ("squash", "🥞 Сплющивание"), ("stretch", "🦒 Вытягивание"),
    ("tilt_l", "↖️ Наклон влево"), ("tilt_r", "↗️ Наклон вправо"), ("drunk", "🍻 Шатание"),
    ("alarm", "⏰ Будильник"), ("rocket", "🚀 Ракета"), ("ufo", "🛸 НЛО"),
    ("phantom", "🌫 Растворение"), ("party", "🥳 Вечеринка"),
]

EMOTION_EFFECTS = [
    ("emo_anger", "😡 Злость"), ("emo_excitement", "😬 Волнение"), ("emo_fear", "😱 Страх"),
    ("emo_joy", "😄 Радость"), ("emo_sadness", "😢 Грусть"), ("emo_surprise", "😲 Удивление"),
    ("emo_fatigue", "😩 Усталость"), ("emo_impatience", "😤 Нетерпение"), ("emo_shyness", "😳 Смущение"),
    ("emo_pride", "😎 Гордость"), ("emo_disgust", "🤢 Отвращение"), ("emo_boredom", "🥱 Скука"),
    ("emo_panic", "🤯 Паника"), ("emo_relief", "😮‍💨 Облегчение"), ("emo_curiosity", "🧐 Любопытство"),
    ("emo_suspicion", "🤨 Подозрительность"), ("emo_resolve", "😠 Решимость"), ("emo_offense", "😒 Обида"),
    ("emo_confusion", "😵‍💫 Растерянность"), ("emo_delight", "🤩 Восторг"),
]

ALL_EFFECTS = {eid: ("std", lbl) for eid, lbl in STANDARD_EFFECTS}
for eid, lbl in EMOTION_EFFECTS:
    ALL_EFFECTS[eid] = ("emo", lbl)

# ==========================================
# 3. УНИВЕРСАЛЬНЫЙ ВЕКТОРИЗАТОР (ЯДРА ЦВЕТОВ + ГЛАДКИЕ КОСЫЕ ЛИНИИ)
# ==========================================
def is_transitional_mix(rgb, core_palette):
    r, g, b = rgb
    n = len(core_palette)
    for i in range(n):
        r1, g1, b1 = core_palette[i]
        for j in range(i + 1, n):
            r2, g2, b2 = core_palette[j]
            vx, vy, vz = r2 - r1, g2 - g1, b2 - b1
            len2 = vx * vx + vy * vy + vz * vz
            if len2 < 1800:
                continue
            wx, wy, wz = r - r1, g - g1, b - b1
            t = (wx * vx + wy * vy + wz * vz) / float(len2)
            if 0.05 < t < 0.95:
                px, py, pz = r1 + t * vx, g1 + t * vy, b1 + t * vz
                dist2 = (r - px) ** 2 + (g - py) ** 2 + (b - pz) ** 2
                if dist2 < 1600:
                    return True
    return False

def extract_core_palette(core_counts, dist_sq_thresh=1800):
    clusters = []
    for rgb, cnt in sorted(core_counts.items(), key=lambda x: x[1], reverse=True):
        placed = False
        for cl in clusters:
            cr, cg, cb = cl["rgb"]
            d2 = (rgb[0] - cr) ** 2 + (rgb[1] - cg) ** 2 + (rgb[2] - cb) ** 2
            if d2 <= dist_sq_thresh:
                tot = cl["count"] + cnt
                cl["rgb"] = (
                    int(round((cr * cl["count"] + rgb[0] * cnt) / tot)),
                    int(round((cg * cl["count"] + rgb[1] * cnt) / tot)),
                    int(round((cb * cl["count"] + rgb[2] * cnt) / tot)),
                )
                cl["count"] = tot
                placed = True
                break
        if not placed:
            clusters.append({"rgb": rgb, "count": cnt})

    sorted_cl = sorted(clusters, key=lambda x: x["count"], reverse=True)
    core_pal = []
    for cl in sorted_cl:
        rgb = cl["rgb"]
        if len(core_pal) >= 2 and is_transitional_mix(rgb, core_pal):
            continue
        core_pal.append(rgb)
    return core_pal if core_pal else [sorted_cl[0]["rgb"]]

def clean_grid_majority(grid, gw, gh, passes=4):
    cur = [row[:] for row in grid]
    for _ in range(passes):
        nxt = [row[:] for row in cur]
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                c = cur[y][x]
                if c is None:
                    continue
                counts = {}
                same_4 = 0
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nc = cur[y + dy][x + dx]
                    if nc is not None:
                        counts[nc] = counts.get(nc, 0) + 1
                        if nc == c:
                            same_4 += 1
                if same_4 <= 1 and counts:
                    best_c, best_w = max(counts.items(), key=lambda item: item[1])
                    if best_w >= 3:
                        nxt[y][x] = best_c
        cur = nxt
    return cur

def dilate_mask_4(mask, w, h):
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                if y > 0: out[y - 1][x] = 1
                if y + 1 < h: out[y + 1][x] = 1
                if x > 0: out[y][x - 1] = 1
                if x + 1 < w: out[y][x + 1] = 1
    return out

def rdp_simplify(points, epsilon):
    if len(points) < 3:
        return points
    start, end = points[0], points[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    norm = math.hypot(dx, dy)
    max_dist, index = -1.0, -1
    for i in range(1, len(points) - 1):
        px, py = points[i]
        dist = math.hypot(px - start[0], py - start[1]) if norm == 0 else abs(dy * px - dx * py + end[0] * start[1] - end[1] * start[0]) / norm
        if dist > max_dist:
            max_dist, index = dist, i
    if max_dist > epsilon:
        return rdp_simplify(points[:index + 1], epsilon)[:-1] + rdp_simplify(points[index:], epsilon)
    return [start, end]

def simplify_closed_polygon(poly, epsilon):
    if len(poly) < 4:
        return poly
    p0 = poly[0]
    split_idx = max(range(1, len(poly)), key=lambda i: math.hypot(poly[i][0] - p0[0], poly[i][1] - p0[1]))
    if split_idx == 0:
        return poly
    p1 = rdp_simplify(poly[:split_idx + 1], epsilon)
    p2 = rdp_simplify(poly[split_idx:] + [p0], epsilon)
    res = p1[:-1] + p2[:-1]
    return res if len(res) >= 3 else poly

def laplacian_smooth_closed(pts, iterations=6, alpha=0.45):
    """Усиленное сглаживание (6 проходов) для выравнивания ступенек на косых линиях."""
    res = list(pts)
    for _ in range(iterations):
        n = len(res)
        if n < 4:
            break
        nxt = []
        for i in range(n):
            p_prev = res[(i - 1) % n]
            p0 = res[i]
            p_next = res[(i + 1) % n]

            v1x, v1y = p0[0] - p_prev[0], p0[1] - p_prev[1]
            v2x, v2y = p_next[0] - p0[0], p_next[1] - p0[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)

            is_corner = False
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < 0.15:
                    is_corner = True

            if is_corner:
                nxt.append(p0)
            else:
                mx = 0.5 * (p_prev[0] + p_next[0])
                my = 0.5 * (p_prev[1] + p_next[1])
                nxt.append((p0[0] * (1.0 - alpha) + mx * alpha, p0[1] * (1.0 - alpha) + my * alpha))
        res = nxt
    return res

def extract_contours(mask, w, h, scale_x, scale_y, off_x, off_y, epsilon=0.80):
    segments = {}
    def add_seg(p1, p2):
        if p1 != p2:
            segments.setdefault(p1, []).append(p2)

    for y in range(h + 1):
        for x in range(w + 1):
            tl = 1 if (x > 0 and y > 0 and mask[y - 1][x - 1]) else 0
            tr = 1 if (x < w and y > 0 and mask[y - 1][x]) else 0
            br = 1 if (x < w and y < h and mask[y][x]) else 0
            bl = 1 if (x > 0 and y < h and mask[y][x - 1]) else 0
            idx = (tl << 3) | (tr << 2) | (br << 1) | bl
            if idx == 0 or idx == 15:
                continue

            top, right, bottom, left = (2*x+1, 2*y), (2*x+2, 2*y+1), (2*x+1, 2*y+2), (2*x, 2*y+1)
            if idx == 1: add_seg(left, bottom)
            elif idx == 2: add_seg(bottom, right)
            elif idx == 3: add_seg(left, right)
            elif idx == 4: add_seg(right, top)
            elif idx == 5: add_seg(left, top); add_seg(right, bottom)
            elif idx == 6: add_seg(bottom, top)
            elif idx == 7: add_seg(left, top)
            elif idx == 8: add_seg(top, left)
            elif idx == 9: add_seg(top, bottom)
            elif idx == 10: add_seg(top, right); add_seg(bottom, left)
            elif idx == 11: add_seg(top, right)
            elif idx == 12: add_seg(right, left)
            elif idx == 13: add_seg(right, bottom)
            elif idx == 14: add_seg(bottom, left)

    polygons = []
    while segments:
        start = next(iter(segments))
        chain = [start]
        curr = start
        while True:
            nxt_list = segments.get(curr)
            if not nxt_list:
                break
            nxt = nxt_list.pop()
            if not nxt_list:
                del segments[curr]
            if nxt == start:
                break
            chain.append(nxt)
            curr = nxt
            if len(chain) > 30000:
                break

        if len(chain) >= 6:
            pts = [((p[0] - 1) * 0.5, (p[1] - 1) * 0.5) for p in chain]
            pts = laplacian_smooth_closed(pts, iterations=6, alpha=0.45)
            pts = simplify_closed_polygon(pts, epsilon)
            if len(pts) >= 3:
                scaled = [[round(off_x + px * scale_x, 1), round(off_y + py * scale_y, 1)] for px, py in pts]
                polygons.append(scaled)
    return polygons

def vectorize_high_quality(img_bytes, grid_size=440, max_colors=16, epsilon=0.80):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

    w0, h0 = im.size
    if w0 == 0 or h0 == 0:
        return []

    up_scale = max(1.0, 640.0 / max(w0, h0))
    if up_scale > 1.05:
        im = im.resize((int(w0 * up_scale), int(h0 * up_scale)), Image.Resampling.BICUBIC)

    r_ch, g_ch, b_ch, a_ch = im.split()
    a_ch = a_ch.filter(ImageFilter.GaussianBlur(radius=1.0))
    a_ch = a_ch.point(lambda p: 255 if p >= 145 else 0)
    im = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))

    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)

    orig_w, orig_h = im.size
    if orig_w == 0 or orig_h == 0:
        return []

    target_max = 468.0
    fit_scale = min(target_max / orig_w, target_max / orig_h)
    final_w, final_h = orig_w * fit_scale, orig_h * fit_scale
    off_x, off_y = (512.0 - final_w) / 2.0, (512.0 - final_h) / 2.0

    g_scale = min(grid_size / orig_w, grid_size / orig_h)
    gw, gh = max(24, int(round(orig_w * g_scale))), max(24, int(round(orig_h * g_scale)))

    small = im.resize((gw, gh), Image.Resampling.NEAREST)
    _, _, _, sa = small.split()

    rgb_clean = small.convert("RGB")
    quantized = rgb_clean.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal_raw = quantized.getpalette()
    q_pixels = list(quantized.getdata())
    a_pixels = list(sa.getdata())

    # 5x5 однородное ядро (25 пикселей одного цвета) — гарантированно исключает любые пограничные ореолы
    core_counts = {}
    all_counts = {}
    for y in range(gh):
        for x in range(gw):
            idx_p = y * gw + x
            if a_pixels[idx_p] < 128:
                continue
            c_idx = q_pixels[idx_p]
            rgb = (pal_raw[c_idx * 3], pal_raw[c_idx * 3 + 1], pal_raw[c_idx * 3 + 2])
            all_counts[rgb] = all_counts.get(rgb, 0) + 1

            if 1 < x < gw - 2 and 1 < y < gh - 2:
                is_core = True
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        p_idx = (y + dy) * gw + (x + dx)
                        if a_pixels[p_idx] < 128 or q_pixels[p_idx] != c_idx:
                            is_core = False
                            break
                    if not is_core:
                        break
                if is_core:
                    core_counts[rgb] = core_counts.get(rgb, 0) + 1

    base_counts = core_counts if core_counts else all_counts
    if not base_counts:
        return []

    palette = extract_core_palette(base_counts, dist_sq_thresh=1800)

    def nearest_pal_idx(r, g, b):
        best_i, best_d = 0, 9999999
        for i, (pr, pg, pb) in enumerate(palette):
            d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    grid = [[None] * gw for _ in range(gh)]
    for y in range(gh):
        for x in range(gw):
            idx_p = y * gw + x
            if a_pixels[idx_p] >= 128:
                c_idx = q_pixels[idx_p]
                grid[y][x] = nearest_pal_idx(pal_raw[c_idx * 3], pal_raw[c_idx * 3 + 1], pal_raw[c_idx * 3 + 2])

    grid = clean_grid_majority(grid, gw, gh, passes=4)

    used_indices = {}
    for y in range(gh):
        for x in range(gw):
            c_idx = grid[y][x]
            if c_idx is not None:
                used_indices[c_idx] = used_indices.get(c_idx, 0) + 1

    if not used_indices:
        return []

    min_area = max(8, int(gw * gh * 0.0012))
    sorted_colors = sorted(
        [(c, cnt) for c, cnt in used_indices.items() if cnt >= min_area],
        key=lambda item: item[1],
        reverse=True
    )

    scale_x = final_w / gw
    scale_y = final_h / gh
    shapes_items = []

    all_foreground_mask = [[1 if grid[y][x] is not None else 0 for x in range(gw)] for y in range(gh)]

    layers_to_build = []
    for layer_order, (c_idx, _) in enumerate(sorted_colors):
        if layer_order == 0:
            layers_to_build.append((c_idx, all_foreground_mask))
        else:
            raw_mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
            expanded_mask = dilate_mask_4(raw_mask, gw, gh)
            layers_to_build.append((c_idx, expanded_mask))

    for c_idx, mask in reversed(layers_to_build):
        polys = extract_contours(mask, gw, gh, scale_x, scale_y, off_x, off_y, epsilon=epsilon)
        if not polys:
            continue

        group_items = []
        for poly in polys:
            n = len(poly)
            if n < 3:
                continue
            group_items.append({
                "ty": "sh",
                "ks": {"a": 0, "k": {"c": True, "v": poly, "i": [[0, 0]] * n, "o": [[0, 0]] * n}}
            })

        if group_items:
            r, g, b = palette[c_idx]
            color_norm = [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]
            group_items.append({
                "ty": "fl",
                "c": {"a": 0, "k": color_norm},
                "o": {"a": 0, "k": 100},
                "r": 1
            })
            group_items.append({
                "ty": "tr",
                "p": {"a": 0, "k": [0, 0]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [100, 100]},
                "r": {"a": 0, "k": 0},
                "o": {"a": 0, "k": 100}
            })
            shapes_items.append({"ty": "gr", "it": group_items})

    return shapes_items

# ==========================================
# 4. АНИМАЦИЯ LOTTIE (.TGS, 60 FPS)
# ==========================================
def clamp_to_canvas(px, py, sx, sy, rot_deg, base_radius=234.0, margin=10.0):
    rad = math.radians(abs(rot_deg))
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    rx = base_radius * (abs(sx) / 100.0)
    ry = base_radius * (abs(sy) / 100.0)
    half_w, half_h = rx * c + ry * s, rx * s + ry * c

    limit = 256.0 - margin
    if half_w > limit and half_w > 0:
        k = limit / half_w
        sx *= k; sy *= k; half_w *= k; half_h *= k
    if half_h > limit and half_h > 0:
        k = limit / half_h
        sx *= k; sy *= k; half_w *= k; half_h *= k

    min_x, max_x = margin + half_w, 512.0 - margin - half_w
    min_y, max_y = margin + half_h, 512.0 - margin - half_h
    px = max(min_x, min(max_x, px)) if min_x <= max_x else 256.0
    py = max(min_y, min(max_y, py)) if min_y <= max_y else 256.0
    return px, py, sx, sy

def build_keyframes(effect_id, total_frames=120):
    steps = 40
    pos_kf, scale_kf, rot_kf, op_kf = [], [], [], []

    for i in range(steps + 1):
        t = int(round(i * total_frames / steps))
        p = i / steps
        ang = 2.0 * math.pi * p
        px, py, sx, sy, rot, op = 256.0, 256.0, 100.0, 100.0, 0.0, 100.0

        if effect_id == "pulse":
            sx = sy = 100.0 + 14.0 * math.sin(ang * 2)
        elif effect_id == "bounce":
            py = 256.0 - 42.0 * abs(math.sin(ang * 2))
            sq = math.cos(ang * 4)
            sx, sy = 100.0 + 11.0 * sq, 100.0 - 11.0 * sq
        elif effect_id == "spin":
            rot, sx, sy = 360.0 * p, 88.0, 88.0
        elif effect_id == "shake":
            px, rot = 256.0 + 24.0 * math.sin(ang * 8), 7.0 * math.sin(ang * 8)
        elif effect_id == "float":
            py, rot = 256.0 + 26.0 * math.sin(ang), 6.0 * math.cos(ang)
        elif effect_id == "jelly":
            sx, sy = 100.0 + 18.0 * math.sin(ang * 3), 100.0 - 18.0 * math.sin(ang * 3)
        elif effect_id == "pendulum":
            rot, px = 24.0 * math.sin(ang * 2), 256.0 + 16.0 * math.sin(ang * 2)
        elif effect_id == "heartbeat":
            beat = math.exp(-((p * 2 % 1 - 0.25) ** 2) / 0.01) + 0.65 * math.exp(-((p * 2 % 1 - 0.45) ** 2) / 0.01)
            sx = sy = 96.0 + 18.0 * beat
        elif effect_id == "wobble":
            px, rot = 256.0 + 28.0 * math.sin(ang * 2), 16.0 * math.sin(ang * 2)
        elif effect_id == "zoom_in":
            sx = sy = 78.0 + 28.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "zoom_out":
            sx = sy = 108.0 - 28.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "swing":
            rot, px = 22.0 * math.sin(ang), 256.0 + 24.0 * math.sin(ang)
        elif effect_id == "tada":
            sx = sy = 98.0 + 14.0 * math.sin(ang * 2)
            rot = 15.0 * math.sin(ang * 6)
        elif effect_id == "rubber":
            sx, sy = 100.0 + 24.0 * math.sin(ang * 2), 100.0 - 20.0 * math.sin(ang * 2)
        elif effect_id == "jello_h":
            px, sx = 256.0 + 30.0 * math.sin(ang * 3), 100.0 + 14.0 * math.cos(ang * 3)
        elif effect_id == "jello_v":
            py, sy = 256.0 + 30.0 * math.sin(ang * 3), 100.0 + 14.0 * math.cos(ang * 3)
        elif effect_id == "flip_h":
            sx = 100.0 * math.cos(ang)
            if abs(sx) < 6: sx = 6.0 if sx >= 0 else -6.0
        elif effect_id == "flip_v":
            sy = 100.0 * math.cos(ang)
            if abs(sy) < 6: sy = 6.0 if sy >= 0 else -6.0
        elif effect_id == "pop":
            sx = sy = 98.0 + 22.0 * math.sin(ang * 2) * math.exp(-p * 1.4)
        elif effect_id == "drop":
            py = 256.0 - 52.0 * abs(math.cos(ang))
        elif effect_id == "rise":
            py = 256.0 + 48.0 * math.cos(ang)
        elif effect_id == "slide_l":
            px = 256.0 - 48.0 * math.sin(ang)
        elif effect_id == "slide_r":
            px = 256.0 + 48.0 * math.sin(ang)
        elif effect_id == "spin_pulse":
            rot, sx = 360.0 * p, 86.0 + 14.0 * math.sin(ang * 2)
            sy = sx
        elif effect_id == "twist":
            rot, sx = 28.0 * math.sin(ang * 2), 100.0 + 14.0 * math.cos(ang * 2)
        elif effect_id == "dance":
            px, py, rot = 256.0 + 26.0 * math.sin(ang * 2), 256.0 - 22.0 * abs(math.cos(ang * 2)), 16.0 * math.sin(ang * 2)
        elif effect_id == "vibrate":
            px, py = 256.0 + 14.0 * math.sin(ang * 12), 256.0 + 14.0 * math.cos(ang * 12)
        elif effect_id == "glitch":
            px = 256.0 + (28.0 if (i % 4 == 1) else (-24.0 if i % 6 == 2 else 0.0))
            sx = 112.0 if (i % 5 == 0) else 96.0
        elif effect_id == "blink":
            op = 45.0 + 55.0 * math.cos(ang * 3)
        elif effect_id == "fade_pulse":
            op = 40.0 + 60.0 * (0.5 + 0.5 * math.cos(ang * 2))
            sx = sy = 94.0 + 12.0 * math.sin(ang * 2)
        elif effect_id == "breathe":
            sx = sy = 92.0 + 14.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "nod":
            py, sy = 256.0 + 28.0 * math.sin(ang * 3), 100.0 - 12.0 * math.sin(ang * 3)
        elif effect_id == "headshake":
            px, rot = 256.0 + 28.0 * math.sin(ang * 4), 8.0 * math.sin(ang * 4)
        elif effect_id == "hop":
            py, px = 256.0 - 40.0 * abs(math.sin(ang * 3)), 256.0 + 24.0 * math.sin(ang)
        elif effect_id == "roll":
            px, rot = 256.0 + 40.0 * math.sin(ang), 45.0 * math.sin(ang)
        elif effect_id == "orbit":
            px, py = 256.0 + 30.0 * math.cos(ang), 256.0 + 30.0 * math.sin(ang)
        elif effect_id == "figure8":
            px, py = 256.0 + 36.0 * math.sin(ang), 256.0 + 24.0 * math.sin(ang * 2)
        elif effect_id == "zigzag":
            px, py = 256.0 + 32.0 * math.sin(ang * 2), 256.0 + 26.0 * math.cos(ang * 4)
        elif effect_id == "spiral":
            r = 32.0 * math.sin(ang)
            px, py = 256.0 + r * math.cos(ang * 2), 256.0 + r * math.sin(ang * 2)
        elif effect_id == "spring":
            py = 256.0 + 38.0 * math.sin(ang * 3) * (1.0 - 0.35 * p)
            sy = 100.0 + 18.0 * math.cos(ang * 3)
        elif effect_id == "squash":
            sx = 100.0 + 24.0 * (0.5 - 0.5 * math.cos(ang * 2))
            sy = 100.0 - 22.0 * (0.5 - 0.5 * math.cos(ang * 2))
        elif effect_id == "stretch":
            sx = 100.0 - 20.0 * (0.5 - 0.5 * math.cos(ang * 2))
            sy = 100.0 + 24.0 * (0.5 - 0.5 * math.cos(ang * 2))
        elif effect_id == "tilt_l":
            rot, px = -24.0 * (0.5 - 0.5 * math.cos(ang)), 256.0 - 16.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "tilt_r":
            rot, px = 24.0 * (0.5 - 0.5 * math.cos(ang)), 256.0 + 16.0 * (0.5 - 0.5 * math.cos(ang))
        elif effect_id == "drunk":
            px, py, rot = 256.0 + 30.0 * math.sin(ang), 256.0 + 18.0 * math.cos(ang * 2), 20.0 * math.sin(ang + 0.5)
        elif effect_id == "alarm":
            rot, py = 20.0 * math.sin(ang * 10), 256.0 - 18.0 * abs(math.sin(ang * 5))
        elif effect_id == "rocket":
            py, px = 256.0 - 46.0 * (0.5 - 0.5 * math.cos(ang)), 256.0 + 10.0 * math.sin(ang * 10)
        elif effect_id == "ufo":
            px, py, rot = 256.0 + 38.0 * math.sin(ang), 256.0 + 18.0 * math.sin(ang * 3), 14.0 * math.cos(ang)
        elif effect_id == "phantom":
            op, py = 30.0 + 70.0 * (0.5 + 0.5 * math.cos(ang)), 256.0 - 26.0 * math.sin(ang)
        elif effect_id == "party":
            sx = sy = 96.0 + 16.0 * math.sin(ang * 4)
            rot, py = 18.0 * math.sin(ang * 2), 256.0 - 24.0 * abs(math.sin(ang * 2))
        elif effect_id.startswith("emo_"):
            if effect_id == "emo_anger":
                sw = 0.5 - 0.5 * math.cos(ang)
                px, py = 256.0 + (11.0 + 13.0 * sw) * math.sin(ang * 16), 256.0 + 7.0 * math.cos(ang * 14) - 8.0 * sw
                sx, sy, rot = 100.0 + 14.0 * sw, 100.0 + 11.0 * sw, 6.0 * math.sin(ang * 16)
            elif effect_id == "emo_excitement":
                b = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(ang * 2))
                px, py = 256.0 + 12.0 * b * math.sin(ang * 18), 256.0 + 6.0 * b * math.cos(ang * 15)
                sx, sy, rot = 100.0 - 6.0 * b, 100.0 + 7.0 * b, 5.0 * b * math.sin(ang * 18)
            elif effect_id == "emo_fear":
                crouch = math.sin(ang * 0.5)
                py, sx, sy = 256.0 + 28.0 * crouch, 100.0 + 12.0 * crouch, 100.0 - 18.0 * crouch
                px = 256.0 + 7.0 * math.sin(ang * 18) * crouch
            elif effect_id == "emo_joy":
                bw, sw = abs(math.sin(ang * 3)), math.cos(ang * 6)
                py, sx, sy, rot = 256.0 - 42.0 * bw, 100.0 + 12.0 * sw, 100.0 - 12.0 * sw, 11.0 * math.sin(ang * 3)
            elif effect_id == "emo_sadness":
                d = 0.5 - 0.5 * math.cos(ang)
                py, sx, sy, rot = 256.0 + 34.0 * d, 100.0 + 16.0 * d, 100.0 - 20.0 * d, -12.0 * d
            elif effect_id == "emo_surprise":
                e = math.sin(ang * 0.5) ** 2
                py, sx, sy = 256.0 - 42.0 * e, 100.0 - 14.0 * e, 100.0 + 18.0 * e
            elif effect_id == "emo_fatigue":
                dr, lu = math.sin(ang), math.sin(ang * 2)
                px, py, rot = 256.0 + 26.0 * dr, 256.0 + 22.0 + 10.0 * abs(lu), 15.0 * dr
                sx, sy = 108.0, 88.0
            elif effect_id == "emo_impatience":
                tp = abs(math.sin(ang * 6))
                py, rot = 256.0 - 16.0 * tp, 9.0 * math.sin(ang * 6)
            elif effect_id == "emo_shyness":
                sh = 0.5 - 0.5 * math.cos(ang)
                sx = sy = 100.0 - 20.0 * sh
                px, py, rot = 256.0 - 22.0 * sh, 256.0 + 24.0 * sh, -15.0 * sh
            elif effect_id == "emo_pride":
                pf = 0.5 - 0.5 * math.cos(ang)
                py, sx, sy, rot = 256.0 - 28.0 * pf, 100.0 - 7.0 * pf, 100.0 + 16.0 * pf, -11.0 * pf
            elif effect_id == "emo_disgust":
                e = 0.5 - 0.5 * math.cos(ang)
                px, py, rot = 256.0 - 34.0 * e, 256.0 - 14.0 * e, -20.0 * e
            elif effect_id == "emo_boredom":
                sw = math.sin(ang)
                rot, px, py = 16.0 * sw, 256.0 + 22.0 * sw, 256.0 + 10.0 * abs(sw)
            elif effect_id == "emo_panic":
                px, py, rot = 256.0 + 36.0 * math.sin(ang * 3), 256.0 - 22.0 * abs(math.sin(ang * 6)), 22.0 * math.cos(ang * 3)
            elif effect_id == "emo_relief":
                e = 0.5 - 0.5 * math.cos(ang)
                py, sx, sy = 256.0 + 26.0 * e, 100.0 + 18.0 * e, 100.0 - 18.0 * e
            elif effect_id == "emo_curiosity":
                pk = 0.5 - 0.5 * math.cos(ang)
                px, py, rot = 256.0 + 26.0 * pk, 256.0 - 18.0 * pk, 19.0 * pk
            elif effect_id == "emo_suspicion":
                sq = 0.5 - 0.5 * math.cos(ang)
                px, py, rot = 256.0 + 22.0 * sq, 256.0 - 14.0 * sq, 12.0 * sq
            elif effect_id == "emo_resolve":
                k = math.sin(ang)
                px, rot = 256.0 + 32.0 * k, 16.0 * k
            elif effect_id == "emo_offense":
                k = 0.5 - 0.5 * math.cos(ang)
                px, rot = 256.0 - 26.0 * k, -18.0 * k
            elif effect_id == "emo_confusion":
                rot, px = 18.0 * math.sin(ang * 2), 256.0 + 16.0 * math.sin(ang * 2)
            elif effect_id == "emo_delight":
                jp, sq = abs(math.sin(ang * 3)), math.cos(ang * 6)
                py, sx, sy, rot = 256.0 - 48.0 * jp, 100.0 - 15.0 * jp + 12.0 * sq, 100.0 + 18.0 * jp - 12.0 * sq, 16.0 * math.sin(ang * 3)

        px, py, sx, sy = clamp_to_canvas(px, py, sx, sy, rot)
        pos_kf.append({"t": t, "s": [round(px, 1), round(py, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})
        scale_kf.append({"t": t, "s": [round(sx, 1), round(sy, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})
        rot_kf.append({"t": t, "s": [round(rot, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})
        op_kf.append({"t": t, "s": [round(op, 1)], "i": {"x": [0.5], "y": [1]}, "o": {"x": [0.5], "y": [0]}})

    pos_kf[-1] = {"t": total_frames, "s": pos_kf[0]["s"]}
    scale_kf[-1] = {"t": total_frames, "s": scale_kf[0]["s"]}
    rot_kf[-1] = {"t": total_frames, "s": rot_kf[0]["s"]}
    op_kf[-1] = {"t": total_frames, "s": op_kf[0]["s"]}
    return pos_kf, scale_kf, rot_kf, op_kf

def wrap_lottie_with_effect(base_lottie, effect_id):
    """Оборачивает готовый Lottie JSON в единый контроллер без двоения слоев и без перекрытия кадров."""
    total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)

    orig_w = float(base_lottie.get("w", 512) or 512)
    orig_h = float(base_lottie.get("h", 512) or 512)
    fit_scale = min(468.0 / orig_w, 468.0 / orig_h) * 100.0

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
    used_inds = {lyr.get("ind") for lyr in orig_layers if isinstance(lyr.get("ind"), int)}
    ctrl_ind = (max(used_inds) + 1) if used_inds else 99999

    # Находим все родительские индексы, чтобы не трогать слои-маски/направляющие
    parent_refs = {lyr.get("parent") for lyr in orig_layers if isinstance(lyr.get("parent"), int)}

    for lyr in orig_layers:
        # Привязываем к контроллеру только корневые слои (у которых нет своего parent)
        if "parent" not in lyr or lyr["parent"] is None:
            lyr["parent"] = ctrl_ind

        # Если сам JSON был статичным (или длился меньше 120 кадров), растягиваем его на все 120 кадров,
        # но сохраняем внутреннюю последовательность появления слоев (если это анимация в несколько шагов)
        ip = lyr.get("ip", 0)
        op = lyr.get("op", total_frames)
        orig_op = float(base_lottie.get("op", total_frames) or total_frames)
        if orig_op > 0 and orig_op != total_frames:
            scale_t = total_frames / orig_op
            lyr["ip"] = round(ip * scale_t, 2)
            lyr["op"] = round(op * scale_t, 2)
            if "st" in lyr:
                lyr["st"] = round(lyr["st"] * scale_t, 2)

    ctrl_layer = {
        "ddd": 0,
        "ind": ctrl_ind,
        "ty": 3,
        "nm": "anim_controller",
        "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [round(orig_w / 2.0, 1), round(orig_h / 2.0, 1)]},
            "s": {
                "a": 1,
                "k": [
                    {**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 1), round(kf["s"][1] * fit_scale / 100.0, 1)]}
                    for kf in scale_kf
                ]
            }
        },
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0
    }

    out_lottie = {
        "tgs": 1,
        "v": "5.7.4",
        "fr": 60,
        "ip": 0,
        "op": total_frames,
        "w": 512,
        "h": 512,
        "nm": "sticker",
        "ddd": 0,
        "assets": base_lottie.get("assets", []),
        "layers": [ctrl_layer] + orig_layers
    }
    raw = json.dumps(out_lottie, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)

def generate_tgs(source_entry, effect_id):
    src_type, payload = source_entry
    if src_type == "lottie":
        return wrap_lottie_with_effect(payload, effect_id)

    total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)

    presets = [
        (440, 16, 0.80),
        (380, 12, 0.95),
        (320, 10, 1.10),
        (260, 8,  1.25),
    ]

    best_tgs = None
    for grid_sz, max_c, eps in presets:
        shapes = vectorize_high_quality(payload, grid_size=grid_sz, max_colors=max_c, epsilon=eps)
        lottie = {
            "tgs": 1,
            "v": "5.7.4",
            "fr": 60,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "sticker",
            "ddd": 0,
            "assets": [],
            "layers": [{
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "vector_layer",
                "sr": 1,
                "ks": {
                    "o": {"a": 1, "k": op_kf},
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
            }]
        }
        raw = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(raw, compresslevel=9)
        best_tgs = gz
        if len(gz) <= 61 * 1024:
            break

    return best_tgs

# ==========================================
# 5. TELEGRAM API И МЕНЮ
# ==========================================
def tg_request(method, data=None, files=None):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    if files:
        boundary = f"----WebKitFormBoundary{int(time.time() * 1000)}"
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
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def download_tg_file(file_id):
    info = tg_request("getFile", {"file_id": file_id})
    file_path = info["result"]["file_path"]
    with urllib.request.urlopen(f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}", timeout=30) as resp:
        return resp.read(), file_path

def build_keyboard(cat="std", page=0):
    effects_list = EMOTION_EFFECTS if cat == "emo" else STANDARD_EFFECTS
    badge = "🩷" if cat == "emo" else "🔵"
    per_page = 10
    total_pages = (len(effects_list) + per_page - 1) // per_page
    page = max(0, min(page, total_pages - 1))
    chunk = effects_list[page * per_page:(page + 1) * per_page]

    rows = [[
        {"text": f"🔵 Обычные ({len(STANDARD_EFFECTS)})" + (" •" if cat == "std" else ""), "callback_data": "cat:std:0"},
        {"text": f"🩷 Эмоции ({len(EMOTION_EFFECTS)})" + (" •" if cat == "emo" else ""), "callback_data": "cat:emo:0"},
    ]]
    for i in range(0, len(chunk), 2):
        rows.append([{"text": f"{badge} {lbl}", "callback_data": f"eff:{eid}"} for eid, lbl in chunk[i:i + 2]])

    nav = []
    if page > 0:
        nav.append({"text": "◀️ Назад", "callback_data": f"cat:{cat}:{page - 1}"})
    nav.append({"text": f"{badge} {page + 1}/{total_pages}", "callback_data": "noop"})
    if page < total_pages - 1:
        nav.append({"text": "Вперёд ▶️", "callback_data": f"cat:{cat}:{page + 1}"})
    rows.append(nav)
    return {"inline_keyboard": rows}

def get_menu_text(cat="std"):
    return (
        "✅ Картинка готова! Выберите анимацию:\n\n"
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

            if msg.get("text", "").startswith("/start"):
                tg_request("sendMessage", {
                    "chat_id": chat_id,
                    "text": "👋 Отправьте PNG, WEBP, JPG, SVG, JSON (Lottie) или .TGS стикер — я применю к нему любую из 70 анимаций (60 FPS)."
                })
                return

            file_id, mode = None, None
            if "photo" in msg:
                file_id = msg["photo"][-1]["file_id"]
                mode = "raster"
            elif "document" in msg:
                doc = msg["document"]
                mime = doc.get("mime_type", "").lower()
                fname = doc.get("file_name", "").lower()
                if fname.endswith(".json") or "json" in mime:
                    file_id, mode = doc["file_id"], "json"
                elif fname.endswith(".tgs") or "tgsticker" in mime:
                    file_id, mode = doc["file_id"], "tgs"
                elif fname.endswith(".svg") or "svg" in mime:
                    file_id, mode = doc["file_id"], "svg"
                elif mime.startswith("image/") or fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
                    file_id, mode = doc["file_id"], "raster"
            elif "sticker" in msg:
                stk = msg["sticker"]
                if stk.get("is_animated"):
                    file_id, mode = stk["file_id"], "tgs"
                elif not stk.get("is_video"):
                    file_id, mode = stk["file_id"], "raster"

            if file_id:
                wait_msg = tg_request("sendMessage", {"chat_id": chat_id, "text": "⏳ Обрабатываю..."})
                raw_bytes, fpath = download_tg_file(file_id)
                fpath_l = fpath.lower()

                if mode == "json" or fpath_l.endswith(".json"):
                    lottie_obj = json.loads(raw_bytes.decode("utf-8"))
                    USER_IMAGES[uid] = ("lottie", lottie_obj)
                elif mode == "tgs" or fpath_l.endswith(".tgs"):
                    lottie_obj = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
                    USER_IMAGES[uid] = ("lottie", lottie_obj)
                elif mode == "svg" or fpath_l.endswith(".svg"):
                    if cairosvg is None:
                        tg_request("editMessageText", {
                            "chat_id": chat_id,
                            "message_id": wait_msg["result"]["message_id"],
                            "text": "❌ SVG не поддерживается на сервере (нет cairosvg). Отправьте PNG или JSON."
                        })
                        return
                    png_bytes = cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
                    USER_IMAGES[uid] = ("raster", png_bytes)
                else:
                    USER_IMAGES[uid] = ("raster", raw_bytes)

                tg_request("editMessageText", {
                    "chat_id": chat_id,
                    "message_id": wait_msg["result"]["message_id"],
                    "text": get_menu_text("std"),
                    "reply_markup": build_keyboard("std", 0)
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
            if data.startswith("cat:"):
                _, cat, page_str = data.split(":", 2)
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id})
                tg_request("editMessageText", {
                    "chat_id": chat_id, "message_id": msg_id,
                    "text": get_menu_text(cat), "reply_markup": build_keyboard(cat, int(page_str))
                })
                return
            if data.startswith("eff:"):
                eff_id = data.split(":", 1)[1]
                if uid not in USER_IMAGES:
                    tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "⚠️ Сначала отправьте картинку!", "show_alert": True})
                    return
                tg_request("answerCallbackQuery", {"callback_query_id": cq_id, "text": "🎬 Создаю .TGS стикер..."})
                tgs_bytes = generate_tgs(USER_IMAGES[uid], eff_id)
                kb_size = len(tgs_bytes) / 1024.0
                cat_id, eff_label = ALL_EFFECTS.get(eff_id, ("std", eff_id))
                cat_badge = "🩷 Эмоция" if cat_id == "emo" else "🔵 Обычный"

                tg_request("sendSticker", data={"chat_id": chat_id}, files={"sticker": ("sticker.tgs", tgs_bytes, "application/x-tgsticker")})
                tg_request("sendMessage", {
                    "chat_id": chat_id,
                    "text": f"{cat_badge}: {eff_label} ({kb_size:.1f} КБ, 60 FPS)",
                    "reply_markup": build_keyboard(cat_id, 0)
                })
    except Exception as e:
        print("Update handler error:", e)

def run_bot():
    if not BOT_TOKEN:
        while True:
            time.sleep(60)
    try:
        tg_request("deleteWebhook", {"drop_pending_updates": True})
    except Exception:
        pass

    offset = 0
    while True:
        try:
            updates = tg_request("getUpdates", {"offset": offset, "timeout": 25})
            for upd in updates.get("result", []):
                offset = upd["update_id"] + 1
                threading.Thread(target=handle_update, args=(upd,), daemon=True).start()
        except Exception as e:
            print("Loop error:", e)
            time.sleep(1)

if __name__ == "__main__":
    run_bot()
