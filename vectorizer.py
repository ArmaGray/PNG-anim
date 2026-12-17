import io
import os
import json
import gzip
import math
import zipfile
import tempfile
import subprocess
from collections import Counter, deque
from PIL import Image, ImageSequence, ImageFilter
from effects import build_keyframes

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import cairosvg
    HAS_CAIROSVG = True
except ImportError:
    HAS_CAIROSVG = False


def rasterize_svg_if_needed(raw_bytes):
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:1024]):
        if HAS_CAIROSVG:
            png_bytes = cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
            return png_bytes
        raise ValueError("SVG не поддерживается без библиотеки cairosvg.")
    return raw_bytes


def _decode_video_frames_ffmpeg(raw_bytes):
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "in_vid.mp4")
        with open(in_path, "wb") as f:
            f.write(raw_bytes)
        out_pattern = os.path.join(tmpdir, "frame_%04d.png")
        cmd = [
            "ffmpeg", "-y", "-i", in_path,
            "-vf", "fps=24,scale=280:280:force_original_aspect_ratio=decrease",
            "-frames:v", "72",
            out_pattern
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise ValueError("Не удалось декодировать видео через ffmpeg.")
        files = sorted(fn for fn in os.listdir(tmpdir) if fn.startswith("frame_") and fn.endswith(".png"))
        frames = []
        for fn in files:
            with Image.open(os.path.join(tmpdir, fn)) as im:
                frames.append(im.convert("RGBA"))
        return frames, 1000.0 / 24.0


def extract_animation_frames(raw_bytes, is_video=False):
    if is_video:
        frames, step_ms = _decode_video_frames_ffmpeg(raw_bytes)
        if not frames:
            raise ValueError("Видео не содержит кадров.")
        total_ms = len(frames) * step_ms
        dur_sec = max(0.3, min(3.0, total_ms / 1000.0))
        total_frames = max(18, min(180, int(round(dur_sec * 60.0))))
        return frames, total_frames

    im = Image.open(io.BytesIO(raw_bytes))
    frames = []
    durations = []
    for frame in ImageSequence.Iterator(im):
        rgba = frame.convert("RGBA")
        if max(rgba.width, rgba.height) > 300:
            scale = 300.0 / max(rgba.width, rgba.height)
            nw = max(1, int(round(rgba.width * scale)))
            nh = max(1, int(round(rgba.height * scale)))
            rgba = rgba.resize((nw, nh), Image.Resampling.BILINEAR)
        frames.append(rgba)
        dur = frame.info.get("duration", 40)
        if dur is None or dur <= 10:
            dur = 40
        durations.append(float(dur))
        if len(frames) >= 90:
            break

    if not frames:
        raise ValueError("Анимация не содержит кадров.")

    total_ms = sum(durations)
    dur_sec = max(0.3, min(3.0, total_ms / 1000.0))
    total_frames = max(18, min(180, int(round(dur_sec * 60.0))))
    return frames, total_frames


def remove_solid_bg_floodfill(im):
    w, h = im.size
    if w < 4 or h < 4:
        return im
    px = list(im.getdata())
    n = w * h

    transparent_cnt = sum(1 for p in px if p[3] < 128)
    if transparent_cnt > n * 0.12:
        return im

    border_colors = []
    for x in range(w):
        for y in (0, h - 1):
            p = px[y * w + x]
            if p[3] >= 128:
                border_colors.append((p[0] // 8 * 8, p[1] // 8 * 8, p[2] // 8 * 8))
    for y in range(h):
        for x in (0, w - 1):
            p = px[y * w + x]
            if p[3] >= 128:
                border_colors.append((p[0] // 8 * 8, p[1] // 8 * 8, p[2] // 8 * 8))

    if not border_colors:
        return im

    bg_q, cnt = Counter(border_colors).most_common(1)[0]
    if cnt < (w + h) * 0.85:
        return im

    visited = bytearray(n)
    q = deque()

    def is_bg_match(idx):
        p = px[idx]
        if p[3] < 128:
            return True
        dr = p[0] - bg_q[0]
        dg = p[1] - bg_q[1]
        db = p[2] - bg_q[2]
        return (dr * dr + dg * dg + db * db) <= 1350

    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_match(idx):
                visited[idx] = 1
                q.append(idx)
    for y in range(h):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_match(idx):
                visited[idx] = 1
                q.append(idx)

    if len(q) < (w + h) * 0.7:
        return im

    while q:
        curr = q.popleft()
        cx = curr % w
        cy = curr // w
        if cx > 0:
            ni = curr - 1
            if not visited[ni] and is_bg_match(ni):
                visited[ni] = 1
                q.append(ni)
        if cx + 1 < w:
            ni = curr + 1
            if not visited[ni] and is_bg_match(ni):
                visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = curr - w
            if not visited[ni] and is_bg_match(ni):
                visited[ni] = 1
                q.append(ni)
        if cy + 1 < h:
            ni = curr + w
            if not visited[ni] and is_bg_match(ni):
                visited[ni] = 1
                q.append(ni)

    if sum(visited) < n * 0.05:
        return im

    out_px = []
    for i, p in enumerate(px):
        if visited[i]:
            out_px.append((0, 0, 0, 0))
        else:
            out_px.append(p)
    res = Image.new("RGBA", (w, h))
    res.putdata(out_px)
    return res


def extract_universal_palette(sampled_rgba_list, max_colors=12):
    fg_pixels = []
    for im in sampled_rgba_list:
        w, h = im.size
        px = list(im.getdata())
        for i, p in enumerate(px):
            if p[3] >= 185:
                fg_pixels.append((p[0], p[1], p[2]))

    if not fg_pixels:
        return [(0, 0, 0)]

    step = max(1, len(fg_pixels) // 18000)
    sub = fg_pixels[::step]
    strip = Image.new("RGB", (len(sub), 1))
    strip.putdata(sub)

    q_num = min(48, max(max_colors * 3, 24))
    q_im = strip.quantize(colors=q_num, method=Image.Quantize.MEDIANCUT)
    raw_pal = q_im.getpalette() or []
    counts = Counter(q_im.getdata())

    clusters = []
    for idx, cnt in counts.most_common():
        r = raw_pal[idx * 3]
        g = raw_pal[idx * 3 + 1]
        b = raw_pal[idx * 3 + 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx + 1)
        clusters.append({
            "rgb": (r, g, b),
            "cnt": cnt,
            "lum": lum,
            "sat": sat
        })

    selected = []

    def min_dist_sq(rgb):
        if not selected:
            return 999999
        r, g, b = rgb
        best = 999999
        for sr, sg, sb in selected:
            d = (r - sr) ** 2 + (g - sg) ** 2 + (b - sb) ** 2
            if d < best:
                best = d
        return best

    # 1. Сохраняем самый тёмный контур, сохраняя его реальный оттенок (чёрный или тёмно-коричневый)
    darks = [c for c in clusters if c["lum"] < 95 and c["cnt"] >= 3]
    if darks:
        darks.sort(key=lambda x: (-x["cnt"] if x["lum"] < 75 else 0, x["lum"]))
        top_dark = darks[0]["rgb"]
        # Если цвет почти нейтральный тёмный, делаем чистым графитом без цветного шума
        if max(top_dark) - min(top_dark) <= 16 and sum(top_dark) / 3.0 < 65:
            v = int(min(top_dark))
            top_dark = (v, v, v)
        selected.append(top_dark)

    # 2. Сохраняем чистый белый/светлый блик, если он присутствует
    whites = [c for c in clusters if c["lum"] > 228 and c["sat"] < 0.15 and c["cnt"] >= 3]
    if whites:
        whites.sort(key=lambda x: -x["lum"])
        w_rgb = whites[0]["rgb"]
        if min(w_rgb) > 240:
            w_rgb = (255, 255, 255)
        if min_dist_sq(w_rgb) > 350:
            selected.append(w_rgb)

    # 3. Основные крупные цветовые массы (отсортированы по площади)
    for c in clusters:
        if len(selected) >= max_colors:
            break
        if min_dist_sq(c["rgb"]) >= 420:
            selected.append(c["rgb"])

    # 4. Яркие мелкие акценты (сердечки, румянец, язык), которые могли не войти по площади
    accents = [c for c in clusters if c["sat"] > 0.32 and c["cnt"] >= 2]
    accents.sort(key=lambda x: -(x["sat"] * math.log1p(x["cnt"])))
    for c in accents:
        if len(selected) >= max_colors:
            break
        if min_dist_sq(c["rgb"]) >= 360:
            selected.append(c["rgb"])

    if not selected:
        selected = [clusters[0]["rgb"]]

    return selected[:max_colors]


def _smooth_grid_fast(grid, w, h, passes=2):
    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        for y in range(1, h - 1):
            r_up = grid[y - 1]
            r_cur = grid[y]
            r_dn = grid[y + 1]
            out_r = new_grid[y]
            for x in range(1, w - 1):
                c = r_cur[x]
                if c < 0:
                    continue
                n0 = r_up[x - 1]
                n1 = r_up[x]
                n2 = r_up[x + 1]
                n3 = r_cur[x - 1]
                n4 = r_cur[x + 1]
                n5 = r_dn[x - 1]
                n6 = r_dn[x]
                n7 = r_dn[x + 1]

                same = (
                    (n0 == c) + (n1 == c) + (n2 == c) +
                    (n3 == c) + (n4 == c) +
                    (n5 == c) + (n6 == c) + (n7 == c)
                )
                # Убираем только одиночные пиксели-выбросы и двухпиксельный шум, не ломая тонкие линии
                if same <= 1:
                    best_c = c
                    best_cnt = 0
                    for cand in (n1, n3, n4, n6):
                        if cand >= 0 and cand != c:
                            cnt = (n1 == cand) + (n3 == cand) + (n4 == cand) + (n6 == cand)
                            if cnt > best_cnt:
                                best_cnt = cnt
                                best_c = cand
                    if best_cnt >= 2:
                        out_r[x] = best_c
        grid = new_grid
    return grid


def _clean_outer_antialias(grid, w, h):
    # Перекрашиваем только 1-пиксельную размытую внешнюю кайму (если она не тёмный контур),
    # чтобы вокруг безконтурных фигур (звёзд, сердец) не оставалось мутных белёсых зубцов.
    new_grid = [row[:] for row in grid]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = grid[y][x]
            if c < 0:
                continue
            touches_bg = (
                grid[y - 1][x] < 0 or grid[y + 1][x] < 0 or
                grid[y][x - 1] < 0 or grid[y][x + 1] < 0
            )
            if not touches_bg:
                continue
            # Если пиксель зажат между пустотой и другим доминирующим цветом (одиночный краевой зубец)
            same_4 = (
                (grid[y - 1][x] == c) + (grid[y + 1][x] == c) +
                (grid[y][x - 1] == c) + (grid[y][x + 1] == c)
            )
            if same_4 == 0:
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    nc = grid[ny][nx]
                    if nc >= 0 and nc != c:
                        new_grid[y][x] = nc
                        break
    return new_grid


def _trace_contours(mask, w, h):
    # Поиск замкнутых контуров по сетке (marching squares / boundary walk)
    padded_w = w + 2
    padded_h = h + 2
    pad = [bytearray(padded_w) for _ in range(padded_h)]
    for y in range(h):
        row = mask[y]
        prow = pad[y + 1]
        for x in range(w):
            if row[x]:
                prow[x + 1] = 1

    # Строим направленные рёбра границы между 0 и 1
    edges = {}
    for y in range(1, padded_h):
        for x in range(1, padded_w):
            v = pad[y][x]
            # Верхнее ребро
            if v != pad[y - 1][x]:
                if v == 1:
                    edges.setdefault((x, y), []).append((x + 1, y))
                else:
                    edges.setdefault((x + 1, y), []).append((x, y))
            # Левое ребро
            if v != pad[y][x - 1]:
                if v == 1:
                    edges.setdefault((x, y + 1), []).append((x, y))
                else:
                    edges.setdefault((x, y), []).append((x, y + 1))

    loops = []
    while edges:
        start = next(iter(edges))
        curr = start
        poly = []
        prev_dir = None
        guard = 0
        while guard < 20000:
            guard += 1
            nxts = edges.get(curr)
            if not nxts:
                break
            if len(nxts) == 1:
                nxt = nxts.pop()
                del edges[curr]
            else:
                # При пересечении в одной вершине поворачиваем направо, чтобы не склеивать дыры неправильно
                nxt = nxts.pop(0)
            d = (nxt[0] - curr[0], nxt[1] - curr[1])
            if d != prev_dir:
                poly.append((curr[0] - 1.0, curr[1] - 1.0))
                prev_dir = d
            curr = nxt
            if curr == start:
                break
        if len(poly) >= 3:
            loops.append(poly)
    return loops


def _smooth_polygon_stairs(pts, iterations=4, sharp_cos=-0.22):
    n = len(pts)
    if n < 4:
        return pts
    cur = list(pts)
    for _ in range(iterations):
        m = len(cur)
        nxt = []
        for i in range(m):
            p_prev = cur[(i - 1) % m]
            p_curr = cur[i]
            p_next = cur[(i + 1) % m]

            v1x = p_curr[0] - p_prev[0]
            v1y = p_curr[1] - p_prev[1]
            v2x = p_next[0] - p_curr[0]
            v2y = p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)

            if l1 > 1e-5 and l2 > 1e-5:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                # Сохраняем острые углы (лучи звёзд, кончики ушей, рот)
                if cos_a < sharp_cos:
                    nxt.append(p_curr)
                    continue

            nx = 0.25 * p_prev[0] + 0.50 * p_curr[0] + 0.25 * p_next[0]
            ny = 0.25 * p_prev[1] + 0.50 * p_curr[1] + 0.25 * p_next[1]
            nxt.append((nx, ny))
        cur = nxt
    return cur


def _rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 4:
        return pts
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    stack = [(0, n - 1)]
    eps_sq = epsilon * epsilon

    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        ax, ay = pts[s]
        bx, by = pts[e]
        dx = bx - ax
        dy = by - ay
        seg_len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        idx = -1
        for i in range(s + 1, e):
            px, py = pts[i]
            if seg_len_sq < 1e-9:
                d_sq = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
                if t < 0.0:
                    proj_x, proj_y = ax, ay
                elif t > 1.0:
                    proj_x, proj_y = bx, by
                else:
                    proj_x = ax + t * dx
                    proj_y = ay + t * dy
                d_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d_sq > max_d_sq:
                max_d_sq = d_sq
                idx = i
        if max_d_sq > eps_sq and idx != -1:
            keep[idx] = 1
            stack.append((s, idx))
            stack.append((idx, e))

    res = [pts[i] for i in range(n) if keep[i]]
    return res if len(res) >= 3 else pts


def _fit_bezier_tangents(pts, round_digits=1, sharp_cos=-0.25, tension=0.28):
    # Строим плавные кубические кривые Безье (in/out tangents) на гладких вершинах
    # и оставляем нулевые касательные на острых углах (звёзды, уши, углы).
    n = len(pts)
    v_list = []
    i_list = []
    o_list = []
    for idx in range(n):
        p_prev = pts[(idx - 1) % n]
        p_curr = pts[idx]
        p_next = pts[(idx + 1) % n]

        vx = round(p_curr[0], round_digits) if round_digits > 0 else int(round(p_curr[0]))
        vy = round(p_curr[1], round_digits) if round_digits > 0 else int(round(p_curr[1]))
        v_list.append([vx, vy])

        v1x = p_curr[0] - p_prev[0]
        v1y = p_curr[1] - p_prev[1]
        v2x = p_next[0] - p_curr[0]
        v2y = p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)

        is_sharp = True
        if l1 > 1e-4 and l2 > 1e-4:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a >= sharp_cos:
                is_sharp = False

        if is_sharp:
            i_list.append([0, 0])
            o_list.append([0, 0])
        else:
            tx = p_next[0] - p_prev[0]
            ty = p_next[1] - p_prev[1]
            t_len = math.hypot(tx, ty)
            if t_len > 1e-4:
                ux = tx / t_len
                uy = ty / t_len
                in_len = min(l1 * tension, l2 * 0.45)
                out_len = min(l2 * tension, l1 * 0.45)
                ix = -ux * in_len
                iy = -uy * in_len
                ox = ux * out_len
                oy = uy * out_len
                if round_digits > 0:
                    i_list.append([round(ix, round_digits), round(iy, round_digits)])
                    o_list.append([round(ox, round_digits), round(oy, round_digits)])
                else:
                    i_list.append([int(round(ix)), int(round(iy))])
                    o_list.append([int(round(ox)), int(round(oy))])
            else:
                i_list.append([0, 0])
                o_list.append([0, 0])

    return {"c": True, "v": v_list, "i": i_list, "o": o_list}


def _dilate_mask_4(mask, w, h, allowed_mask):
    out = [row[:] for row in mask]
    for y in range(h):
        row = mask[y]
        arow = allowed_mask[y]
        orow = out[y]
        for x in range(w):
            if row[x]:
                if x > 0 and arow[x - 1]:
                    orow[x - 1] = 1
                if x + 1 < w and arow[x + 1]:
                    orow[x + 1] = 1
                if y > 0 and allowed_mask[y - 1][x]:
                    out[y - 1][x] = 1
                if y + 1 < h and allowed_mask[y + 1][x]:
                    out[y + 1][x] = 1
    return out


def vectorize_pil_image(
    im,
    grid_size=260,
    max_colors=12,
    epsilon=0.45,
    target_max=512.0,
    fixed_box=None,
    shared_palette=None,
    smooth_iters=4,
    passes=2,
    round_digits=1
):
    if im.mode != "RGBA":
        im = im.convert("RGBA")

    im = remove_solid_bg_floodfill(im)
    box = fixed_box if fixed_box is not None else im.getbbox()
    if not box:
        return []

    cropped = im.crop(box)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    scale_to_grid = grid_size / float(max(cw, ch))
    gw = max(8, int(round(cw * scale_to_grid)))
    gh = max(8, int(round(ch * scale_to_grid)))

    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    palette = shared_palette if shared_palette else extract_universal_palette([small], max_colors=max_colors)

    px = list(small.getdata())
    grid = [[-1] * gw for _ in range(gh)]

    # Быстрое сопоставление пикселей с палитрой через кэш квантованного RGB
    color_cache = {}
    for y in range(gh):
        row_off = y * gw
        g_row = grid[y]
        for x in range(gw):
            r, g, b, a = px[row_off + x]
            if a < 175:
                continue
            key = (r >> 2, g >> 2, b >> 2)
            c_idx = color_cache.get(key)
            if c_idx is None:
                best_i = 0
                best_d = 999999
                for i, (pr, pg, pb) in enumerate(palette):
                    d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                    if d < best_d:
                        best_d = d
                        best_i = i
                c_idx = best_i
                color_cache[key] = c_idx
            g_row[x] = c_idx

    grid = _smooth_grid_fast(grid, gw, gh, passes=passes)
    grid = _clean_outer_antialias(grid, gw, gh)

    # Считаем площадь каждого цвета и определяем, есть ли в палитре тёмный контур
    color_counts = Counter()
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c >= 0:
                color_counts[c] += 1

    if not color_counts:
        return []

    dark_indices = set()
    for i, (r, g, b) in enumerate(palette):
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        if lum < 95:
            dark_indices.add(i)

    # Порядок слоёв:
    # 1. Сначала крупные цветные/белые заливки (от самой большой площади к меньшей) с микро-нахлёстом
    #    только на соседние не-тёмные заливки (чтобы на стыках белого и цветного не было щелей и чёрных пятен).
    # 2. Сверху — тёмные контуры и детали (глаза, рот, обводка) строго в их реальной толщине без раздувания.
    non_dark_order = [c for c, _ in color_counts.most_common() if c not in dark_indices]
    dark_order = [c for c, _ in color_counts.most_common() if c in dark_indices]

    non_dark_mask = [[1 if (grid[y][x] >= 0 and grid[y][x] not in dark_indices) else 0 for x in range(gw)] for y in range(gh)]

    fit_scale = target_max / float(max(gw, gh))
    out_w = gw * fit_scale
    out_h = gh * fit_scale
    off_x = (512.0 - out_w) * 0.5
    off_y = (512.0 - out_h) * 0.5

    shapes = []

    def emit_color_layer(c_idx, layer_mask):
        loops = _trace_contours(layer_mask, gw, gh)
        if not loops:
            return
        r, g, b = palette[c_idx]
        rgba_norm = [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]
        items = []
        for poly in loops:
            if len(poly) < 3:
                continue
            sm = _smooth_polygon_stairs(poly, iterations=smooth_iters, sharp_cos=-0.22)
            simp = _rdp_simplify(sm, epsilon)
            if len(simp) < 3:
                continue
            scaled_pts = [(off_x + px_ * fit_scale, off_y + py_ * fit_scale) for (px_, py_) in simp]
            # Отбрасываем совсем крошечный мусор площадью < 3 кв. пикселей холста
            area2 = 0.0
            for k in range(len(scaled_pts)):
                x1, y1 = scaled_pts[k]
                x2, y2 = scaled_pts[(k + 1) % len(scaled_pts)]
                area2 += x1 * y2 - x2 * y1
            if abs(area2) < 5.0:
                continue
            bez = _fit_bezier_tangents(scaled_pts, round_digits=round_digits, sharp_cos=-0.25, tension=0.28)
            items.append({"ty": "sh", "ks": {"a": 0, "k": bez}})

        if not items:
            return
        items.append({"ty": "fl", "c": {"a": 0, "k": rgba_norm}, "o": {"a": 0, "k": 100}, "r": 1})
        items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100}
        })
        shapes.append({"ty": "gr", "it": items})

    # Если есть и тёмный контур, и внутренние заливки, кладём лёгкую подложку контура под стыки,
    # но строго внутри non_dark_mask (не выходя наружу за контур, чтобы не создавать чёрную рамку у безконтурных фигур).
    for idx_nd, c_idx in enumerate(non_dark_order):
        m = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        # Нахлёст на 1 px только под следующие цветные слои, чтобы закрыть щели между соседними цветами
        if idx_nd < len(non_dark_order) - 1:
            m = _dilate_mask_4(m, gw, gh, non_dark_mask)
        emit_color_layer(c_idx, m)

    for c_idx in dark_order:
        m = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        emit_color_layer(c_idx, m)

    return shapes


def build_animated_gif_tgs(frames, total_frames, effect_id="none"):
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    cleaned_frames = [remove_solid_bg_floodfill(f) for f in frames]
    union_box = None
    for f in cleaned_frames:
        b = f.getbbox()
        if b:
            if union_box is None:
                union_box = list(b)
            else:
                union_box[0] = min(union_box[0], b[0])
                union_box[1] = min(union_box[1], b[1])
                union_box[2] = max(union_box[2], b[2])
                union_box[3] = max(union_box[3], b[3])
    fixed_box = tuple(union_box) if union_box else None

    # Собираем общую палитру по равномерно выбранным кадрам (быстро и без мигания цветов)
    sample_step = max(1, len(cleaned_frames) // 8)
    sampled_crops = []
    for f in cleaned_frames[::sample_step]:
        c = f.crop(fixed_box) if fixed_box else f
        if max(c.width, c.height) > 160:
            sc = 160.0 / max(c.width, c.height)
            c = c.resize((max(1, int(c.width * sc)), max(1, int(c.height * sc))), Image.Resampling.BILINEAR)
        sampled_crops.append(c)

    shared_pal_12 = extract_universal_palette(sampled_crops, max_colors=12)
    shared_pal_8 = extract_universal_palette(sampled_crops, max_colors=8)

    # Благодаря кривым Безье контуры плавные даже при умеренном grid_size и компактном весе JSON
    presets = [
        (min(len(cleaned_frames), 14), 200, shared_pal_12, 0.55, 1),
        (min(len(cleaned_frames), 12), 175, shared_pal_12, 0.65, 1),
        (min(len(cleaned_frames), 10), 155, shared_pal_8,  0.75, 0),
        (min(len(cleaned_frames), 8),  135, shared_pal_8,  0.85, 0),
        (min(len(cleaned_frames), 6),  115, shared_pal_8,  0.95, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, pal, eps, r_dig in presets:
        n_src = len(cleaned_frames)
        if n_src > max_f:
            sub_frames = [cleaned_frames[min(n_src - 1, int(((i + 0.5) * n_src) / float(max_f)))] for i in range(max_f)]
        else:
            sub_frames = cleaned_frames

        n_f = len(sub_frames)
        ticks_per_f = max(1, int(round(total_frames / float(n_f))))
        aligned_total = ticks_per_f * n_f

        p_kf, s_kf, r_kf, o_kf = build_keyframes(effect_id, aligned_total)

        ctrl_layer = {
            "ddd": 0, "ind": 9999, "ty": 3, "nm": "anim_controller", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": o_kf},
                "r": {"a": 1, "k": r_kf},
                "p": {"a": 1, "k": p_kf},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": s_kf}
            },
            "ao": 0, "ip": 0, "op": aligned_total, "st": 0, "bm": 0
        }

        layers = [ctrl_layer]
        for idx, frm in enumerate(sub_frames):
            shapes = vectorize_pil_image(
                frm,
                grid_size=grid_sz,
                max_colors=len(pal),
                epsilon=eps,
                target_max=target_max,
                fixed_box=fixed_box,
                shared_palette=pal,
                smooth_iters=4,
                passes=2,
                round_digits=r_dig
            )
            if not shapes:
                shapes = [{
                    "ty": "gr",
                    "it": [
                        {"ty": "rc", "p": {"a": 0, "k": [256, 256]}, "s": {"a": 0, "k": [2, 2]}, "r": {"a": 0, "k": 0}},
                        {"ty": "fl", "c": {"a": 0, "k": [0, 0, 0, 1]}, "o": {"a": 0, "k": 0}},
                        {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 0}}
                    ]
                }]

            ip_f = idx * ticks_per_f
            op_f = (idx + 1) * ticks_per_f

            layers.append({
                "ddd": 0, "ind": idx + 1, "parent": 9999, "ty": 4,
                "nm": f"f_{idx}", "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256, 256]},
                    "a": {"a": 0, "k": [256, 256]},
                    "s": {"a": 0, "k": [100, 100]}
                },
                "ao": 0, "shapes": shapes, "ip": ip_f, "op": op_f, "st": 0, "bm": 0
            })

        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": aligned_total,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": layers
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs


def _eval_bezier_1d(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (u ** 3) * p0 + 3.0 * (u ** 2) * t * p1 + 3.0 * u * (t ** 2) * p2 + (t ** 3) * p3


def _shape_points_from_node(node):
    pts = []
    if isinstance(node, dict):
        ty = node.get("ty")
        if ty == "sh":
            ks = node.get("ks", {})
            k = ks.get("k")
            kfs = k if (ks.get("a") == 1 and isinstance(k, list)) else [{"s": k}]
            for kf in kfs:
                if not isinstance(kf, dict):
                    continue
                for key_name in ("s", "e"):
                    val = kf.get(key_name)
                    if isinstance(val, list) and val and isinstance(val[0], dict):
                        val = val[0]
                    if isinstance(val, dict) and isinstance(val.get("v"), list):
                        verts = val["v"]
                        ins = val.get("i") or []
                        outs = val.get("o") or []
                        nv = len(verts)
                        for idx, v in enumerate(verts):
                            if isinstance(v, (list, tuple)) and len(v) >= 2:
                                pts.append((float(v[0]), float(v[1])))
                                if idx < len(outs) and isinstance(outs[idx], (list, tuple)) and len(outs[idx]) >= 2:
                                    pts.append((float(v[0]) + float(outs[idx][0]) * 0.75, float(v[1]) + float(outs[idx][1]) * 0.75))
                                if idx < len(ins) and isinstance(ins[idx], (list, tuple)) and len(ins[idx]) >= 2:
                                    pts.append((float(v[0]) + float(ins[idx][0]) * 0.75, float(v[1]) + float(ins[idx][1]) * 0.75))
        elif ty in ("rc", "el"):
            p_k = node.get("p", {}).get("k", [0, 0])
            s_k = node.get("s", {}).get("k", [0, 0])
            if isinstance(p_k, list) and len(p_k) >= 2 and isinstance(p_k[0], (int, float)):
                cx, cy = float(p_k[0]), float(p_k[1])
            else:
                cx, cy = 0.0, 0.0
            if isinstance(s_k, list) and len(s_k) >= 2 and isinstance(s_k[0], (int, float)):
                sw, sh = float(s_k[0]) * 0.5, float(s_k[1]) * 0.5
            else:
                sw, sh = 0.0, 0.0
            pts.extend([(cx - sw, cy - sh), (cx + sw, cy + sh)])
        for v in node.values():
            if isinstance(v, (dict, list)):
                pts.extend(_shape_points_from_node(v))
    elif isinstance(node, list):
        for item in node:
            pts.extend(_shape_points_from_node(item))
    return pts


def _layer_sample_transforms(lyr):
    ks = lyr.get("ks", {})

    def get_vals(prop, default):
        if not isinstance(prop, dict):
            return [default]
        k = prop.get("k", default)
        if prop.get("a") == 1 and isinstance(k, list):
            res = []
            for kf in k:
                if isinstance(kf, dict):
                    if "s" in kf:
                        res.append(kf["s"])
                    if "e" in kf:
                        res.append(kf["e"])
            return res if res else [default]
        return [k]

    anchors = get_vals(ks.get("a"), [0.0, 0.0])
    positions = get_vals(ks.get("p"), [0.0, 0.0])
    scales = get_vals(ks.get("s"), [100.0, 100.0])
    rots = get_vals(ks.get("r"), 0.0)

    a = anchors[0] if isinstance(anchors[0], (list, tuple)) and len(anchors[0]) >= 2 else [0.0, 0.0]
    samples = []
    for p in positions:
        if not (isinstance(p, (list, tuple)) and len(p) >= 2):
            continue
        for s in scales:
            if not (isinstance(s, (list, tuple)) and len(s) >= 2):
                continue
            for r in rots:
                rv = float(r[0]) if isinstance(r, (list, tuple)) and r else float(r or 0.0)
                samples.append((float(a[0]), float(a[1]), float(p[0]), float(p[1]), float(s[0]) / 100.0, float(s[1]) / 100.0, rv))
    return samples or [(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0)]


def _apply_2d_tf(x, y, tf):
    ax, ay, px, py, sx, sy, rot_deg = tf
    dx = (x - ax) * sx
    dy = (y - ay) * sy
    if abs(rot_deg) > 1e-4:
        rad = math.radians(rot_deg)
        c = math.cos(rad)
        s = math.sin(rad)
        rx = dx * c - dy * s
        ry = dx * s + dy * c
        return px + rx, py + ry
    return px + dx, py + dy


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    by_ind = {lyr.get("ind"): lyr for lyr in layers if isinstance(lyr, dict) and lyr.get("ind") is not None}

    all_x = []
    all_y = []
    for lyr in layers:
        if not isinstance(lyr, dict) or lyr.get("ty") != 4:
            continue
        raw_pts = _shape_points_from_node(lyr.get("shapes", []))
        if not raw_pts:
            continue

        chain = []
        curr = lyr
        seen = set()
        while curr and id(curr) not in seen:
            seen.add(id(curr))
            chain.append(curr)
            p_ind = curr.get("parent")
            curr = by_ind.get(p_ind) if p_ind is not None else None

        chain_tfs = [_layer_sample_transforms(c) for c in chain]
        for (x, y) in raw_pts:
            for tfs in chain_tfs:
                tx, ty = x, y
                for tf in tfs:
                    tx, ty = _apply_2d_tf(tx, ty, tf)
                all_x.append(tx)
                all_y.append(ty)

    if not all_x or not all_y:
        w = float(base_lottie.get("w", 512) or 512)
        h = float(base_lottie.get("h", 512) or 512)
        return 0.0, 0.0, w, h

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    if max_x - min_x < 1.0 or max_y - min_y < 1.0:
        w = float(base_lottie.get("w", 512) or 512)
        h = float(base_lottie.get("h", 512) or 512)
        return 0.0, 0.0, w, h
    return min_x, min_y, max_x, max_y


def wrap_lottie_with_effect(base_lottie, effect_id="none"):
    orig_op = int(base_lottie.get("op", 120) or 120)
    orig_ip = int(base_lottie.get("ip", 0) or 0)
    orig_fr = float(base_lottie.get("fr", 60) or 60)
    dur_sec = max(0.3, min(3.0, (orig_op - orig_ip) / orig_fr))
    total_frames = max(18, min(180, int(round(dur_sec * 60.0))))

    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    min_x, min_y, max_x, max_y = _collect_lottie_bounds(base_lottie)
    bw = max(1.0, max_x - min_x)
    bh = max(1.0, max_y - min_y)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5

    fit_box = 512.0 if effect_id == "none" else 488.0
    fit_scale = min(fit_box / bw, fit_box / bh) * 100.0

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
    used_inds = {lyr.get("ind") for lyr in orig_layers if isinstance(lyr.get("ind"), int)}
    ctrl_ind = (max(used_inds) + 1) if used_inds else 99999

    time_ratio = total_frames / float(max(1, orig_op - orig_ip))
    for lyr in orig_layers:
        if "parent" not in lyr or lyr["parent"] is None:
            lyr["parent"] = ctrl_ind
        lyr_ip = lyr.get("ip", orig_ip)
        lyr_op = lyr.get("op", orig_op)
        lyr["ip"] = int(round((lyr_ip - orig_ip) * time_ratio))
        lyr["op"] = max(lyr["ip"] + 1, int(round((lyr_op - orig_ip) * time_ratio)))
        lyr["st"] = int(round((lyr.get("st", orig_ip) - orig_ip) * time_ratio))

    ctrl_layer = {
        "ddd": 0, "ind": ctrl_ind, "ty": 3, "nm": "anim_controller", "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [round(cx, 2), round(cy, 2)]},
            "s": {"a": 1, "k": [
                {**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 2), round(kf["s"][1] * fit_scale / 100.0, 2)]}
                for kf in scale_kf
            ]}
        },
        "ao": 0, "ip": 0, "op": total_frames, "st": 0, "bm": 0
    }

    out_lottie = {
        "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
        "w": 512, "h": 512, "nm": "sticker", "ddd": 0,
        "assets": base_lottie.get("assets", []),
        "layers": [ctrl_layer] + orig_layers
    }
    return gzip.compress(json.dumps(out_lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)


def generate_tgs(src_tuple, effect_id="none"):
    src_type = src_tuple[0]
    if src_type == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id)

    if src_type == "gif_frames":
        if len(src_tuple) >= 3:
            frames, total_frames = src_tuple[1], src_tuple[2]
        else:
            val = src_tuple[1]
            if isinstance(val, tuple) and len(val) >= 2:
                frames, total_frames = val[0], val[1]
            else:
                frames = val
                total_frames = max(18, min(180, len(frames) * 3))
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    im = src_tuple[1]
    total_frames = 90
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    presets = [
        (360, 18, 0.45, 1),
        (280, 14, 0.55, 1),
        (220, 10, 0.70, 0),
        (170, 8,  0.85, 0),
    ]
    best_tgs = None
    for grid_sz, max_c, eps, r_dig in presets:
        shapes = vectorize_pil_image(
            im,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            smooth_iters=5,
            passes=2,
            round_digits=r_dig
        )
        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": [{
                "ddd": 0, "ind": 1, "ty": 4, "nm": "vector_sticker", "sr": 1,
                "ks": {
                    "o": {"a": 1, "k": op_kf},
                    "r": {"a": 1, "k": rot_kf},
                    "p": {"a": 1, "k": pos_kf},
                    "a": {"a": 0, "k": [256, 256]},
                    "s": {"a": 1, "k": scale_kf}
                },
                "ao": 0, "shapes": shapes, "ip": 0, "op": total_frames, "st": 0, "bm": 0
            }]
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs
