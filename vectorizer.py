import io
import os
import json
import gzip
import math
import subprocess
import tempfile
from collections import Counter
from PIL import Image, ImageSequence

try:
    import cairosvg
except Exception:
    cairosvg = None

try:
    import imageio.v3 as iio
except Exception:
    iio = None

try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    text = raw_bytes[:512].decode("utf-8", errors="ignore").lower()
    if "<svg" in text:
        if cairosvg is not None:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        raise RuntimeError("Для SVG требуется библиотека cairosvg")
    return raw_bytes


def _find_ffmpeg_exe():
    if imageio_ffmpeg is not None:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and os.path.exists(exe):
                return exe
        except Exception:
            pass
    return "ffmpeg"


def _extract_video_via_ffmpeg(raw_bytes, max_frames=24):
    ffmpeg_exe = _find_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "input.mp4")
        with open(in_path, "wb") as f:
            f.write(raw_bytes)

        # Получаем FPS через stderr ffmpeg -i
        fps = 30.0
        try:
            probe = subprocess.run(
                [ffmpeg_exe, "-i", in_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15
            )
            import re
            m = re.search(r"(\d+(?:\.\d+)?)\s*fps", probe.stderr)
            if m:
                val = float(m.group(1))
                if 1.0 <= val <= 120.0:
                    fps = val
        except Exception:
            pass

        out_pattern = os.path.join(tmpdir, "frame_%04d.png")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", in_path,
            "-vsync", "0",
            out_pattern
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {res.stderr.decode('utf-8', errors='ignore')[:200]}")

        files = sorted(fn for fn in os.listdir(tmpdir) if fn.startswith("frame_") and fn.endswith(".png"))
        if not files:
            raise RuntimeError("Не удалось извлечь кадры из видео")

        raw_imgs = []
        for fn in files[:120]:
            with Image.open(os.path.join(tmpdir, fn)) as im:
                raw_imgs.append(im.convert("RGBA"))

        total_src = len(raw_imgs)
        if total_src > max_frames:
            picked = []
            for i in range(max_frames):
                idx = int(((i + 0.5) * total_src) / max_frames)
                idx = min(total_src - 1, max(0, idx))
                picked.append(raw_imgs[idx])
            raw_imgs = picked

        duration_sec = min(3.0, max(0.25, total_src / fps))
        total_frames = max(15, min(180, int(round(duration_sec * 60.0))))
        return raw_imgs, total_frames


def extract_animation_frames(raw_bytes, is_video=False):
    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            if getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) > 1:
                frames = []
                total_ms = 0
                for frame in ImageSequence.Iterator(im):
                    dur = frame.info.get("duration", 40)
                    if dur is None or dur <= 0:
                        dur = 40
                    total_ms += dur
                    frames.append(frame.convert("RGBA"))
                    if len(frames) >= 120:
                        break
                if len(frames) > 24:
                    picked = []
                    n_src = len(frames)
                    for i in range(24):
                        idx = int(((i + 0.5) * n_src) / 24)
                        idx = min(n_src - 1, max(0, idx))
                        picked.append(frames[idx])
                    frames = picked
                duration_sec = min(3.0, max(0.25, total_ms / 1000.0))
                total_frames = max(15, min(180, int(round(duration_sec * 60.0))))
                return frames, total_frames
        except Exception:
            if not is_video:
                raise

    # Видео (MP4 / WebM) — сначала через ffmpeg CLI (не требует pyav), затем fallback на imageio
    try:
        return _extract_video_via_ffmpeg(raw_bytes, max_frames=24)
    except Exception as ffmpeg_err:
        if iio is not None:
            for plugin in ("FFMPEG", None):
                try:
                    kwargs = {"plugin": plugin} if plugin else {}
                    arr = iio.imread(raw_bytes, **kwargs)
                    meta = {}
                    try:
                        meta = iio.immeta(raw_bytes, **kwargs)
                    except Exception:
                        pass
                    fps = float(meta.get("fps", 30.0) or 30.0)
                    if fps <= 0 or fps > 120:
                        fps = 30.0
                    raw_imgs = [Image.fromarray(f).convert("RGBA") for f in arr[:120]]
                    total_src = len(raw_imgs)
                    if total_src > 24:
                        picked = []
                        for i in range(24):
                            idx = int(((i + 0.5) * total_src) / 24)
                            idx = min(total_src - 1, max(0, idx))
                            picked.append(raw_imgs[idx])
                        raw_imgs = picked
                    duration_sec = min(3.0, max(0.25, total_src / fps))
                    total_frames = max(15, min(180, int(round(duration_sec * 60.0))))
                    return raw_imgs, total_frames
                except Exception:
                    continue
        raise RuntimeError(f"Ошибка чтения видео: {ffmpeg_err}")


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def _luminance(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _saturation(rgb):
    mx = max(rgb)
    mn = min(rgb)
    if mx == 0:
        return 0.0
    return (mx - mn) / float(mx)


def remove_solid_bg_if_opaque(img_rgba):
    w, h = img_rgba.size
    px = img_rgba.load()
    transparent_cnt = 0
    total = w * h
    for y in range(h):
        for x in range(w):
            if px[x, y][3] < 40:
                transparent_cnt += 1
    if transparent_cnt > total * 0.08:
        return img_rgba

    border_colors = []
    for x in range(w):
        for y in (0, h - 1):
            r, g, b, a = px[x, y]
            if a >= 200:
                border_colors.append((r // 8 * 8, g // 8 * 8, b // 8 * 8))
    for y in range(h):
        for x in (0, w - 1):
            r, g, b, a = px[x, y]
            if a >= 200:
                border_colors.append((r // 8 * 8, g // 8 * 8, b // 8 * 8))
    if not border_colors:
        return img_rgba

    bg_color, bg_count = Counter(border_colors).most_common(1)[0]
    if bg_count < len(border_colors) * 0.45:
        return img_rgba

    out = img_rgba.copy()
    opx = out.load()
    visited = [[False] * w for _ in range(h)]
    stack = []

    def is_bg_match(x, y):
        r, g, b, a = opx[x, y]
        if a < 40:
            return True
        return _rgb_dist_sq((r, g, b), bg_color) <= 950

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y][x] and is_bg_match(x, y):
                visited[y][x] = True
                stack.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y][x] and is_bg_match(x, y):
                visited[y][x] = True
                stack.append((x, y))

    while stack:
        cx, cy = stack.pop()
        opx[cx, cy] = (0, 0, 0, 0)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx]:
                if is_bg_match(nx, ny):
                    visited[ny][nx] = True
                    stack.append((nx, ny))

    return out


def extract_clean_palette(images_rgba, max_colors=14):
    sampled_pixels = []
    for im in images_rgba:
        w, h = im.size
        px = im.load()
        step = max(1, (w * h) // 3500)
        idx = 0
        for y in range(h):
            for x in range(w):
                idx += 1
                if idx % step != 0:
                    continue
                r, g, b, a = px[x, y]
                if a >= 185:
                    sampled_pixels.append((r, g, b))

    if not sampled_pixels:
        return [(20, 20, 22), (255, 255, 255)]

    strip_w = min(len(sampled_pixels), 4096)
    strip_h = (len(sampled_pixels) + strip_w - 1) // strip_w
    flat = []
    for i in range(strip_w * strip_h):
        flat.append(sampled_pixels[i % len(sampled_pixels)])
    strip_im = Image.new("RGB", (strip_w, strip_h))
    strip_im.putdata(flat)
    quant = strip_im.quantize(colors=min(48, max(12, max_colors * 3)), method=Image.Quantize.MEDIANCUT)
    raw_pal = quant.getpalette() or []
    hist = quant.histogram()

    candidates = []
    for idx_c in range(min(48, len(raw_pal) // 3)):
        cnt = hist[idx_c] if idx_c < len(hist) else 0
        if cnt <= 0:
            continue
        rgb = (raw_pal[idx_c * 3], raw_pal[idx_c * 3 + 1], raw_pal[idx_c * 3 + 2])
        candidates.append((cnt, rgb))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return [(20, 20, 22), (255, 255, 255)]

    # 1. Ищем самый тёмный контур
    dark_cands = [rgb for _, rgb in candidates if _luminance(rgb) < 115]
    palette = []
    if dark_cands:
        dark_cands.sort(key=_luminance)
        best_dark = dark_cands[0]
        if _luminance(best_dark) < 55:
            palette.append((18, 18, 22))
        else:
            palette.append(best_dark)

    # 2. Проверяем наличие чисто белого цвета
    white_cands = [rgb for _, rgb in candidates if _luminance(rgb) >= 225 and _saturation(rgb) <= 0.16]
    if white_cands:
        palette.append((255, 255, 255))

    # 3. Защищаем яркие насыщенные акценты (клюв, язычок, сердечки) вне зависимости от площади
    vivid_cands = [
        (cnt, rgb) for cnt, rgb in candidates
        if _saturation(rgb) >= 0.42 and _luminance(rgb) >= 55
    ]
    vivid_cands.sort(key=lambda item: (_saturation(item[1]) * 1000 + item[0]), reverse=True)
    for _, rgb in vivid_cands:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, p) >= 650 for p in palette):
            palette.append(rgb)

    # 4. Добавляем остальные цвета по убыванию площади
    for _, rgb in candidates:
        if len(palette) >= max_colors:
            break
        if _luminance(rgb) < 115 and dark_cands:
            continue
        if all(_rgb_dist_sq(rgb, p) >= 480 for p in palette):
            palette.append(rgb)

    if not palette:
        palette = [candidates[0][1]]
    return palette


def clean_grid_majority(grid, w, h, protected_indices, passes=1):
    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                cur = grid[y][x]
                if cur == -1 or cur in protected_indices:
                    continue
                same = 0
                counts = {}
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = grid[y + dy][x + dx]
                        if nb == cur:
                            same += 1
                        elif nb != -1:
                            counts[nb] = counts.get(nb, 0) + 1
                if same <= 1 and counts:
                    best_nb, best_cnt = max(counts.items(), key=lambda kv: kv[1])
                    if best_cnt >= 5:
                        new_grid[y][x] = best_nb
        grid = new_grid
    return grid


def clean_outer_fringe_colors(grid, w, h, dark_indices):
    # Перекрашиваем мутную полупрозрачную светлую кайму (1 px) на самой внешней границе с прозрачным фоном
    new_grid = [row[:] for row in grid]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            cur = grid[y][x]
            if cur == -1 or cur in dark_indices:
                continue
            touches_bg = False
            inner_neighbors = {}
            same_cnt = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = grid[y + dy][x + dx]
                    if nb == -1:
                        touches_bg = True
                    elif nb == cur:
                        same_cnt += 1
                    elif nb not in dark_indices:
                        inner_neighbors[nb] = inner_neighbors.get(nb, 0) + 1
            if touches_bg and same_cnt <= 2 and inner_neighbors:
                best_nb, best_cnt = max(inner_neighbors.items(), key=lambda kv: kv[1])
                if best_cnt >= 4:
                    new_grid[y][x] = best_nb
    return new_grid


def dilate_mask_4(mask, w, h, allowed_mask=None):
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                if x > 0 and (allowed_mask is None or allowed_mask[y][x - 1]):
                    out[y][x - 1] = True
                if x + 1 < w and (allowed_mask is None or allowed_mask[y][x + 1]):
                    out[y][x + 1] = True
                if y > 0 and (allowed_mask is None or allowed_mask[y - 1][x]):
                    out[y - 1][x] = True
                if y + 1 < h and (allowed_mask is None or allowed_mask[y + 1][x]):
                    out[y + 1][x] = True
    return out


def extract_contours_from_mask(mask, w, h):
    edges = {}
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            if y == 0 or not mask[y - 1][x]:
                edges.setdefault((x, y), []).append((x + 1, y))
            if x + 1 == w or not row[x + 1]:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if y + 1 == h or not mask[y + 1][x]:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or not row[x - 1]:
                edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        loop = [start]
        cur = start
        prev_dir = None
        while True:
            nxts = edges.get(cur)
            if not nxts:
                break
            if len(nxts) == 1 or prev_dir is None:
                nxt = nxts.pop(0)
            else:
                best_i = 0
                for idx_n, cand in enumerate(nxts):
                    d = (cand[0] - cur[0], cand[1] - cur[1])
                    if d != (-prev_dir[0], -prev_dir[1]):
                        best_i = idx_n
                        break
                nxt = nxts.pop(best_i)
            if not nxts:
                del edges[cur]
            prev_dir = (nxt[0] - cur[0], nxt[1] - cur[1])
            cur = nxt
            if cur == start:
                break
            loop.append(cur)

        if len(loop) >= 4:
            # Склеиваем коллинеарные сегменты
            simplified = []
            n = len(loop)
            for i in range(n):
                p0 = loop[(i - 1) % n]
                p1 = loop[i]
                p2 = loop[(i + 1) % n]
                if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) != 0:
                    simplified.append(p1)
            if len(simplified) >= 3:
                loops.append(simplified)
    return loops


def smooth_diagonal_stairs(pts, iterations=6):
    n = len(pts)
    if n < 5:
        return pts
    cur = list(pts)
    for _ in range(iterations):
        m = len(cur)
        nxt = []
        for i in range(m):
            p0 = cur[(i - 1) % m]
            p1 = cur[i]
            p2 = cur[(i + 1) % m]
            v1x, v1y = p0[0] - p1[0], p0[1] - p1[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                # Сохраняем острые углы (лучи звёзд, кончики ушей)
                if cos_a > 0.25:
                    nxt.append(p1)
                    continue
            nx = 0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0]
            ny = 0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1]
            nxt.append((nx, ny))
        cur = nxt
    return cur


def rdp_simplify_closed(pts, epsilon):
    n = len(pts)
    if n <= 4 or epsilon <= 0:
        return pts

    # Находим две максимально удалённые точки для разреза замкнутого контура
    idx_a = 0
    idx_b = n // 2
    max_d = -1.0
    for i in range(n):
        j = (i + n // 2) % n
        dx = pts[i][0] - pts[j][0]
        dy = pts[i][1] - pts[j][1]
        d = dx * dx + dy * dy
        if d > max_d:
            max_d = d
            idx_a, idx_b = i, j

    if idx_a > idx_b:
        idx_a, idx_b = idx_b, idx_a

    def rdp_open(seq):
        if len(seq) <= 2:
            return list(seq)
        keep = [False] * len(seq)
        keep[0] = True
        keep[-1] = True
        stack = [(0, len(seq) - 1)]
        while stack:
            s, e = stack.pop()
            if e <= s + 1:
                continue
            ax, ay = seq[s]
            bx, by = seq[e]
            abx, aby = bx - ax, by - ay
            ab_len_sq = abx * abx + aby * aby
            best_idx = -1
            best_dist = -1.0
            for k in range(s + 1, e):
                px, py = seq[k]
                if ab_len_sq == 0:
                    dist = math.hypot(px - ax, py - ay)
                else:
                    dist = abs(abx * (py - ay) - aby * (px - ax)) / math.sqrt(ab_len_sq)
                if dist > best_dist:
                    best_dist = dist
                    best_idx = k
            if best_dist > epsilon and best_idx != -1:
                keep[best_idx] = True
                stack.append((s, best_idx))
                stack.append((best_idx, e))
        return [seq[i] for i in range(len(seq)) if keep[i]]

    part1 = rdp_open(pts[idx_a:idx_b + 1])
    part2 = rdp_open(pts[idx_b:] + pts[:idx_a + 1])
    merged = part1[:-1] + part2[:-1]
    return merged if len(merged) >= 3 else pts


def _fit_bezier_tangents(pts, scale, ox, oy, round_digits=1):
    n = len(pts)
    verts = []
    in_t = []
    out_t = []
    scaled = [(ox + p[0] * scale, oy + p[1] * scale) for p in pts]
    for i in range(n):
        p_prev = scaled[(i - 1) % n]
        p_cur = scaled[i]
        p_next = scaled[(i + 1) % n]

        vx = round(p_cur[0], round_digits) if round_digits > 0 else int(round(p_cur[0]))
        vy = round(p_cur[1], round_digits) if round_digits > 0 else int(round(p_cur[1]))
        verts.append([vx, vy])

        v1x, v1y = p_prev[0] - p_cur[0], p_prev[1] - p_cur[1]
        v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        is_sharp = False
        if l1 > 0 and l2 > 0:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a > -0.20:
                is_sharp = True

        if is_sharp or l1 == 0 or l2 == 0:
            in_t.append([0, 0])
            out_t.append([0, 0])
        else:
            tx = (p_next[0] - p_prev[0]) * 0.16
            ty = (p_next[1] - p_prev[1]) * 0.16
            ix = round(-tx, round_digits) if round_digits > 0 else int(round(-tx))
            iy = round(-ty, round_digits) if round_digits > 0 else int(round(-ty))
            ox_t = round(tx, round_digits) if round_digits > 0 else int(round(tx))
            oy_t = round(ty, round_digits) if round_digits > 0 else int(round(ty))
            in_t.append([ix, iy])
            out_t.append([ox_t, oy_t])

    return {"c": True, "v": verts, "i": in_t, "o": out_t}


def _polygon_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    return abs(area) * 0.5


def vectorize_pil_image(img_rgba, palette, grid_size=210, epsilon=0.32, target_box=512.0, round_digits=1):
    cleaned = remove_solid_bg_if_opaque(img_rgba)
    bbox = cleaned.getbbox()
    if not bbox:
        return []

    cropped = cleaned.crop(bbox)
    cw, ch = cropped.size
    scale_grid = grid_size / float(max(cw, ch))
    gw = max(8, int(round(cw * scale_grid)))
    gh = max(8, int(round(ch * scale_grid)))
    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)

    px = small.load()
    grid = [[-1] * gw for _ in range(gh)]
    color_cache = {}
    dark_indices = set()
    for idx_p, col in enumerate(palette):
        if _luminance(col) < 115:
            dark_indices.add(idx_p)

    for y in range(gh):
        for x in range(gw):
            r, g, b, a = px[x, y]
            if a < 170:
                continue
            key = (r >> 2, g >> 2, b >> 2)
            best_idx = color_cache.get(key)
            if best_idx is None:
                best_d = 10 ** 12
                best_idx = 0
                for i_p, pcol in enumerate(palette):
                    d = _rgb_dist_sq((r, g, b), pcol)
                    if d < best_d:
                        best_d = d
                        best_idx = i_p
                color_cache[key] = best_idx
            grid[y][x] = best_idx

    grid = clean_grid_majority(grid, gw, gh, protected_indices=dark_indices, passes=1)
    grid = clean_outer_fringe_colors(grid, gw, gh, dark_indices=dark_indices)

    scale_out = target_box / float(max(gw, gh))
    ox = (512.0 - gw * scale_out) * 0.5
    oy = (512.0 - gh * scale_out) * 0.5

    # Собираем статистику по цветам
    color_counts = Counter()
    all_fg = [[False] * gw for _ in range(gh)]
    non_dark_fg = [[False] * gw for _ in range(gh)]
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c != -1:
                color_counts[c] += 1
                all_fg[y][x] = True
                if c not in dark_indices:
                    non_dark_fg[y][x] = True

    if not color_counts:
        return []

    shapes = []

    def add_mask_shapes(mask, rgb_col, min_px_area=2.2):
        loops = extract_contours_from_mask(mask, gw, gh)
        if not loops:
            return
        paths = []
        for lp in loops:
            sm = smooth_diagonal_stairs(lp, iterations=5)
            simp = rdp_simplify_closed(sm, epsilon)
            if _polygon_area(simp) < min_px_area:
                continue
            paths.append(_fit_bezier_tangents(simp, scale_out, ox, oy, round_digits=round_digits))
        if paths:
            col_norm = [round(rgb_col[0] / 255.0, 3), round(rgb_col[1] / 255.0, 3), round(rgb_col[2] / 255.0, 3), 1]
            items = []
            for p_obj in paths:
                items.append({"ty": "sh", "ks": {"a": 0, "k": p_obj}})
            items.append({
                "ty": "fl",
                "c": {"a": 0, "k": col_norm},
                "o": {"a": 0, "k": 100},
                "r": 1
            })
            items.append({
                "ty": "tr",
                "p": {"a": 0, "k": [0, 0]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [100, 100]},
                "r": {"a": 0, "k": 0},
                "o": {"a": 0, "k": 100}
            })
            shapes.append({"ty": "gr", "it": items})

    # 1. Нижняя базовая подложка контура (только если в палитре есть тёмная обводка)
    if dark_indices:
        main_dark_idx = max(dark_indices, key=lambda idx_d: color_counts.get(idx_d, 0))
        if color_counts.get(main_dark_idx, 0) > 0:
            add_mask_shapes(all_fg, palette[main_dark_idx], min_px_area=3.0)

    # 2. Цветные и белые заливки (от крупных к мелким; микронахлёст только для крупных областей)
    non_dark_sorted = [
        c_idx for c_idx, _ in color_counts.most_common()
        if c_idx not in dark_indices
    ]
    for c_idx in non_dark_sorted:
        mask = [[grid[y][x] == c_idx for x in range(gw)] for y in range(gh)]
        if color_counts[c_idx] >= 45:
            mask = dilate_mask_4(mask, gw, gh, allowed_mask=non_dark_fg)
        add_mask_shapes(mask, palette[c_idx], min_px_area=1.8)

    # 3. Внутренние тёмные детали поверх заливок (глаза, рот, усы) — вырезаем внешний ободок
    if dark_indices:
        # Определяем внешнюю границу объекта (расстояние 2 px от пустого фона)
        outer_border = [[False] * gw for _ in range(gh)]
        for y in range(gh):
            for x in range(gw):
                if not all_fg[y][x]:
                    continue
                near_bg = False
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        nx, ny = x + dx, y + dy
                        if nx < 0 or ny < 0 or nx >= gw or ny >= gh or not all_fg[ny][nx]:
                            near_bg = True
                            break
                    if near_bg:
                        break
                outer_border[y][x] = near_bg

        for d_idx in sorted(dark_indices, key=lambda k: color_counts.get(k, 0), reverse=True):
            if color_counts.get(d_idx, 0) == 0:
                continue
            inner_dark = [
                [grid[y][x] == d_idx and not outer_border[y][x] for x in range(gw)]
                for y in range(gh)
            ]
            add_mask_shapes(inner_dark, palette[d_idx], min_px_area=1.5)

    return shapes


def _pack_lottie_tgs(lottie_dict):
    raw_json = json.dumps(lottie_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=9)


def _create_anim_controller_layer(effect_id, total_frames):
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
    return {
        "ddd": 0,
        "ind": 9999,
        "ty": 3,
        "nm": "anim_controller",
        "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [256, 256, 0]},
            "s": {"a": 1, "k": scale_kf}
        },
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0
    }


def _collect_lottie_bounds(lottie_data):
    layers = lottie_data.get("layers", [])
    layer_map = {ly.get("ind"): ly for ly in layers if "ind" in ly}

    def eval_prop(prop, t_norm):
        if not isinstance(prop, dict):
            return prop
        if prop.get("a", 0) == 0:
            return prop.get("k")
        kfs = prop.get("k")
        if not isinstance(kfs, list) or not kfs:
            return None
        if len(kfs) == 1:
            return kfs[0].get("s")
        t_start = kfs[0].get("t", 0)
        t_end = kfs[-1].get("t", t_start)
        t_target = t_start + (t_end - t_start) * t_norm
        for i in range(len(kfs) - 1):
            k0, k1 = kfs[i], kfs[i + 1]
            t0, t1 = k0.get("t", 0), k1.get("t", 0)
            if t0 <= t_target <= t1:
                s0 = k0.get("s")
                s1 = k1.get("s") if "s" in k1 else k0.get("e")
                if isinstance(s0, list) and isinstance(s1, list) and t1 > t0:
                    f = (t_target - t0) / float(t1 - t0)
                    return [s0[j] + (s1[j] - s0[j]) * f for j in range(min(len(s0), len(s1)))]
                return s0
        return kfs[-1].get("s") or kfs[-2].get("e")

    def get_layer_matrix(ly, t_norm, seen=None):
        if seen is None:
            seen = set()
        ind = ly.get("ind")
        if ind in seen:
            return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if ind is not None:
            seen.add(ind)

        ks = ly.get("ks", {})
        pos = eval_prop(ks.get("p", {"a": 0, "k": [0, 0]}), t_norm) or [0, 0]
        anc = eval_prop(ks.get("a", {"a": 0, "k": [0, 0]}), t_norm) or [0, 0]
        scl = eval_prop(ks.get("s", {"a": 0, "k": [100, 100]}), t_norm) or [100, 100]
        rot = eval_prop(ks.get("r", {"a": 0, "k": 0}), t_norm) or 0
        if isinstance(rot, list):
            rot = rot[0] if rot else 0

        sx = (scl[0] if len(scl) > 0 else 100.0) / 100.0
        sy = (scl[1] if len(scl) > 1 else 100.0) / 100.0
        rad = math.radians(float(rot))
        c, s = math.cos(rad), math.sin(rad)

        a = c * sx
        b = s * sx
        c_m = -s * sy
        d = c * sy
        ax = anc[0] if len(anc) > 0 else 0.0
        ay = anc[1] if len(anc) > 1 else 0.0
        px = pos[0] if len(pos) > 0 else 0.0
        py = pos[1] if len(pos) > 1 else 0.0
        tx = px - (a * ax + c_m * ay)
        ty = py - (b * ax + d * ay)

        parent_id = ly.get("parent")
        if parent_id in layer_map:
            pa, pb, pc, pd, ptx, pty = get_layer_matrix(layer_map[parent_id], t_norm, seen)
            na = pa * a + pc * b
            nb = pb * a + pd * b
            nc = pa * c_m + pc * d
            nd = pb * c_m + pd * d
            ntx = pa * tx + pc * ty + ptx
            nty = pb * tx + pd * ty + pty
            return (na, nb, nc, nd, ntx, nty)
        return (a, b, c_m, d, tx, ty)

    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")
    found = False

    def collect_items(items, mat, t_norm):
        nonlocal min_x, min_y, max_x, max_y, found
        if not isinstance(items, list):
            return
        local_mat = mat
        for it in reversed(items):
            if it.get("ty") == "tr":
                ks = it
                pos = eval_prop(ks.get("p", {"a": 0, "k": [0, 0]}), t_norm) or [0, 0]
                anc = eval_prop(ks.get("a", {"a": 0, "k": [0, 0]}), t_norm) or [0, 0]
                scl = eval_prop(ks.get("s", {"a": 0, "k": [100, 100]}), t_norm) or [100, 100]
                rot = eval_prop(ks.get("r", {"a": 0, "k": 0}), t_norm) or 0
                if isinstance(rot, list):
                    rot = rot[0] if rot else 0
                sx = (scl[0] if len(scl) > 0 else 100.0) / 100.0
                sy = (scl[1] if len(scl) > 1 else 100.0) / 100.0
                rad = math.radians(float(rot))
                c, s = math.cos(rad), math.sin(rad)
                a, b, c_m, d = c * sx, s * sx, -s * sy, c * sy
                tx = pos[0] - (a * anc[0] + c_m * anc[1])
                ty = pos[1] - (b * anc[0] + d * anc[1])
                pa, pb, pc, pd, ptx, pty = local_mat
                local_mat = (
                    pa * a + pc * b,
                    pb * a + pd * b,
                    pa * c_m + pc * d,
                    pb * c_m + pd * d,
                    pa * tx + pc * ty + ptx,
                    pb * tx + pd * ty + pty,
                )
                break

        for it in items:
            ty = it.get("ty")
            if ty == "gr":
                collect_items(it.get("it", []), local_mat, t_norm)
            elif ty == "sh":
                shape_val = eval_prop(it.get("ks"), t_norm)
                if isinstance(shape_val, dict):
                    for pt in shape_val.get("v", []):
                        if len(pt) >= 2:
                            gx = local_mat[0] * pt[0] + local_mat[2] * pt[1] + local_mat[4]
                            gy = local_mat[1] * pt[0] + local_mat[3] * pt[1] + local_mat[5]
                            min_x, max_x = min(min_x, gx), max(max_x, gx)
                            min_y, max_y = min(min_y, gy), max(max_y, gy)
                            found = True
            elif ty in ("rc", "el"):
                sz = eval_prop(it.get("s"), t_norm) or [0, 0]
                ps = eval_prop(it.get("p"), t_norm) or [0, 0]
                hx, hy = sz[0] * 0.5, sz[1] * 0.5
                for cx_p, cy_p in ((ps[0] - hx, ps[1] - hy), (ps[0] + hx, ps[1] - hy), (ps[0] + hx, ps[1] + hy), (ps[0] - hx, ps[1] + hy)):
                    gx = local_mat[0] * cx_p + local_mat[2] * cy_p + local_mat[4]
                    gy = local_mat[1] * cx_p + local_mat[3] * cy_p + local_mat[5]
                    min_x, max_x = min(min_x, gx), max(max_x, gx)
                    min_y, max_y = min(min_y, gy), max(max_y, gy)
                    found = True

    for t_sample in (0.0, 0.25, 0.5, 0.75, 1.0):
        for ly in layers:
            if ly.get("ty") == 4:
                m = get_layer_matrix(ly, t_sample)
                collect_items(ly.get("shapes", []), m, t_sample)

    if not found or max_x <= min_x or max_y <= min_y:
        w = float(lottie_data.get("w", 512) or 512)
        h = float(lottie_data.get("h", 512) or 512)
        return (0.0, 0.0, w, h)
    return (min_x, min_y, max_x, max_y)


def wrap_lottie_with_effect(raw_lottie, effect_id="none"):
    data = json.loads(json.dumps(raw_lottie))
    data["tgs"] = 1
    data["fr"] = 60
    data["w"] = 512
    data["h"] = 512

    ip_orig = float(data.get("ip", 0) or 0)
    op_orig = float(data.get("op", 120) or 120)
    fr_orig = float(raw_lottie.get("fr", 60) or 60)
    dur_sec = (op_orig - ip_orig) / fr_orig if fr_orig > 0 else 2.0
    if dur_sec <= 0.1:
        dur_sec = 2.0
    if dur_sec > 3.0:
        dur_sec = 3.0
    total_frames = max(30, min(180, int(round(dur_sec * 60.0))))

    time_scale = total_frames / max(1.0, (op_orig - ip_orig))

    def remap_layer_time(ly):
        ly["ip"] = 0
        ly["op"] = total_frames
        ly["st"] = 0

        def scale_kfs(obj):
            if isinstance(obj, dict):
                if obj.get("a") == 1 and isinstance(obj.get("k"), list):
                    for kf in obj["k"]:
                        if isinstance(kf, dict) and "t" in kf:
                            kf["t"] = round((float(kf["t"]) - ip_orig) * time_scale, 2)
                for v in obj.values():
                    scale_kfs(v)
            elif isinstance(obj, list):
                for v in obj:
                    scale_kfs(v)

        scale_kfs(ly)

    bounds = _collect_lottie_bounds(raw_lottie)
    bx0, by0, bx1, by1 = bounds
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    cx = (bx0 + bx1) * 0.5
    cy = (by0 + by1) * 0.5

    target_dim = 512.0 if effect_id == "none" else 488.0
    fit_scale = (target_dim / max(bw, bh)) * 100.0

    existing_layers = data.get("layers", [])
    used_inds = {ly.get("ind") for ly in existing_layers if isinstance(ly.get("ind"), int)}
    fit_ind = 9998
    while fit_ind in used_inds:
        fit_ind -= 1

    for ly in existing_layers:
        remap_layer_time(ly)
        if "parent" not in ly or ly["parent"] is None:
            ly["parent"] = fit_ind

    fit_layer = {
        "ddd": 0,
        "ind": fit_ind,
        "ty": 3,
        "nm": "fit_root",
        "sr": 1,
        "parent": 9999,
        "ks": {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": 0},
            "p": {"a": 0, "k": [256.0, 256.0, 0]},
            "a": {"a": 0, "k": [round(cx, 2), round(cy, 2), 0]},
            "s": {"a": 0, "k": [round(fit_scale, 2), round(fit_scale, 2), 100]}
        },
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0
    }

    ctrl_layer = _create_anim_controller_layer(effect_id, total_frames)
    data["ip"] = 0
    data["op"] = total_frames
    data["layers"] = [ctrl_layer, fit_layer] + existing_layers
    return _pack_lottie_tgs(data)


def build_static_image_tgs(img_rgba, effect_id="none"):
    target_box = 512.0 if effect_id == "none" else 488.0
    presets = [
        (260, 0.28, 15, 1),
        (220, 0.34, 13, 1),
        (185, 0.42, 11, 0),
        (150, 0.52, 9, 0),
    ]
    total_frames = 120
    last_tgs = None
    for grid_sz, eps, n_cols, r_dig in presets:
        pal = extract_clean_palette([img_rgba], max_colors=n_cols)
        shapes = vectorize_pil_image(img_rgba, pal, grid_size=grid_sz, epsilon=eps, target_box=target_box, round_digits=r_dig)
        ctrl = _create_anim_controller_layer(effect_id, total_frames)
        shape_layer = {
            "ddd": 0,
            "ind": 1,
            "ty": 4,
            "nm": "vector_art",
            "sr": 1,
            "parent": 9999,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [256, 256, 0]},
                "a": {"a": 0, "k": [256, 256, 0]},
                "s": {"a": 0, "k": [100, 100, 100]}
            },
            "ao": 0,
            "shapes": shapes,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0
        }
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
            "layers": [ctrl, shape_layer]
        }
        tgs_bytes = _pack_lottie_tgs(lottie)
        last_tgs = tgs_bytes
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes
    return last_tgs


def build_animated_gif_tgs(frames_rgba, total_frames=120, effect_id="none"):
    target_box = 512.0 if effect_id == "none" else 488.0
    presets = [
        (16, 210, 0.30, 14, 1),
        (14, 190, 0.34, 13, 1),
        (12, 170, 0.38, 12, 1),
        (10, 150, 0.44, 10, 0),
        (8,  130, 0.50, 9,  0),
        (6,  110, 0.58, 8,  0),
    ]
    last_tgs = None
    n_src = len(frames_rgba)

    for max_f, grid_sz, eps, n_cols, r_dig in presets:
        use_f = min(n_src, max_f)
        if use_f <= 0:
            use_f = 1
        sampled = []
        for i in range(use_f):
            idx = int(((i + 0.5) * n_src) / use_f)
            idx = min(n_src - 1, max(0, idx))
            sampled.append(frames_rgba[idx])

        pal = extract_clean_palette(sampled[::max(1, len(sampled) // 5)], max_colors=n_cols)

        ticks_per_frame = max(2, int(round(total_frames / float(use_f))))
        aligned_total = max(16, min(180, ticks_per_frame * use_f))
        ticks_per_frame = max(2, aligned_total // use_f)
        aligned_total = ticks_per_frame * use_f

        ctrl = _create_anim_controller_layer(effect_id, aligned_total)
        layers = [ctrl]
        for i, fr_img in enumerate(sampled):
            shapes = vectorize_pil_image(fr_img, pal, grid_size=grid_sz, epsilon=eps, target_box=target_box, round_digits=r_dig)
            ip_f = i * ticks_per_frame
            op_f = (i + 1) * ticks_per_frame
            layers.append({
                "ddd": 0,
                "ind": i + 1,
                "ty": 4,
                "nm": f"f_{i}",
                "sr": 1,
                "parent": 9999,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256, 256, 0]},
                    "a": {"a": 0, "k": [256, 256, 0]},
                    "s": {"a": 0, "k": [100, 100, 100]}
                },
                "ao": 0,
                "shapes": shapes,
                "ip": ip_f,
                "op": op_f,
                "st": 0,
                "bm": 0
            })

        lottie = {
            "tgs": 1,
            "v": "5.7.4",
            "fr": 60,
            "ip": 0,
            "op": aligned_total,
            "w": 512,
            "h": 512,
            "nm": "anim_sticker",
            "ddd": 0,
            "assets": [],
            "layers": layers
        }
        tgs_bytes = _pack_lottie_tgs(lottie)
        last_tgs = tgs_bytes
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes
    return last_tgs


def generate_tgs(src_tuple, effect_id="none"):
    kind = src_tuple[0]
    if kind == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id=effect_id)
    elif kind == "gif_frames":
        if len(src_tuple) >= 3:
            frames, total_frames = src_tuple[1], src_tuple[2]
        else:
            val = src_tuple[1]
            if isinstance(val, tuple) and len(val) == 2:
                frames, total_frames = val
            else:
                frames, total_frames = val, 120
        return build_animated_gif_tgs(frames, total_frames=total_frames, effect_id=effect_id)
    elif kind == "image":
        return build_static_image_tgs(src_tuple[1], effect_id=effect_id)
    raise ValueError(f"Неизвестный тип источника: {kind}")
