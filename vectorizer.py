import io
import os
import re
import gzip
import json
import math
import shutil
import tempfile
import subprocess
from collections import Counter
from PIL import Image, ImageFilter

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
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:1024].lower()):
        if cairosvg is None:
            raise RuntimeError("Для SVG не установлена библиотека cairosvg.")
        return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    return raw_bytes


def _get_ffmpeg_bin():
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return None


def _decode_video_with_ffmpeg(raw_bytes, max_frames=120):
    ffmpeg_bin = _get_ffmpeg_bin()
    if not ffmpeg_bin:
        return None
    tmp_dir = tempfile.mkdtemp(prefix="tg_vid_")
    try:
        in_path = os.path.join(tmp_dir, "input_vid")
        with open(in_path, "wb") as f:
            f.write(raw_bytes)

        # Пробуем принудительно декодировать как VP9/VP8 с альфа-каналом (для .webm видеостикеров),
        # а при неудаче — стандартным авто-декодером ffmpeg
        attempts = [
            [ffmpeg_bin, "-y", "-vcodec", "libvpx-vp9", "-i", in_path, "-vf", "fps=30", "-frames:v", str(max_frames), os.path.join(tmp_dir, "frame_%04d.png")],
            [ffmpeg_bin, "-y", "-vcodec", "libvpx", "-i", in_path, "-vf", "fps=30", "-frames:v", str(max_frames), os.path.join(tmp_dir, "frame_%04d.png")],
            [ffmpeg_bin, "-y", "-i", in_path, "-vf", "fps=30", "-frames:v", str(max_frames), os.path.join(tmp_dir, "frame_%04d.png")],
        ]

        last_err = ""
        for cmd in attempts:
            for fn in os.listdir(tmp_dir):
                if fn.startswith("frame_"):
                    try:
                        os.remove(os.path.join(tmp_dir, fn))
                    except Exception:
                        pass
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            frame_files = sorted(fn for fn in os.listdir(tmp_dir) if fn.startswith("frame_") and fn.endswith(".png"))
            if frame_files:
                # Узнаём исходный FPS из вывода stderr
                fps = 30.0
                m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", proc.stderr)
                if m_fps:
                    try:
                        val = float(m_fps.group(1))
                        if 5.0 <= val <= 120.0:
                            fps = val
                    except Exception:
                        pass
                frames = []
                for fn in frame_files:
                    with Image.open(os.path.join(tmp_dir, fn)) as im:
                        frames.append((im.convert("RGBA"), 1000.0 / 30.0))
                return frames, fps
            if proc.stderr:
                lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
                last_err = " | ".join(lines[-4:]) if lines else proc.stderr[-300:]

        raise RuntimeError(f"FFmpeg: {last_err}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def extract_animation_frames(raw_bytes, is_video=False, max_frames=120):
    frames = []
    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            n_frames = getattr(im, "n_frames", 1)
            if n_frames > 1:
                step = max(1, n_frames // max_frames)
                for idx in range(0, n_frames, step):
                    if len(frames) >= max_frames:
                        break
                    im.seek(idx)
                    raw_dur = im.info.get("duration", 40)
                    dur = float(raw_dur) if raw_dur and raw_dur >= 15 else 40.0
                    frames.append((im.convert("RGBA"), dur * step))
                if len(frames) > 1:
                    total_ms = sum(d for _, d in frames)
                    total_frames = max(12, min(180, int(round(total_ms * 60.0 / 1000.0))))
                    return frames, total_frames
        except Exception:
            pass

    # Декодирование видео (MP4 / WebM видеостикеры Telegram)
    ff_res = _decode_video_with_ffmpeg(raw_bytes, max_frames=max_frames)
    if ff_res is not None:
        frames, _ = ff_res
        if frames:
            total_ms = sum(d for _, d in frames)
            total_frames = max(12, min(180, int(round(total_ms * 60.0 / 1000.0))))
            return frames, total_frames

    if iio is not None:
        try:
            vid_frames = iio.imread(io.BytesIO(raw_bytes), plugin="FFMPEG")
            n_src = len(vid_frames)
            if n_src > 0:
                step = max(1, n_src // max_frames)
                for idx in range(0, n_src, step):
                    if len(frames) >= max_frames:
                        break
                    arr = vid_frames[idx]
                    pil_im = Image.fromarray(arr).convert("RGBA")
                    frames.append((pil_im, (1000.0 / 30.0) * step))
                total_ms = sum(d for _, d in frames)
                total_frames = max(12, min(180, int(round(total_ms * 60.0 / 1000.0))))
                return frames, total_frames
        except Exception as e:
            raise RuntimeError(f"Ошибка чтения видео: {e}")

    raise RuntimeError("Не удалось прочитать видеофайл.")


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def _rgb_sat(rgb):
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx <= 1e-6:
        return 0.0
    return (mx - mn) / mx


def _rgb_lum(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def remove_solid_bg_if_opaque(img_rgba):
    w, h = img_rgba.size
    px = img_rgba.load()
    transparent_cnt = 0
    for y in range(h):
        for x in range(w):
            if px[x, y][3] < 40:
                transparent_cnt += 1
    if transparent_cnt > (w * h) * 0.15:
        return img_rgba

    border_colors = []
    for x in range(w):
        for y in (0, 1, h - 2, h - 1):
            if 0 <= y < h and px[x, y][3] >= 180:
                r, g, b, _ = px[x, y]
                border_colors.append((r // 8 * 8, g // 8 * 8, b // 8 * 8))
    for y in range(h):
        for x in (0, 1, w - 2, w - 1):
            if 0 <= x < w and px[x, y][3] >= 180:
                r, g, b, _ = px[x, y]
                border_colors.append((r // 8 * 8, g // 8 * 8, b // 8 * 8))

    if not border_colors:
        return img_rgba

    bg_color, bg_hits = Counter(border_colors).most_common(1)[0]
    if bg_hits < len(border_colors) * 0.45:
        return img_rgba

    out = img_rgba.copy()
    opx = out.load()
    visited = [[False] * w for _ in range(h)]
    stack = []

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y][x]:
                r, g, b, a = opx[x, y]
                if a < 40 or _rgb_dist_sq((r, g, b), bg_color) <= 1350:
                    visited[y][x] = True
                    stack.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y][x]:
                r, g, b, a = opx[x, y]
                if a < 40 or _rgb_dist_sq((r, g, b), bg_color) <= 1350:
                    visited[y][x] = True
                    stack.append((x, y))

    while stack:
        cx, cy = stack.pop()
        opx[cx, cy] = (0, 0, 0, 0)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx]:
                r, g, b, a = opx[nx, ny]
                if a < 40 or _rgb_dist_sq((r, g, b), bg_color) <= 1350:
                    visited[ny][nx] = True
                    stack.append((nx, ny))

    return out


def extract_clean_palette(images_rgba, max_colors=14):
    sampled_pixels = []
    for im in images_rgba:
        small = im.resize((120, 120), Image.Resampling.BILINEAR)
        for r, g, b, a in small.getdata():
            if a >= 185:
                sampled_pixels.append((r, g, b))

    if not sampled_pixels:
        return [(255, 255, 255)]

    n_px = len(sampled_pixels)
    side = max(1, int(math.sqrt(n_px)))
    flat = Image.new("RGB", (side, (n_px + side - 1) // side))
    padded = sampled_pixels + [sampled_pixels[-1]] * (flat.width * flat.height - n_px)
    flat.putdata(padded)

    q_im = flat.quantize(colors=min(48, max_colors * 3), method=Image.Quantize.MEDIANCUT)
    raw_pal = q_im.getpalette() or []
    counts = Counter(q_im.getdata())

    clusters = []
    for idx, cnt in counts.most_common():
        if idx * 3 + 2 < len(raw_pal):
            rgb = (raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2])
            clusters.append([rgb, cnt])

    # Разделяем тёмные контуры, яркие насыщенные акценты, чистый белый и остальные тона
    dark_clusters = [c for c in clusters if _rgb_lum(c[0]) < 110]
    white_clusters = [c for c in clusters if _rgb_lum(c[0]) >= 225 and _rgb_sat(c[0]) < 0.14]
    accent_clusters = [c for c in clusters if _rgb_lum(c[0]) >= 110 and _rgb_sat(c[0]) >= 0.42]
    other_clusters = [
        c for c in clusters
        if _rgb_lum(c[0]) >= 110 and not (_rgb_lum(c[0]) >= 225 and _rgb_sat(c[0]) < 0.14) and _rgb_sat(c[0]) < 0.42
    ]

    palette = []

    # 1. Тёмный контур (сохраняем реальный оттенок — угольный или тёмно-коричневый)
    if dark_clusters:
        dark_clusters.sort(key=lambda x: x[1], reverse=True)
        main_dark = dark_clusters[0][0]
        if _rgb_lum(main_dark) < 65 and _rgb_sat(main_dark) < 0.25:
            palette.append((26, 26, 30))
        else:
            palette.append(main_dark)
        for rgb, cnt in dark_clusters[1:]:
            if len(palette) < max_colors and _rgb_dist_sq(rgb, palette[0]) > 900 and cnt > n_px * 0.015:
                palette.append(rgb)

    # 2. Чистый белый (если есть в стикере)
    if white_clusters and len(palette) < max_colors:
        palette.append((255, 255, 255))

    # 3. Яркие акценты (клюв, язычок, сердечки — даже если занимают мало места)
    accent_clusters.sort(key=lambda x: x[1], reverse=True)
    for rgb, cnt in accent_clusters:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, p) > 420 for p in palette):
            palette.append(rgb)

    # 4. Остальные цвета и мягкие переходы (кожа, шерсть, тени)
    other_clusters.sort(key=lambda x: x[1], reverse=True)
    for rgb, cnt in other_clusters:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, p) > 380 for p in palette):
            palette.append(rgb)

    return palette if palette else [(255, 255, 255)]


def clean_grid_majority(grid, w, h, protected_indices, passes=1):
    for _ in range(passes):
        nxt = [row[:] for row in grid]
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                c = grid[y][x]
                if c < 0 or c in protected_indices:
                    continue
                same = 0
                counts = {}
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = grid[y + dy][x + dx]
                        if nc == c:
                            same += 1
                        elif nc >= 0:
                            counts[nc] = counts.get(nc, 0) + 1
                if same <= 1 and counts:
                    best_c, best_cnt = max(counts.items(), key=lambda kv: kv[1])
                    if best_cnt >= 5:
                        nxt[y][x] = best_c
        grid = nxt
    return grid


def trace_mask_contours(mask, w, h):
    edges = {}
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            if y == 0 or not mask[y - 1][x]:
                edges.setdefault((x, y), []).append((x + 1, y))
            if x == w - 1 or not mask[y][x + 1]:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if y == h - 1 or not mask[y + 1][x]:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or not mask[y][x - 1]:
                edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        curr = start
        loop = [curr]
        while True:
            nbrs = edges.get(curr)
            if not nbrs:
                break
            nxt = nbrs.pop()
            if not nbrs:
                del edges[curr]
            if nxt == start:
                break
            loop.append(nxt)
            curr = nxt
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def smooth_loop_chaikin_selective(pts, iterations=2, sharp_cos=-0.25):
    n = len(pts)
    if n < 4:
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
            is_sharp = False
            if l1 > 1e-6 and l2 > 1e-6:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a > sharp_cos:
                    is_sharp = True
            if is_sharp:
                nxt.append(p1)
            else:
                q = (0.75 * p1[0] + 0.25 * p2[0], 0.75 * p1[1] + 0.25 * p2[1])
                r = (0.25 * p1[0] + 0.75 * p2[0], 0.25 * p1[1] + 0.75 * p2[1])
                nxt.append(q)
                nxt.append(r)
        cur = nxt
    return cur


def rdp_simplify_closed(pts, epsilon):
    n = len(pts)
    if n <= 4:
        return pts
    max_d = -1.0
    split_idx = 0
    p0 = pts[0]
    for i in range(1, n):
        d = math.hypot(pts[i][0] - p0[0], pts[i][1] - p0[1])
        if d > max_d:
            max_d = d
            split_idx = i
    if split_idx == 0:
        return pts[:3]

    def _rdp_open(arr):
        if len(arr) <= 2:
            return list(arr)
        stack = [(0, len(arr) - 1)]
        keep = [False] * len(arr)
        keep[0] = True
        keep[-1] = True
        while stack:
            s, e = stack.pop()
            if e <= s + 1:
                continue
            ax, ay = arr[s]
            bx, by = arr[e]
            dx, dy = bx - ax, by - ay
            seg_len = math.hypot(dx, dy)
            best_dist = -1.0
            best_i = -1
            for k in range(s + 1, e):
                px, py = arr[k]
                if seg_len < 1e-8:
                    dist = math.hypot(px - ax, py - ay)
                else:
                    dist = abs(dy * px - dx * py + bx * ay - by * ax) / seg_len
                if dist > best_dist:
                    best_dist = dist
                    best_i = k
            if best_dist > epsilon and best_i != -1:
                keep[best_i] = True
                stack.append((s, best_i))
                stack.append((best_i, e))
        return [arr[i] for i in range(len(arr)) if keep[i]]

    part1 = _rdp_open(pts[: split_idx + 1])
    part2 = _rdp_open(pts[split_idx:] + [pts[0]])
    res = part1[:-1] + part2[:-1]
    return res if len(res) >= 3 else pts[:3]


def _fit_bezier_tangents(pts, tension=0.22, sharp_cos=-0.20, round_digits=1):
    n = len(pts)
    v_list, i_list, o_list = [], [], []
    for k in range(n):
        p_prev = pts[(k - 1) % n]
        p_curr = pts[k]
        p_next = pts[(k + 1) % n]

        v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)

        is_corner = True
        if l1 > 1e-5 and l2 > 1e-5:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a <= sharp_cos:
                is_corner = False

        vx = round(p_curr[0], round_digits)
        vy = round(p_curr[1], round_digits)
        v_list.append([vx, vy])

        if is_corner:
            i_list.append([0, 0])
            o_list.append([0, 0])
        else:
            tx = (p_next[0] - p_prev[0]) * tension
            ty = (p_next[1] - p_prev[1]) * tension
            ix = round(-tx, round_digits)
            iy = round(-ty, round_digits)
            ox = round(tx, round_digits)
            oy = round(ty, round_digits)
            i_list.append([ix, iy])
            o_list.append([ox, oy])

    return {"c": True, "v": v_list, "i": i_list, "o": o_list}


def _dilate_mask_4(mask, w, h, allowed_mask=None):
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and not out[ny][nx]:
                        if allowed_mask is None or allowed_mask[ny][nx]:
                            out[ny][nx] = True
    return out


def vectorize_pil_image(
    img_rgba,
    palette=None,
    grid_size=215,
    epsilon=0.38,
    min_area_px=3,
    round_digits=1,
    target_box=500.0,
):
    img_rgba = remove_solid_bg_if_opaque(img_rgba)
    bbox = img_rgba.getbbox()
    if not bbox:
        return []

    cropped = img_rgba.crop(bbox)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    if palette is None:
        palette = extract_clean_palette([cropped], max_colors=14)

    scale_to_grid = grid_size / float(max(cw, ch))
    gw = max(16, int(round(cw * scale_to_grid)))
    gh = max(16, int(round(ch * scale_to_grid)))

    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    spx = small.load()

    grid = [[-1] * gw for _ in range(gh)]
    rgb_cache = {}
    dark_indices = set()
    for idx, rgb in enumerate(palette):
        if _rgb_lum(rgb) < 110:
            dark_indices.add(idx)

    for y in range(gh):
        for x in range(gw):
            r, g, b, a = spx[x, y]
            if a < 175:
                continue
            key = (r >> 2, g >> 2, b >> 2)
            best_i = rgb_cache.get(key)
            if best_i is None:
                best_d = 10**12
                best_i = 0
                for idx, p_rgb in enumerate(palette):
                    d = _rgb_dist_sq((r, g, b), p_rgb)
                    if d < best_d:
                        best_d = d
                        best_i = idx
                rgb_cache[key] = best_i
            grid[y][x] = best_i

    grid = clean_grid_majority(grid, gw, gh, protected_indices=dark_indices, passes=1)

    scale_out = target_box / float(max(gw, gh))
    off_x = (512.0 - gw * scale_out) / 2.0
    off_y = (512.0 - gh * scale_out) / 2.0

    def _loops_to_lottie_group(loops, rgb_color, name):
        items = []
        for lp in loops:
            sm = smooth_loop_chaikin_selective(lp, iterations=2, sharp_cos=-0.25)
            simp = rdp_simplify_closed(sm, epsilon=epsilon)
            if len(simp) < 3:
                continue
            scaled = [(off_x + px * scale_out, off_y + py * scale_out) for px, py in simp]
            ks = _fit_bezier_tangents(scaled, tension=0.22, sharp_cos=-0.20, round_digits=round_digits)
            items.append({"ty": "sh", "ks": {"a": 0, "k": ks}})
        if not items:
            return None
        r, g, b = rgb_color
        items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
            "o": {"a": 0, "k": 100},
            "r": 1,
        })
        items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        })
        return {"ty": "gr", "nm": name, "it": items}

    shapes = []

    # 1. Базовая подложка контура (только если у стикера реально есть тёмная обводка)
    has_dark = len(dark_indices) > 0
    if has_dark:
        main_dark_idx = sorted(dark_indices, key=lambda i: _rgb_lum(palette[i]))[0]
        fg_mask = [[grid[y][x] >= 0 for x in range(gw)] for y in range(gh)]
        fg_loops = trace_mask_contours(fg_mask, gw, gh)
        fg_loops = [lp for lp in fg_loops if len(lp) >= max(8, min_area_px * 2)]
        base_grp = _loops_to_lottie_group(fg_loops, palette[main_dark_idx], "base_outline")
        if base_grp:
            shapes.append(base_grp)

    # Подсчёт площади каждого цвета в сетке
    color_counts = Counter()
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c >= 0:
                color_counts[c] += 1

    non_dark_mask = [[grid[y][x] >= 0 and grid[y][x] not in dark_indices for x in range(gw)] for y in range(gh)]

    # 2. Все цветные и белые заливки (от крупных к мелким)
    non_dark_sorted = [c for c, _ in color_counts.most_common() if c not in dark_indices]
    for c_idx in non_dark_sorted:
        cnt = color_counts[c_idx]
        if cnt < min_area_px:
            continue
        c_mask = [[grid[y][x] == c_idx for x in range(gw)] for y in range(gh)]
        # Микро-нахлёст только для крупных областей (>= 45 px), чтобы мелкие блики не раздувались
        if cnt >= 45:
            c_mask = _dilate_mask_4(c_mask, gw, gh, allowed_mask=non_dark_mask)
        c_loops = trace_mask_contours(c_mask, gw, gh)
        c_loops = [lp for lp in c_loops if len(lp) >= max(4, min_area_px)]
        grp = _loops_to_lottie_group(c_loops, palette[c_idx], f"fill_{c_idx}")
        if grp:
            shapes.append(grp)

    # 3. Внутренние тёмные детали (глаза, рот, усы, лапки — без внешнего контура, чтобы не раздувать край)
    if has_dark:
        for d_idx in sorted(dark_indices, key=lambda i: color_counts[i], reverse=True):
            if color_counts[d_idx] < min_area_px:
                continue
            d_mask = [[False] * gw for _ in range(gh)]
            for y in range(1, gh - 1):
                for x in range(1, gw - 1):
                    if grid[y][x] == d_idx:
                        # Внутренний тёмный пиксель (не граничит с прозрачным фоном)
                        if (
                            grid[y - 1][x] >= 0
                            and grid[y + 1][x] >= 0
                            and grid[y][x - 1] >= 0
                            and grid[y][x + 1] >= 0
                        ):
                            d_mask[y][x] = True
            d_loops = trace_mask_contours(d_mask, gw, gh)
            d_loops = [lp for lp in d_loops if len(lp) >= max(4, min_area_px)]
            d_grp = _loops_to_lottie_group(d_loops, palette[d_idx], f"detail_{d_idx}")
            if d_grp:
                shapes.append(d_grp)

    return shapes


def _collect_lottie_bounds(lottie_data):
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")

    def _upd(x, y):
        nonlocal min_x, min_y, max_x, max_y
        if x < min_x:
            min_x = x
        if x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        if y > max_y:
            max_y = y

    def _scan_ks(ks, ox=0.0, oy=0.0, sx=1.0, sy=1.0):
        if not isinstance(ks, dict):
            return
        k_val = ks.get("k")
        frames_k = []
        if isinstance(k_val, dict) and "v" in k_val:
            frames_k.append(k_val)
        elif isinstance(k_val, list):
            for kf in k_val:
                if isinstance(kf, dict):
                    for key in ("s", "e"):
                        val = kf.get(key)
                        if isinstance(val, list) and val and isinstance(val[0], dict) and "v" in val[0]:
                            frames_k.append(val[0])
                        elif isinstance(val, dict) and "v" in val:
                            frames_k.append(val)
        for sh_obj in frames_k:
            verts = sh_obj.get("v") or []
            in_t = sh_obj.get("i") or []
            out_t = sh_obj.get("o") or []
            for idx, v in enumerate(verts):
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    px = ox + float(v[0]) * sx
                    py = oy + float(v[1]) * sy
                    _upd(px, py)
                    if idx < len(in_t) and isinstance(in_t[idx], (list, tuple)) and len(in_t[idx]) >= 2:
                        _upd(px + float(in_t[idx][0]) * sx, py + float(in_t[idx][1]) * sy)
                    if idx < len(out_t) and isinstance(out_t[idx], (list, tuple)) and len(out_t[idx]) >= 2:
                        _upd(px + float(out_t[idx][0]) * sx, py + float(out_t[idx][1]) * sy)

    def _scan_items(items, ox=0.0, oy=0.0, sx=1.0, sy=1.0):
        if not isinstance(items, list):
            return
        for it in items:
            if not isinstance(it, dict):
                continue
            ty = it.get("ty")
            if ty == "sh":
                _scan_ks(it.get("ks"), ox, oy, sx, sy)
            elif ty == "gr":
                _scan_items(it.get("it"), ox, oy, sx, sy)
            elif ty in ("rc", "el"):
                p_prop = it.get("p", {}).get("k", [0, 0])
                s_prop = it.get("s", {}).get("k", [0, 0])
                if (
                    isinstance(p_prop, list) and len(p_prop) >= 2 and isinstance(p_prop[0], (int, float))
                    and isinstance(s_prop, list) and len(s_prop) >= 2 and isinstance(s_prop[0], (int, float))
                ):
                    cx = ox + float(p_prop[0]) * sx
                    cy = oy + float(p_prop[1]) * sy
                    hw = abs(float(s_prop[0]) * sx) * 0.5
                    hh = abs(float(s_prop[1]) * sy) * 0.5
                    _upd(cx - hw, cy - hh)
                    _upd(cx + hw, cy + hh)

    def _scan_layers(layers):
        if not isinstance(layers, list):
            return
        for lyr in layers:
            if not isinstance(lyr, dict):
                continue
            ks = lyr.get("ks") or {}
            pos_samples = [[0.0, 0.0]]
            p_k = ks.get("p", {}).get("k")
            if isinstance(p_k, list) and p_k:
                if isinstance(p_k[0], (int, float)) and len(p_k) >= 2:
                    pos_samples = [[float(p_k[0]), float(p_k[1])]]
                elif isinstance(p_k[0], dict):
                    tmp = []
                    for kf in p_k:
                        for key in ("s", "e"):
                            sv = kf.get(key)
                            if isinstance(sv, list) and len(sv) >= 2 and isinstance(sv[0], (int, float)):
                                tmp.append([float(sv[0]), float(sv[1])])
                    if tmp:
                        pos_samples = tmp

            anc = [0.0, 0.0]
            a_k = ks.get("a", {}).get("k")
            if isinstance(a_k, list) and len(a_k) >= 2 and isinstance(a_k[0], (int, float)):
                anc = [float(a_k[0]), float(a_k[1])]

            sc = [1.0, 1.0]
            s_k = ks.get("s", {}).get("k")
            if isinstance(s_k, list) and len(s_k) >= 2 and isinstance(s_k[0], (int, float)):
                sc = [float(s_k[0]) / 100.0, float(s_k[1]) / 100.0]

            if "shapes" in lyr:
                for p_xy in pos_samples:
                    ox = p_xy[0] - anc[0] * sc[0]
                    oy = p_xy[1] - anc[1] * sc[1]
                    _scan_items(lyr["shapes"], ox, oy, sc[0], sc[1])

    _scan_layers(lottie_data.get("layers"))
    for asset in lottie_data.get("assets") or []:
        if isinstance(asset, dict) and "layers" in asset:
            _scan_layers(asset["layers"])

    if min_x == float("inf") or max_x <= min_x or max_y <= min_y:
        w = float(lottie_data.get("w") or 512.0)
        h = float(lottie_data.get("h") or 512.0)
        return 0.0, 0.0, w, h

    return min_x, min_y, max_x, max_y


def wrap_lottie_with_effect(raw_bytes, effect_id="none"):
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    data = json.loads(raw_bytes.decode("utf-8"))

    fr = float(data.get("fr") or 60.0)
    ip = float(data.get("ip") or 0.0)
    op = float(data.get("op") or 120.0)
    dur_sec = max(0.25, min(3.0, (op - ip) / max(1.0, fr)))
    total_frames = max(15, min(180, int(round(dur_sec * 60.0))))

    min_x, min_y, max_x, max_y = _collect_lottie_bounds(data)
    bw = max(1.0, max_x - min_x)
    bh = max(1.0, max_y - min_y)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0

    target_size = 504.0 if effect_id == "none" else 486.0
    fit_scale = (target_size / max(bw, bh)) * 100.0

    layers = data.get("layers") or []
    for lyr in layers:
        if isinstance(lyr, dict) and "parent" not in lyr:
            lyr["parent"] = 9999

    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
    ctrl_layer = {
        "ddd": 0,
        "ind": 9999,
        "ty": 3,
        "nm": "anim_controller",
        "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [round(cx, 2), round(cy, 2), 0]},
            "s": {"a": 0, "k": [round(fit_scale, 2), round(fit_scale, 2), 100]}
            if effect_id == "none"
            else {
                "a": 1,
                "k": [
                    {
                        **kf,
                        "s": [round(kf["s"][0] * fit_scale / 100.0, 2), round(kf["s"][1] * fit_scale / 100.0, 2)],
                    }
                    for kf in scale_kf
                ],
            },
        },
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0,
    }
    layers.append(ctrl_layer)

    data["tgs"] = 1
    data["fr"] = 60
    data["ip"] = 0
    data["op"] = total_frames
    data["w"] = 512
    data["h"] = 512
    data["layers"] = layers

    packed = gzip.compress(json.dumps(data, separators=(",", ":")).encode("utf-8"), compresslevel=9)
    return packed, total_frames


def _pack_lottie_tgs(layers, total_frames=120):
    doc = {
        "v": "5.7.4",
        "tgs": 1,
        "fr": 60,
        "ip": 0,
        "op": total_frames,
        "w": 512,
        "h": 512,
        "nm": "sticker",
        "ddd": 0,
        "assets": [],
        "layers": layers,
    }
    return gzip.compress(json.dumps(doc, separators=(",", ":")).encode("utf-8"), compresslevel=9)


def build_static_or_effect_tgs(img_rgba, effect_id="none"):
    total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
    target_box = 504.0 if effect_id == "none" else 486.0

    presets = [
        (235, 0.34, 3, 1, 14),
        (205, 0.42, 4, 1, 12),
        (175, 0.52, 5, 0, 10),
        (145, 0.65, 6, 0, 8),
    ]
    best_tgs = None
    for grid_sz, eps, min_area, rnd, max_col in presets:
        pal = extract_clean_palette([img_rgba], max_colors=max_col)
        shapes = vectorize_pil_image(
            img_rgba,
            palette=pal,
            grid_size=grid_sz,
            epsilon=eps,
            min_area_px=min_area,
            round_digits=rnd,
            target_box=target_box,
        )
        layer = {
            "ddd": 0,
            "ind": 1,
            "ty": 4,
            "nm": "vector_sticker",
            "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf} if effect_id != "none" else {"a": 0, "k": 100},
                "r": {"a": 1, "k": rot_kf} if effect_id != "none" else {"a": 0, "k": 0},
                "p": {"a": 1, "k": pos_kf} if effect_id != "none" else {"a": 0, "k": [256, 256]},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_kf} if effect_id != "none" else {"a": 0, "k": [100, 100]},
            },
            "ao": 0,
            "shapes": shapes,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        }
        packed = _pack_lottie_tgs([layer], total_frames=total_frames)
        best_tgs = packed
        if len(packed) <= 62 * 1024:
            return packed, total_frames
    return best_tgs, total_frames


def build_animated_gif_tgs(frames_list, total_frames=120, effect_id="none"):
    if not frames_list:
        raise ValueError("Пустой список кадров.")
    if len(frames_list) == 1:
        return build_static_or_effect_tgs(frames_list[0][0], effect_id=effect_id)

    total_frames = max(12, min(180, int(total_frames)))
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
    target_box = 504.0 if effect_id == "none" else 486.0

    presets = [
        (14, 210, 0.36, 3, 1, 14),
        (12, 190, 0.42, 4, 1, 13),
        (10, 170, 0.48, 4, 0, 12),
        (9, 150, 0.55, 5, 0, 10),
        (8, 132, 0.62, 6, 0, 9),
        (7, 114, 0.70, 7, 0, 8),
        (6, 98, 0.78, 8, 0, 7),
    ]

    best_tgs = None
    n_src = len(frames_list)

    for max_f, grid_sz, eps, min_area, rnd, max_col in presets:
        n_use = min(max_f, n_src)
        indices = [min(n_src - 1, int((i + 0.5) * n_src / n_use)) for i in range(n_use)]
        chosen_imgs = [frames_list[idx][0] for idx in indices]

        sample_imgs = [chosen_imgs[0], chosen_imgs[len(chosen_imgs) // 2], chosen_imgs[-1]]
        palette = extract_clean_palette(sample_imgs, max_colors=max_col)

        ticks_per_frame = max(1, int(round(total_frames / float(n_use))))
        aligned_total = max(12, min(180, ticks_per_frame * n_use))

        layers = []
        for i, im in enumerate(chosen_imgs):
            shapes = vectorize_pil_image(
                im,
                palette=palette,
                grid_size=grid_sz,
                epsilon=eps,
                min_area_px=min_area,
                round_digits=rnd,
                target_box=target_box,
            )
            ip_f = i * ticks_per_frame
            op_f = aligned_total if i == n_use - 1 else (i + 1) * ticks_per_frame
            layers.append({
                "ddd": 0,
                "ind": i + 1,
                "ty": 4,
                "nm": f"f_{i}",
                "parent": 9999,
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256, 256]},
                    "a": {"a": 0, "k": [256, 256]},
                    "s": {"a": 0, "k": [100, 100]},
                },
                "ao": 0,
                "shapes": shapes,
                "ip": ip_f,
                "op": op_f,
                "st": ip_f,
                "bm": 0,
            })

        if aligned_total != total_frames:
            pos_kf_u, scale_kf_u, rot_kf_u, op_kf_u = build_keyframes(effect_id, total_frames=aligned_total)
        else:
            pos_kf_u, scale_kf_u, rot_kf_u, op_kf_u = pos_kf, scale_kf, rot_kf, op_kf

        layers.append({
            "ddd": 0,
            "ind": 9999,
            "ty": 3,
            "nm": "anim_controller",
            "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf_u} if effect_id != "none" else {"a": 0, "k": 100},
                "r": {"a": 1, "k": rot_kf_u} if effect_id != "none" else {"a": 0, "k": 0},
                "p": {"a": 1, "k": pos_kf_u} if effect_id != "none" else {"a": 0, "k": [256, 256]},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_kf_u} if effect_id != "none" else {"a": 0, "k": [100, 100]},
            },
            "ao": 0,
            "ip": 0,
            "op": aligned_total,
            "st": 0,
            "bm": 0,
        })

        packed = _pack_lottie_tgs(layers, total_frames=aligned_total)
        best_tgs = packed
        if len(packed) <= 62 * 1024:
            return packed, aligned_total

    return best_tgs, total_frames


def generate_tgs(src_tuple, effect_id="none"):
    src_type = src_tuple[0]
    if src_type == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id=effect_id)
    if src_type == "gif_frames":
        payload = src_tuple[1]
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], list):
            frames_list, total_frames = payload
        else:
            frames_list = payload
            total_frames = src_tuple[2] if len(src_tuple) > 2 else 120
        return build_animated_gif_tgs(frames_list, total_frames=total_frames, effect_id=effect_id)
    if src_type == "image":
        return build_static_or_effect_tgs(src_tuple[1], effect_id=effect_id)
    raise ValueError(f"Неизвестный тип источника: {src_type}")
