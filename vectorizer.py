import io
import os
import re
import gzip
import json
import math
import zlib
import struct
import subprocess
import tempfile
from collections import deque
from PIL import Image, ImageSequence

try:
    import cairosvg
except Exception:
    cairosvg = None

try:
    from effects import build_keyframes
except Exception:
    build_keyframes = None


def rasterize_svg_if_needed(raw_bytes: bytes) -> bytes:
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or b"<svg" in head.lower():
        if cairosvg is None:
            raise RuntimeError("Для конвертации SVG требуется библиотека cairosvg.")
        return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    return raw_bytes


def _decode_video_with_ffmpeg(raw_bytes: bytes):
    suffix = ".webm" if b"webm" in raw_bytes[:64].lower() else ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name

        fps = 24.0
        probe = subprocess.run(
            ["ffmpeg", "-i", tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", probe.stderr)
        if m_fps:
            val = float(m_fps.group(1))
            if 1.0 <= val <= 120.0:
                fps = val

        decoders = [["-vcodec", "libvpx-vp9"], ["-vcodec", "libvpx"], []]
        out_data = b""
        for dec in decoders:
            cmd = ["ffmpeg", "-y"] + dec + [
                "-i", tmp_path,
                "-f", "image2pipe",
                "-vcodec", "png",
                "-pix_fmt", "rgba",
                "pipe:1",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.stdout and b"\x89PNG\r\n\x1a\n" in res.stdout:
                out_data = res.stdout
                break

        if not out_data:
            err_tail = probe.stderr.strip().splitlines()[-1] if probe.stderr else "unknown ffmpeg error"
            raise RuntimeError(f"Ошибка чтения видео: {err_tail}")

        sig = b"\x89PNG\r\n\x1a\n"
        parts = out_data.split(sig)
        frames = []
        for p in parts[1:]:
            png_bytes = sig + p
            try:
                im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
                frames.append(im)
            except Exception:
                continue

        if not frames:
            raise RuntimeError("Не удалось извлечь кадры из видео.")

        step_ms = 1000.0 / fps
        total_ms = len(frames) * step_ms
        total_ticks = max(12, min(180, int(round((total_ms / 1000.0) * 60.0))))
        return frames, total_ticks
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def extract_animation_frames(raw_bytes: bytes, is_video: bool = False):
    if is_video:
        return _decode_video_with_ffmpeg(raw_bytes)

    try:
        im = Image.open(io.BytesIO(raw_bytes))
        frames = []
        durations = []
        for frame in ImageSequence.Iterator(im):
            rgba = frame.convert("RGBA")
            frames.append(rgba)
            dur = frame.info.get("duration", 40)
            if not isinstance(dur, (int, float)) or dur <= 0:
                dur = 40
            durations.append(float(dur))

        if len(frames) <= 1:
            return frames, 60

        total_ms = sum(durations)
        if total_ms <= 0:
            total_ms = len(frames) * 40.0
        total_ticks = max(12, min(180, int(round((total_ms / 1000.0) * 60.0))))
        return frames, total_ticks
    except Exception:
        return _decode_video_with_ffmpeg(raw_bytes)


def remove_solid_bg_if_opaque(img: Image.Image) -> Image.Image:
    w, h = img.size
    px = img.load()
    transparent_cnt = 0
    for y in range(h):
        for x in range(w):
            if px[x, y][3] < 200:
                transparent_cnt += 1
    if transparent_cnt > (w * h) * 0.18:
        return img

    corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
    bg_samples = [c[:3] for c in corners if c[3] >= 200]
    if not bg_samples:
        return img

    bg_r = sum(c[0] for c in bg_samples) // len(bg_samples)
    bg_g = sum(c[1] for c in bg_samples) // len(bg_samples)
    bg_b = sum(c[2] for c in bg_samples) // len(bg_samples)

    def is_bg(r, g, b, a):
        if a < 180:
            return True
        dr = r - bg_r
        dg = g - bg_g
        db = b - bg_b
        return (dr * dr + dg * dg + db * db) <= 950

    visited = [[False] * w for _ in range(h)]
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not visited[y][x] and is_bg(*px[x, y]):
                visited[y][x] = True
                q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y][x] and is_bg(*px[x, y]):
                visited[y][x] = True
                q.append((x, y))

    if not q:
        return img

    out = img.copy()
    opx = out.load()
    while q:
        cx, cy = q.popleft()
        opx[cx, cy] = (0, 0, 0, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx]:
                if is_bg(*px[nx, ny]):
                    visited[ny][nx] = True
                    q.append((nx, ny))
    return out


def _rgb_sat(r: int, g: int, b: int) -> float:
    mx = max(r, g, b)
    if mx == 0:
        return 0.0
    mn = min(r, g, b)
    return (mx - mn) / float(mx)


def _rgb_lum(r: int, g: int, b: int) -> float:
    return 0.299 * r + 0.587 * g + 0.114 * b


def _resize_rgba_clean(im: Image.Image, size: tuple) -> Image.Image:
    r, g, b, a = im.split()
    rgb_sm = Image.merge("RGB", (r, g, b)).resize(size, Image.Resampling.LANCZOS)
    a_sm = a.resize(size, Image.Resampling.BILINEAR)
    rr, gg, bb = rgb_sm.split()
    return Image.merge("RGBA", (rr, gg, bb, a_sm))


def extract_clean_palette(images, max_colors=10):
    freq = {}
    for im in images:
        w, h = im.size
        px = im.load()
        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                if a < 180:
                    continue
                key = (r >> 2, g >> 2, b >> 2)
                if key in freq:
                    item = freq[key]
                    item[0] += r
                    item[1] += g
                    item[2] += b
                    item[3] += 1
                else:
                    freq[key] = [r, g, b, 1]

    if not freq:
        return [(20, 20, 22)]

    clusters = []
    for sr, sg, sb, cnt in freq.values():
        clusters.append([cnt, sr // cnt, sg // cnt, sb // cnt])
    clusters.sort(key=lambda x: x[0], reverse=True)

    dark_pts = [c for c in clusters if _rgb_lum(c[1], c[2], c[3]) < 105]
    white_pts = [
        c for c in clusters
        if _rgb_lum(c[1], c[2], c[3]) >= 224 and _rgb_sat(c[1], c[2], c[3]) < 0.16
    ]

    palette = []
    if dark_pts:
        tot_d = sum(c[0] for c in dark_pts)
        dr = sum(c[0] * c[1] for c in dark_pts) // tot_d
        dg = sum(c[0] * c[2] for c in dark_pts) // tot_d
        db = sum(c[0] * c[3] for c in dark_pts) // tot_d
        if max(dr, dg, db) - min(dr, dg, db) < 18:
            v = min(dr, dg, db)
            palette.append((v, v, min(255, v + 2)))
        else:
            palette.append((dr, dg, db))

    if white_pts:
        palette.append((255, 255, 255))

    accents = [
        c for c in clusters
        if _rgb_lum(c[1], c[2], c[3]) >= 105 and _rgb_sat(c[1], c[2], c[3]) >= 0.40
    ]
    others = [
        c for c in clusters
        if _rgb_lum(c[1], c[2], c[3]) >= 105
    ]

    for pool, thresh in ((accents, 650), (others, 600)):
        for cnt, r, g, b in pool:
            if len(palette) >= max_colors:
                break
            too_close = False
            for pr, pg, pb in palette:
                d2 = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                if d2 < thresh:
                    too_close = True
                    break
            if not too_close:
                palette.append((r, g, b))

    if not palette:
        palette.append((20, 20, 22))
    return palette


def build_color_grid(im: Image.Image, palette):
    w, h = im.size
    px = im.load()
    grid = [[-1] * w for _ in range(h)]
    cache = {}
    pal_len = len(palette)

    for y in range(h):
        row = grid[y]
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < 180:
                continue
            key = (r >> 1, g >> 1, b >> 1)
            idx = cache.get(key)
            if idx is None:
                best_i = 0
                best_d = 10 ** 9
                for i in range(pal_len):
                    pr, pg, pb = palette[i]
                    d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                    if d < best_d:
                        best_d = d
                        best_i = i
                cache[key] = best_i
                idx = best_i
            row[x] = idx
    return grid


def clean_grid_majority(grid, dark_indices, passes=1):
    h = len(grid)
    w = len(grid[0])
    for _ in range(passes):
        nxt = [row[:] for row in grid]
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                c = grid[y][x]
                if c < 0:
                    continue
                counts = {}
                same_dark = 0
                for dy in (-1, 0, 1):
                    r_row = grid[y + dy]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = r_row[x + dx]
                        if nc >= 0:
                            counts[nc] = counts.get(nc, 0) + 1
                            if nc in dark_indices:
                                same_dark += 1
                if not counts:
                    continue
                if c in dark_indices:
                    if same_dark == 0:
                        non_dark = {k: v for k, v in counts.items() if k not in dark_indices}
                        if non_dark:
                            nxt[y][x] = max(non_dark.items(), key=lambda kv: kv[1])[0]
                    continue
                best_c, best_n = max(counts.items(), key=lambda kv: kv[1])
                if best_c != c and best_n >= 6:
                    nxt[y][x] = best_c
        grid = nxt
    return grid


def dilate_mask_4(mask, allowed_mask):
    h = len(mask)
    w = len(mask[0])
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                if x > 0 and allowed_mask[y][x - 1]:
                    out[y][x - 1] = True
                if x + 1 < w and allowed_mask[y][x + 1]:
                    out[y][x + 1] = True
                if y > 0 and allowed_mask[y - 1][x]:
                    out[y - 1][x] = True
                if y + 1 < h and allowed_mask[y + 1][x]:
                    out[y + 1][x] = True
    return out


def trace_mask_contours(mask):
    h = len(mask)
    w = len(mask[0])
    adj = {}

    def add_edge(p1, p2):
        adj.setdefault(p1, []).append(p2)

    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            if y == 0 or not mask[y - 1][x]:
                add_edge((x, y), (x + 1, y))
            if x + 1 == w or not row[x + 1]:
                add_edge((x + 1, y), (x + 1, y + 1))
            if y + 1 == h or not mask[y + 1][x]:
                add_edge((x + 1, y + 1), (x, y + 1))
            if x == 0 or not row[x - 1]:
                add_edge((x, y + 1), (x, y))

    loops = []
    while adj:
        start = next(iter(adj))
        pts = [start]
        curr = start
        prev_dir = None
        while True:
            nbrs = adj.get(curr)
            if not nbrs:
                break
            chosen_idx = 0
            if prev_dir is not None and len(nbrs) > 1:
                for i, cand in enumerate(nbrs):
                    d = (cand[0] - curr[0], cand[1] - curr[1])
                    if d != (-prev_dir[0], -prev_dir[1]):
                        chosen_idx = i
                        break
            nxt = nbrs.pop(chosen_idx)
            if not nbrs:
                del adj[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            pts.append(curr)

        if len(pts) >= 3:
            merged = []
            n = len(pts)
            for i in range(n):
                p_prev = pts[(i - 1) % n]
                p_curr = pts[i]
                p_next = pts[(i + 1) % n]
                dx1 = p_curr[0] - p_prev[0]
                dy1 = p_curr[1] - p_prev[1]
                dx2 = p_next[0] - p_curr[0]
                dy2 = p_next[1] - p_curr[1]
                if dx1 * dy2 - dy1 * dx2 != 0:
                    merged.append((float(p_curr[0]), float(p_curr[1])))
            if len(merged) >= 3:
                loops.append(merged)
    return loops


def smooth_diagonal_stairs(pts, iterations=2):
    n = len(pts)
    if n < 5:
        return pts
    res = list(pts)
    for _ in range(iterations):
        nxt = []
        m = len(res)
        for i in range(m):
            p0 = res[(i - 1) % m]
            p1 = res[i]
            p2 = res[(i + 1) % m]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 1e-5 and l2 > 1e-5:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < 0.42:
                    nxt.append(p1)
                    continue
            nxt.append((0.25 * p0[0] + 0.5 * p1[0] + 0.25 * p2[0],
                        0.25 * p0[1] + 0.5 * p1[1] + 0.25 * p2[1]))
        res = nxt
    return res


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 4 or epsilon <= 0:
        return pts
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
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
        len_sq = dx * dx + dy * dy
        max_d = -1.0
        idx = -1
        for i in range(s + 1, e):
            px, py = pts[i]
            if len_sq == 0.0:
                d = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / len_sq
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                projx = ax + t * dx
                projy = ay + t * dy
                d = (px - projx) ** 2 + (py - projy) ** 2
            if d > max_d:
                max_d = d
                idx = i
        if max_d > eps_sq and idx != -1:
            keep[idx] = True
            stack.append((s, idx))
            stack.append((idx, e))

    out = [pts[i] for i in range(n) if keep[i]]
    return out if len(out) >= 3 else pts


def _fit_ellipse_bezier(pts, round_digits=1):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    rx = max(0.5, (max_x - min_x) * 0.5)
    ry = max(0.5, (max_y - min_y) * 0.5)
    k = 0.55228475
    kx = rx * k
    ky = ry * k

    def fmt(val):
        return round(val, round_digits) if round_digits > 0 else int(round(val))

    v = [
        [fmt(cx), fmt(cy - ry)],
        [fmt(cx + rx), fmt(cy)],
        [fmt(cx), fmt(cy + ry)],
        [fmt(cx - rx), fmt(cy)],
    ]
    i_t = [
        [fmt(-kx), 0],
        [0, fmt(-ky)],
        [fmt(kx), 0],
        [0, fmt(ky)],
    ]
    o_t = [
        [fmt(kx), 0],
        [0, fmt(ky)],
        [fmt(-kx), 0],
        [0, fmt(-ky)],
    ]
    return {"c": True, "v": v, "i": i_t, "o": o_t}


def _fit_bezier_tangents(pts, round_digits=1, is_oval=False):
    if is_oval:
        return _fit_ellipse_bezier(pts, round_digits=max(1, round_digits))

    n = len(pts)
    verts = []
    in_t = []
    out_t = []

    def fmt(val):
        return round(val, round_digits) if round_digits > 0 else int(round(val))

    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]

        verts.append([fmt(p_curr[0]), fmt(p_curr[1])])

        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)

        if l1 > 1e-4 and l2 > 1e-4:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
        else:
            cos_a = -1.0

        if cos_a < 0.42:
            in_t.append([0, 0])
            out_t.append([0, 0])
        else:
            chord_x = p_next[0] - p_prev[0]
            chord_y = p_next[1] - p_prev[1]
            chord_len = math.hypot(chord_x, chord_y)
            if chord_len > 1e-4:
                ux, uy = chord_x / chord_len, chord_y / chord_len
                in_len = min(l1 * 0.34, chord_len * 0.22)
                out_len = min(l2 * 0.34, chord_len * 0.22)
                in_t.append([fmt(-ux * in_len), fmt(-uy * in_len)])
                out_t.append([fmt(ux * out_len), fmt(uy * out_len)])
            else:
                in_t.append([0, 0])
                out_t.append([0, 0])

    return {"c": True, "v": verts, "i": in_t, "o": out_t}


def _make_lottie_shape_group(loops_ks, rgb, name="g"):
    items = []
    for ks in loops_ks:
        items.append({"ty": "sh", "ks": {"a": 0, "k": ks}})
    items.append({
        "ty": "fl",
        "c": {"a": 0, "k": [round(rgb[0] / 255.0, 4), round(rgb[1] / 255.0, 4), round(rgb[2] / 255.0, 4), 1]},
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


def vectorize_pil_image(
    im: Image.Image,
    palette=None,
    grid_size=185,
    epsilon=0.36,
    round_digits=1,
    target_box=492.0,
):
    im_clean = remove_solid_bg_if_opaque(im.convert("RGBA"))
    bbox = im_clean.getbbox()
    if not bbox:
        return [], 1.0

    cropped = im_clean.crop(bbox)
    cw, ch = cropped.size
    scale_grid = grid_size / float(max(cw, ch))
    gw = max(16, int(round(cw * scale_grid)))
    gh = max(16, int(round(ch * scale_grid)))

    small = _resize_rgba_clean(cropped, (gw, gh))
    if palette is None:
        palette = extract_clean_palette([small], max_colors=10)

    dark_indices = {
        i for i, rgb in enumerate(palette) if _rgb_lum(rgb[0], rgb[1], rgb[2]) < 105
    }
    grid = build_color_grid(small, palette)
    grid = clean_grid_majority(grid, dark_indices, passes=1)

    fg_mask = [[grid[y][x] >= 0 for x in range(gw)] for y in range(gh)]
    non_dark_mask = [
        [grid[y][x] >= 0 and grid[y][x] not in dark_indices for x in range(gw)]
        for y in range(gh)
    ]

    area_counts = {}
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c >= 0:
                area_counts[c] = area_counts.get(c, 0) + 1

    scale_out = target_box / float(max(gw, gh))
    off_x = (512.0 - gw * scale_out) * 0.5
    off_y = (512.0 - gh * scale_out) * 0.5

    def build_layer_shapes(mask, rgb, layer_name, min_loop_area=1.5, allow_oval=False):
        loops = trace_mask_contours(mask)
        ks_list = []
        for lp in loops:
            area = 0.0
            perim = 0.0
            m = len(lp)
            for i in range(m):
                p1 = lp[i]
                p2 = lp[(i + 1) % m]
                area += p1[0] * p2[1] - p2[0] * p1[1]
                perim += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            abs_area = abs(area) * 0.5
            if abs_area < min_loop_area:
                continue

            is_oval = False
            if allow_oval and perim > 1e-4 and abs_area <= 85.0:
                circularity = (4.0 * math.pi * abs_area) / (perim * perim)
                xs = [p[0] for p in lp]
                ys = [p[1] for p in lp]
                bw = max(xs) - min(xs)
                bh = max(ys) - min(ys)
                aspect = max(bw, bh) / max(1.0, min(bw, bh))
                if circularity >= 0.60 and aspect <= 1.85:
                    is_oval = True

            if is_oval:
                scaled = [(p[0] * scale_out + off_x, p[1] * scale_out + off_y) for p in lp]
                ks_list.append(_fit_bezier_tangents(scaled, round_digits=1, is_oval=True))
            else:
                simp = rdp_simplify(lp, epsilon)
                sm = smooth_diagonal_stairs(simp, iterations=2)
                scaled = [(p[0] * scale_out + off_x, p[1] * scale_out + off_y) for p in sm]
                ks_list.append(_fit_bezier_tangents(scaled, round_digits=round_digits, is_oval=False))

        if not ks_list:
            return None
        return _make_lottie_shape_group(ks_list, rgb, name=layer_name)

    top_groups = []
    mid_groups = []
    bottom_groups = []

    if dark_indices:
        main_dark_idx = max(dark_indices, key=lambda idx: area_counts.get(idx, 0))
        base_grp = build_layer_shapes(fg_mask, palette[main_dark_idx], "base_outline", min_loop_area=3.5, allow_oval=False)
        if base_grp:
            bottom_groups.append(base_grp)

    sorted_colors = sorted(area_counts.items(), key=lambda kv: kv[1], reverse=True)
    for c_idx, cnt in sorted_colors:
        mask = [[grid[y][x] == c_idx for x in range(gw)] for y in range(gh)]
        if c_idx in dark_indices:
            grp = build_layer_shapes(mask, palette[c_idx], f"dark_{c_idx}", min_loop_area=1.3, allow_oval=True)
            if grp:
                top_groups.append(grp)
        else:
            if cnt >= 35:
                mask = dilate_mask_4(mask, non_dark_mask)
            grp = build_layer_shapes(mask, palette[c_idx], f"color_{c_idx}", min_loop_area=1.5, allow_oval=True)
            if grp:
                mid_groups.append(grp)

    ordered = top_groups + mid_groups + bottom_groups
    return ordered, 1.0


def _pack_tgs(lottie_dict: dict) -> bytes:
    raw = json.dumps(lottie_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)


def _apply_effect_wrapper(inner_layers: list, total_frames: int, effect_id: str, scale_factor: float = 1.0):
    if effect_id and effect_id != "none" and build_keyframes is not None:
        res = build_keyframes(effect_id, total_frames)
        if isinstance(res, tuple) and len(res) == 4:
            pos_kf, scale_kf, rot_kf, op_kf = res
            if abs(scale_factor - 1.0) > 1e-3:
                for kf in scale_kf:
                    if isinstance(kf.get("s"), list) and len(kf["s"]) >= 2:
                        kf["s"][0] = round(kf["s"][0] * scale_factor, 2)
                        kf["s"][1] = round(kf["s"][1] * scale_factor, 2)
            ks = {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [256, 256, 0]},
                "s": {"a": 1, "k": scale_kf},
            }
        elif isinstance(res, dict):
            ks = res
        else:
            s_val = round(scale_factor * 100.0, 2)
            ks = {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [256, 256, 0]},
                "a": {"a": 0, "k": [256, 256, 0]},
                "s": {"a": 0, "k": [s_val, s_val, 100]},
            }
    else:
        s_val = round(scale_factor * 100.0, 2)
        ks = {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": 0},
            "p": {"a": 0, "k": [256, 256, 0]},
            "a": {"a": 0, "k": [256, 256, 0]},
            "s": {"a": 0, "k": [s_val, s_val, 100]},
        }

    ctrl_layer = {
        "ddd": 0,
        "ind": 999,
        "ty": 3,
        "nm": "anim_controller",
        "sr": 1,
        "ks": ks,
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0,
    }
    for lyr in inner_layers:
        lyr["parent"] = 999
    return inner_layers + [ctrl_layer]


def build_static_image_tgs(im: Image.Image, effect_id: str = "none") -> bytes:
    total_frames = 60 if (effect_id and effect_id != "none") else 12
    target_box = 476.0 if (effect_id and effect_id != "none") else 496.0
    presets = [
        (225, 0.30, 1, 12),
        (190, 0.36, 1, 10),
        (160, 0.44, 0, 8),
        (130, 0.54, 0, 7),
    ]
    best_tgs = None
    for g_size, eps, r_dig, max_c in presets:
        sample_im = _resize_rgba_clean(im, (min(220, im.width), min(220, im.height)))
        pal = extract_clean_palette([sample_im], max_colors=max_c)
        shapes, _ = vectorize_pil_image(
            im,
            palette=pal,
            grid_size=g_size,
            epsilon=eps,
            round_digits=r_dig,
            target_box=target_box,
        )
        layer = {
            "ddd": 0,
            "ind": 1,
            "ty": 4,
            "nm": "vector_art",
            "sr": 1,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [256, 256, 0]},
                "a": {"a": 0, "k": [256, 256, 0]},
                "s": {"a": 0, "k": [100, 100, 100]},
            },
            "ao": 0,
            "shapes": shapes,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        }
        layers = _apply_effect_wrapper([layer], total_frames, effect_id, 1.0)
        lottie = {
            "tgs": 1,
            "v": "5.5.2",
            "fr": 60,
            "ip": 0,
            "op": total_frames,
            "w": 512,
            "h": 512,
            "nm": "Sticker",
            "ddd": 0,
            "assets": [],
            "layers": layers,
        }
        tgs_bytes = _pack_tgs(lottie)
        best_tgs = tgs_bytes
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes
    return best_tgs


def build_animated_gif_tgs(frames: list, total_ticks: int, effect_id: str = "none") -> bytes:
    cleaned_src = [remove_solid_bg_if_opaque(f.convert("RGBA")) for f in frames]
    union_bbox = None
    for f in cleaned_src:
        b = f.getbbox()
        if b:
            if union_bbox is None:
                union_bbox = list(b)
            else:
                union_bbox[0] = min(union_bbox[0], b[0])
                union_bbox[1] = min(union_bbox[1], b[1])
                union_bbox[2] = max(union_bbox[2], b[2])
                union_bbox[3] = max(union_bbox[3], b[3])

    if union_bbox:
        cropped_src = [f.crop(tuple(union_bbox)) for f in cleaned_src]
    else:
        cropped_src = cleaned_src

    sample_step = max(1, len(cropped_src) // 6)
    sample_imgs = [
        _resize_rgba_clean(f, (min(165, f.width), min(165, f.height)))
        for f in cropped_src[::sample_step]
    ]
    target_box = 476.0 if (effect_id and effect_id != "none") else 494.0

    presets = [
        (16, 175, 0.36, 0, 9),
        (14, 160, 0.42, 0, 8),
        (11, 145, 0.48, 0, 7),
        (9, 125, 0.54, 0, 7),
        (7, 108, 0.60, 0, 6),
    ]

    best_tgs = None
    n_src = len(cropped_src)

    for max_f, g_size, eps, r_dig, max_c in presets:
        n_f = min(n_src, max_f)
        if n_f <= 0:
            n_f = 1
        ticks_per_f = max(2, int(round(total_ticks / float(n_f))))
        aligned_total = min(180, ticks_per_f * n_f)
        ticks_per_f = max(2, aligned_total // n_f)
        aligned_total = ticks_per_f * n_f

        pal = extract_clean_palette(sample_imgs, max_colors=max_c)
        layers = []
        for i in range(n_f):
            src_idx = min(n_src - 1, int(((i + 0.5) * n_src) / float(n_f)))
            shapes, _ = vectorize_pil_image(
                cropped_src[src_idx],
                palette=pal,
                grid_size=g_size,
                epsilon=eps,
                round_digits=r_dig,
                target_box=target_box,
            )
            ip_f = i * ticks_per_f
            op_f = (i + 1) * ticks_per_f
            layers.append({
                "ddd": 0,
                "ind": i + 1,
                "ty": 4,
                "nm": f"f_{i}",
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256, 256, 0]},
                    "a": {"a": 0, "k": [256, 256, 0]},
                    "s": {"a": 0, "k": [100, 100, 100]},
                },
                "ao": 0,
                "shapes": shapes,
                "ip": ip_f,
                "op": op_f,
                "st": ip_f,
                "bm": 0,
            })

        layers = _apply_effect_wrapper(layers, aligned_total, effect_id, 1.0)
        lottie = {
            "tgs": 1,
            "v": "5.5.2",
            "fr": 60,
            "ip": 0,
            "op": aligned_total,
            "w": 512,
            "h": 512,
            "nm": "AnimSticker",
            "ddd": 0,
            "assets": [],
            "layers": layers,
        }
        tgs_bytes = _pack_tgs(lottie)
        best_tgs = tgs_bytes
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes

    return best_tgs


def wrap_lottie_with_effect(raw_json_or_dict, effect_id: str = "none") -> bytes:
    if isinstance(raw_json_or_dict, dict):
        lottie = json.loads(json.dumps(raw_json_or_dict))
    else:
        raw_bytes = raw_json_or_dict
        if raw_bytes[:2] == b"\x1f\x8b":
            raw_bytes = gzip.decompress(raw_bytes)
        lottie = json.loads(raw_bytes.decode("utf-8"))

    orig_w = float(lottie.get("w", 512) or 512)
    orig_h = float(lottie.get("h", 512) or 512)
    fr = float(lottie.get("fr", 60) or 60)
    ip = float(lottie.get("ip", 0) or 0)
    op = float(lottie.get("op", 60) or 60)
    dur_sec = max(0.2, min(3.0, (op - ip) / fr))
    total_frames = max(12, min(180, int(round(dur_sec * 60.0))))

    layers = lottie.get("layers", [])
    max_ind = 0
    for lyr in layers:
        if isinstance(lyr, dict):
            ind = int(lyr.get("ind", 0) or 0)
            if ind > max_ind:
                max_ind = ind

    target_box = 484.0 if (effect_id and effect_id != "none") else 504.0
    scale_fit = target_box / max(orig_w, orig_h)
    s_pct = round(scale_fit * 100.0, 3)

    ctrl_ind = max_ind + 10
    if effect_id and effect_id != "none" and build_keyframes is not None:
        res = build_keyframes(effect_id, total_frames)
        if isinstance(res, tuple) and len(res) == 4:
            pos_kf, scale_kf, rot_kf, op_kf = res
            for kf in scale_kf:
                if isinstance(kf.get("s"), list) and len(kf["s"]) >= 2:
                    kf["s"][0] = round(kf["s"][0] * scale_fit, 2)
                    kf["s"][1] = round(kf["s"][1] * scale_fit, 2)
            ks = {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [orig_w * 0.5, orig_h * 0.5, 0]},
                "s": {"a": 1, "k": scale_kf},
            }
        elif isinstance(res, dict):
            ks = res
        else:
            ks = {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [256, 256, 0]},
                "a": {"a": 0, "k": [orig_w * 0.5, orig_h * 0.5, 0]},
                "s": {"a": 0, "k": [s_pct, s_pct, 100]},
            }
    else:
        ks = {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": 0},
            "p": {"a": 0, "k": [256, 256, 0]},
            "a": {"a": 0, "k": [orig_w * 0.5, orig_h * 0.5, 0]},
            "s": {"a": 0, "k": [s_pct, s_pct, 100]},
        }

    for lyr in layers:
        if isinstance(lyr, dict) and "parent" not in lyr:
            lyr["parent"] = ctrl_ind

    ctrl_layer = {
        "ddd": 0,
        "ind": ctrl_ind,
        "ty": 3,
        "nm": "root_fit_ctrl",
        "sr": 1,
        "ks": ks,
        "ao": 0,
        "ip": 0,
        "op": total_frames,
        "st": 0,
        "bm": 0,
    }

    out_lottie = {
        "tgs": 1,
        "v": "5.5.2",
        "fr": 60,
        "ip": 0,
        "op": total_frames,
        "w": 512,
        "h": 512,
        "nm": lottie.get("nm", "LottieSticker"),
        "ddd": 0,
        "assets": lottie.get("assets", []),
        "layers": layers + [ctrl_layer],
    }
    return _pack_tgs(out_lottie)


def generate_tgs(src_tuple, effect_id: str = "none"):
    src_type = src_tuple[0]
    if src_type == "lottie":
        tgs_bytes = wrap_lottie_with_effect(src_tuple[1], effect_id)
        return tgs_bytes, f"lottie:{effect_id}"
    if src_type == "gif_frames":
        payload = src_tuple[1]
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], list):
            frames, total_ticks = payload
        else:
            frames = payload
            total_ticks = src_tuple[2] if len(src_tuple) > 2 else max(12, min(180, len(frames) * 3))
        tgs_bytes = build_animated_gif_tgs(frames, total_ticks, effect_id)
        return tgs_bytes, f"anim:{len(frames)}f:{effect_id}"
    if src_type == "image":
        im = Image.open(io.BytesIO(src_tuple[1])).convert("RGBA")
        tgs_bytes = build_static_image_tgs(im, effect_id)
        return tgs_bytes, f"static:{effect_id}"
    raise ValueError(f"Неизвестный тип источника: {src_type}")
