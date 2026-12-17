import io
import os
import math
import json
import gzip
from collections import deque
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
    import av
except Exception:
    av = None

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:1024]):
        if cairosvg is None:
            raise RuntimeError("Для SVG требуется библиотека cairosvg")
        return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    return raw_bytes


def _is_dark_color(rgb):
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return lum < 105


def _is_white_color(rgb):
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = max(r, g, b)
    mn = min(r, g, b)
    sat = (mx - mn) / float(mx) if mx > 0 else 0.0
    return lum >= 220 and sat <= 0.14


def remove_solid_bg_if_opaque(im):
    im = im.convert("RGBA")
    w, h = im.size
    if w < 4 or h < 4:
        return im
    px = list(im.getdata())
    n = w * h

    transparent_cnt = sum(1 for p in px if p[3] < 40)
    if transparent_cnt > n * 0.15:
        return im

    border_colors = []
    for x in range(w):
        for y in (0, h - 1):
            p = px[y * w + x]
            if p[3] >= 200:
                border_colors.append((p[0], p[1], p[2]))
    for y in range(1, h - 1):
        for x in (0, w - 1):
            p = px[y * w + x]
            if p[3] >= 200:
                border_colors.append((p[0], p[1], p[2]))

    if len(border_colors) < (w + h):
        return im

    buckets = {}
    for c in border_colors:
        key = (c[0] // 16, c[1] // 16, c[2] // 16)
        buckets[key] = buckets.get(key, 0) + 1
    best_key, best_cnt = max(buckets.items(), key=lambda kv: kv[1])
    if best_cnt < len(border_colors) * 0.45:
        return im

    bg_samples = [c for c in border_colors if (c[0] // 16, c[1] // 16, c[2] // 16) == best_key]
    bg_r = sum(c[0] for c in bg_samples) / len(bg_samples)
    bg_g = sum(c[1] for c in bg_samples) / len(bg_samples)
    bg_b = sum(c[2] for c in bg_samples) / len(bg_samples)

    def is_bg_pixel(idx):
        r, g, b, a = px[idx]
        if a < 180:
            return True
        dr = r - bg_r
        dg = g - bg_g
        db = b - bg_b
        return (dr * dr + dg * dg + db * db) <= 1350

    visited = bytearray(n)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append(idx)
    for y in range(1, h - 1):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append(idx)

    if not q:
        return im

    while q:
        cur = q.popleft()
        cx = cur % w
        cy = cur // w
        if cx > 0:
            ni = cur - 1
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)
        if cx + 1 < w:
            ni = cur + 1
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = cur - w
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)
        if cy + 1 < h:
            ni = cur + w
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)

    out_px = list(px)
    for idx in range(n):
        if visited[idx]:
            out_px[idx] = (0, 0, 0, 0)
        elif out_px[idx][3] >= 180:
            r, g, b, _ = out_px[idx]
            dr = r - bg_r
            dg = g - bg_g
            db = b - bg_b
            dist2 = dr * dr + dg * dg + db * db
            if dist2 <= 1600:
                has_bg_neighbor = False
                cx = idx % w
                cy = idx // w
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and visited[ny * w + nx]:
                        has_bg_neighbor = True
                        break
                if has_bg_neighbor:
                    out_px[idx] = (0, 0, 0, 0)

    out_im = Image.new("RGBA", (w, h))
    out_im.putdata(out_px)
    return out_im


def extract_animation_frames(raw_bytes, is_video=False):
    frames = []
    durations_ms = []

    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            n_frames = getattr(im, "n_frames", 1)
            if n_frames > 1:
                for i in range(n_frames):
                    im.seek(i)
                    dur = im.info.get("duration", 40)
                    if not dur or dur < 15:
                        dur = 40
                    frm = remove_solid_bg_if_opaque(im.convert("RGBA"))
                    frames.append(frm)
                    durations_ms.append(float(dur))
        except Exception:
            frames = []
            durations_ms = []

    if not frames and av is not None:
        try:
            container = av.open(io.BytesIO(raw_bytes))
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            if v_stream is not None:
                fps = float(v_stream.average_rate) if v_stream.average_rate else 25.0
                if fps <= 1.0 or fps > 120.0:
                    fps = 25.0
                step_ms = 1000.0 / fps
                for packet in container.demux(v_stream):
                    for frame in packet.decode():
                        pil_frm = frame.to_image().convert("RGBA")
                        pil_frm = remove_solid_bg_if_opaque(pil_frm)
                        frames.append(pil_frm)
                        durations_ms.append(step_ms)
                        if len(frames) >= 120:
                            break
                    if len(frames) >= 120:
                        break
            container.close()
        except Exception:
            frames = []
            durations_ms = []

    if not frames and iio is not None:
        try:
            meta = iio.immeta(raw_bytes)
            fps = float(meta.get("fps", 25.0) or 25.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            step_ms = 1000.0 / fps
            arr_frames = iio.imread(raw_bytes)
            for arr in arr_frames:
                pil_frm = Image.fromarray(arr).convert("RGBA")
                pil_frm = remove_solid_bg_if_opaque(pil_frm)
                frames.append(pil_frm)
                durations_ms.append(step_ms)
                if len(frames) >= 120:
                    break
        except Exception:
            frames = []
            durations_ms = []

    if not frames:
        im = remove_solid_bg_if_opaque(Image.open(io.BytesIO(raw_bytes)).convert("RGBA"))
        frames = [im]
        durations_ms = [1000.0]

    total_ms = sum(durations_ms)
    total_ms = max(200.0, min(3000.0, total_ms))
    total_frames = max(12, min(180, int(round((total_ms / 1000.0) * 60.0))))
    return frames, total_frames, None


def extract_clean_palette(pil_images, max_colors=15):
    opaque_rgb = []
    has_pure_white = False
    dark_samples = []

    for im in pil_images:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        if max(w, h) > 160:
            scale = 160.0 / max(w, h)
            rgba = rgba.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        for r, g, b, a in rgba.getdata():
            if a < 185:
                continue
            rgb = (r, g, b)
            if _is_dark_color(rgb):
                dark_samples.append(rgb)
            elif _is_white_color(rgb):
                has_pure_white = True
                opaque_rgb.append(rgb)
            else:
                opaque_rgb.append(rgb)

    palette = []

    if dark_samples:
        avg_lum = sum(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] for c in dark_samples) / len(dark_samples)
        c_val = max(18, min(42, int(round(avg_lum * 0.45))))
        palette.append((c_val, c_val, min(255, c_val + 2)))

    if has_pure_white:
        palette.append((255, 255, 255))

    if not opaque_rgb:
        if not palette:
            palette.append((30, 30, 32))
        return palette

    sample_n = len(opaque_rgb)
    side = max(8, int(math.sqrt(sample_n)))
    sample_img = Image.new("RGB", (side, side))
    if sample_n >= side * side:
        step = sample_n / float(side * side)
        sample_img.putdata([opaque_rgb[int(i * step)] for i in range(side * side)])
    else:
        padded = opaque_rgb + [opaque_rgb[-1]] * (side * side - sample_n)
        sample_img.putdata(padded)

    q_num = min(56, max(16, max_colors * 4))
    q_img = sample_img.quantize(colors=q_num, method=Image.Quantize.MEDIANCUT)
    raw_pal = q_img.getpalette() or []
    hist = q_img.histogram()

    candidates = []
    for idx in range(q_num):
        cnt = hist[idx] if idx < len(hist) else 0
        if cnt <= 0 or idx * 3 + 2 >= len(raw_pal):
            continue
        r, g, b = raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2]
        rgb = (r, g, b)
        if _is_dark_color(rgb) and dark_samples:
            continue
        if _is_white_color(rgb) and has_pure_white:
            continue
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx) if mx > 0 else 0.0
        score = cnt * (1.0 + 1.8 * sat)
        candidates.append((score, cnt, rgb))

    candidates.sort(key=lambda x: x[0], reverse=True)

    dist_sq_thresh = 380
    for _, _, rgb in candidates:
        if len(palette) >= max_colors:
            break
        too_close = False
        for ex in palette:
            dr = rgb[0] - ex[0]
            dg = rgb[1] - ex[1]
            db = rgb[2] - ex[2]
            if (dr * dr + dg * dg + db * db) < dist_sq_thresh:
                too_close = True
                break
        if not too_close:
            palette.append(rgb)

    if not palette:
        palette.append((30, 30, 32))
    return palette


def clean_outer_fringe_colors(grid, w, h, palette):
    dark_set = {i for i, c in enumerate(palette) if _is_dark_color(c)}
    white_set = {i for i, c in enumerate(palette) if _is_white_color(c)}
    if not white_set:
        return

    for _ in range(2):
        changes = []
        for y in range(h):
            row = grid[y]
            for x in range(w):
                c = row[x]
                if c not in white_set:
                    continue
                touches_transparent = False
                neighbor_colors = {}
                same_cnt = 0
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        touches_transparent = True
                        continue
                    nrow = grid[ny]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= w:
                            touches_transparent = True
                            continue
                        nc = nrow[nx]
                        if nc == -1:
                            touches_transparent = True
                        elif nc == c:
                            same_cnt += 1
                        elif nc not in dark_set and nc not in white_set:
                            neighbor_colors[nc] = neighbor_colors.get(nc, 0) + 1
                if touches_transparent and neighbor_colors and same_cnt <= 4:
                    best_nc = max(neighbor_colors.items(), key=lambda kv: kv[1])[0]
                    changes.append((x, y, best_nc))
        if not changes:
            break
        for x, y, nc in changes:
            grid[y][x] = nc


def thicken_dark_lines_in_grid(grid, w, h, dark_indices):
    if not dark_indices:
        return
    to_dark = []
    for y in range(1, h - 1):
        row = grid[y]
        for x in range(1, w - 1):
            c = row[x]
            if c == -1 or c in dark_indices:
                continue
            dark_n = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if grid[y + dy][x + dx] in dark_indices:
                    dark_n += 1
            if dark_n >= 2:
                to_dark.append((x, y))
    if to_dark:
        d_idx = min(dark_indices)
        for x, y in to_dark:
            grid[y][x] = d_idx


def clean_grid_majority(grid, w, h, passes=2, protected_indices=None):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        changes = []
        for y in range(1, h - 1):
            row = grid[y]
            for x in range(1, w - 1):
                c = row[x]
                if c == -1 or c in protected_indices:
                    continue
                same = 0
                counts = {}
                for dy in (-1, 0, 1):
                    nrow = grid[y + dy]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = nrow[x + dx]
                        if nc == c:
                            same += 1
                        elif nc != -1:
                            w_add = 2 if (dx == 0 or dy == 0) else 1
                            counts[nc] = counts.get(nc, 0) + w_add
                if same <= 2 and counts:
                    best_c, best_w = max(counts.items(), key=lambda kv: kv[1])
                    if best_w >= 5:
                        changes.append((x, y, best_c))
        if not changes:
            break
        for x, y, bc in changes:
            grid[y][x] = bc


def dilate_mask_4(mask, w, h, allowed_mask=None):
    out = [row[:] for row in mask]
    for y in range(h):
        mrow = mask[y]
        orow = out[y]
        for x in range(w):
            if mrow[x]:
                if x > 0 and (allowed_mask is None or allowed_mask[y][x - 1]):
                    orow[x - 1] = 1
                if x + 1 < w and (allowed_mask is None or allowed_mask[y][x + 1]):
                    orow[x + 1] = 1
                if y > 0 and (allowed_mask is None or allowed_mask[y - 1][x]):
                    out[y - 1][x] = 1
                if y + 1 < h and (allowed_mask is None or allowed_mask[y + 1][x]):
                    out[y + 1][x] = 1
    return out


def trace_contours_from_mask(mask, w, h):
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
        curr = start
        loop = [curr]
        prev_dir = None
        guard = 0
        max_steps = (w + h) * 8 + 64
        while guard < max_steps:
            guard += 1
            nbrs = edges.get(curr)
            if not nbrs:
                break
            if len(nbrs) == 1:
                nxt = nbrs.pop()
                del edges[curr]
            else:
                chosen_idx = 0
                if prev_dir is not None:
                    best_turn = -999
                    for idx_n, cand in enumerate(nbrs):
                        dx = cand[0] - curr[0]
                        dy = cand[1] - curr[1]
                        cross = prev_dir[0] * dy - prev_dir[1] * dx
                        dot = prev_dir[0] * dx + prev_dir[1] * dy
                        turn_score = 3 if cross > 0 else (2 if dot > 0 else (1 if cross < 0 else 0))
                        if turn_score > best_turn:
                            best_turn = turn_score
                            chosen_idx = idx_n
                nxt = nbrs.pop(chosen_idx)
                if not nbrs:
                    del edges[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append(curr)
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def smooth_diagonal_stairs(pts, iterations=10):
    n = len(pts)
    if n < 6:
        return pts
    cur = [(float(p[0]), float(p[1])) for p in pts]
    for _ in range(iterations):
        nxt = []
        m = len(cur)
        for i in range(m):
            p0 = cur[(i - 1) % m]
            p1 = cur[i]
            p2 = cur[(i + 1) % m]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 1e-6 and l2 > 1e-6:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.74:
                    nxt.append(p1)
                    continue
            nx = 0.25 * p0[0] + 0.50 * p1[0] + 0.25 * p2[0]
            ny = 0.25 * p0[1] + 0.50 * p1[1] + 0.25 * p2[1]
            nxt.append((nx, ny))
        cur = nxt
    return cur


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 3:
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
        len_sq = dx * dx + dy * dy
        max_d2 = -1.0
        idx = -1
        for i in range(s + 1, e):
            px, py = pts[i]
            if len_sq <= 1e-12:
                d2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / len_sq
                t = max(0.0, min(1.0, t))
                proj_x = ax + t * dx
                proj_y = ay + t * dy
                d2 = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d2 > max_d2:
                max_d2 = d2
                idx = i
        if max_d2 > eps_sq and idx != -1:
            keep[idx] = 1
            stack.append((s, idx))
            stack.append((idx, e))
    return [pts[i] for i in range(n) if keep[i]]


def simplify_closed_loop(pts, epsilon):
    if len(pts) <= 4:
        return pts
    res = rdp_simplify(pts + [pts[0]], epsilon)
    if len(res) > 1 and res[0] == res[-1]:
        res = res[:-1]
    return res


def polygon_signed_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def build_lottie_shape_group(loops, rgb, scale_x, scale_y, off_x, off_y, epsilon, smooth_iters, round_digits):
    r, g, b = rgb
    color_norm = [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]
    items = []
    for raw_loop in loops:
        sm = smooth_diagonal_stairs(raw_loop, iterations=smooth_iters)
        simp = simplify_closed_loop(sm, epsilon)
        if len(simp) < 3:
            continue
        if abs(polygon_signed_area(simp)) < 0.35:
            continue
        verts = []
        for vx, vy in simp:
            sx = vx * scale_x + off_x
            sy = vy * scale_y + off_y
            if round_digits == 0:
                verts.append([int(round(sx)), int(round(sy))])
            else:
                verts.append([round(sx, round_digits), round(sy, round_digits)])
        zeros = [[0, 0]] * len(verts)
        items.append({
            "ty": "sh",
            "ks": {
                "a": 0,
                "k": {
                    "i": zeros,
                    "o": zeros,
                    "v": verts,
                    "c": True
                }
            }
        })
    if not items:
        return None
    items.append({
        "ty": "fl",
        "c": {"a": 0, "k": color_norm},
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
    return {"ty": "gr", "it": items}


def vectorize_pil_image(
    im,
    grid_size=256,
    max_colors=15,
    epsilon=0.30,
    target_max=512.0,
    fixed_box=None,
    shared_palette=None,
    smooth_iters=10,
    passes=2,
    round_digits=1,
    thicken_dark=True,
    overlap_layers=True
):
    rgba = im.convert("RGBA")
    box = fixed_box if fixed_box is not None else rgba.getbbox()
    if not box:
        return []
    cropped = rgba.crop(box)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    scale_to_grid = grid_size / float(max(cw, ch))
    gw = max(2, int(round(cw * scale_to_grid)))
    gh = max(2, int(round(ch * scale_to_grid)))
    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)

    palette = shared_palette if shared_palette else extract_clean_palette([small], max_colors=max_colors)
    dark_indices = {i for i, c in enumerate(palette) if _is_dark_color(c)}
    white_indices = {i for i, c in enumerate(palette) if _is_white_color(c)}

    px = list(small.getdata())
    grid = [[-1] * gw for _ in range(gh)]
    cache = {}
    for y in range(gh):
        row = grid[y]
        base = y * gw
        for x in range(gw):
            r, g, b, a = px[base + x]
            if a < 175:
                continue
            key = (r >> 2, g >> 2, b >> 2)
            idx = cache.get(key)
            if idx is None:
                best_i = 0
                best_d = 10 ** 9
                for pi, (pr, pg, pb) in enumerate(palette):
                    dr = r - pr
                    dg = g - pg
                    db = b - pb
                    d = dr * dr + dg * dg + db * db
                    if d < best_d:
                        best_d = d
                        best_i = pi
                cache[key] = best_i
                idx = best_i
            row[x] = idx

    clean_outer_fringe_colors(grid, gw, gh, palette)
    if thicken_dark and dark_indices:
        thicken_dark_lines_in_grid(grid, gw, gh, dark_indices)
    clean_grid_majority(grid, gw, gh, passes=passes, protected_indices=dark_indices)

    out_scale = target_max / float(max(cw, ch))
    out_w = cw * out_scale
    out_h = ch * out_scale
    off_x = (512.0 - out_w) * 0.5
    off_y = (512.0 - out_h) * 0.5
    sx = out_w / float(gw)
    sy = out_h / float(gh)

    shapes = []

    fg_mask = [[1 if grid[y][x] != -1 else 0 for x in range(gw)] for y in range(gh)]
    if dark_indices:
        base_dark_rgb = palette[min(dark_indices)]
        fg_loops = trace_contours_from_mask(fg_mask, gw, gh)
        base_grp = build_lottie_shape_group(
            fg_loops, base_dark_rgb, sx, sy, off_x, off_y, epsilon, smooth_iters, round_digits
        )
        if base_grp:
            shapes.append(base_grp)

    color_counts = {}
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c != -1 and c not in dark_indices:
                color_counts[c] = color_counts.get(c, 0) + 1

    ordered_non_dark = sorted(color_counts.keys(), key=lambda c: color_counts[c], reverse=True)
    for c_idx in ordered_non_dark:
        mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        if overlap_layers:
            allowed = [[1 if (grid[y][x] != -1 and grid[y][x] not in dark_indices) else 0 for x in range(gw)] for y in range(gh)]
            mask = dilate_mask_4(mask, gw, gh, allowed_mask=allowed)
        loops = trace_contours_from_mask(mask, gw, gh)
        grp = build_lottie_shape_group(
            loops, palette[c_idx], sx, sy, off_x, off_y, epsilon, smooth_iters, round_digits
        )
        if grp:
            shapes.append(grp)

    if dark_indices:
        interior_dark_mask = [[0] * gw for _ in range(gh)]
        has_int_dark = False
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                if grid[y][x] in dark_indices:
                    touches_bg = (
                        grid[y - 1][x] == -1 or grid[y + 1][x] == -1 or
                        grid[y][x - 1] == -1 or grid[y][x + 1] == -1
                    )
                    if not touches_bg:
                        interior_dark_mask[y][x] = 1
                        has_int_dark = True
        if has_int_dark:
            d_rgb = palette[min(dark_indices)]
            d_loops = trace_contours_from_mask(interior_dark_mask, gw, gh)
            d_grp = build_lottie_shape_group(
                d_loops, d_rgb, sx, sy, off_x, off_y, epsilon * 0.9, smooth_iters, round_digits
            )
            if d_grp:
                shapes.append(d_grp)

    return shapes


def build_animated_gif_tgs(frames, total_frames, effect_id="none"):
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    union_box = None
    for f in frames:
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

    presets = [
        (min(len(frames), 14), 220, 15, 0.30, 1),
        (min(len(frames), 12), 195, 14, 0.34, 1),
        (min(len(frames), 10), 170, 12, 0.38, 0),
        (min(len(frames), 8), 145, 10, 0.44, 0),
        (min(len(frames), 6), 118, 9, 0.52, 0),
        (min(len(frames), 5), 98, 8, 0.60, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, max_c, eps, r_digits in presets:
        n_src = len(frames)
        if n_src > max_f:
            sub_frames = [frames[min(n_src - 1, int(((i + 0.5) * n_src) / float(max_f)))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = max(1, len(sub_frames))
        ticks_per_frame = max(1, int(round(total_frames / float(n_f))))
        aligned_total = ticks_per_frame * n_f
        if aligned_total > 180:
            ticks_per_frame = max(1, 180 // n_f)
            aligned_total = ticks_per_frame * n_f

        pos_k, scale_k, rot_k, op_k = build_keyframes(effect_id, aligned_total)
        shared_pal = extract_clean_palette(sub_frames, max_colors=max_c)

        ctrl_layer = {
            "ddd": 0, "ind": 9999, "ty": 3, "nm": "anim_controller", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_k},
                "r": {"a": 1, "k": rot_k},
                "p": {"a": 1, "k": pos_k},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_k}
            },
            "ao": 0, "ip": 0, "op": aligned_total, "st": 0, "bm": 0
        }

        layers = [ctrl_layer]
        for idx, frm in enumerate(sub_frames):
            shapes = vectorize_pil_image(
                frm,
                grid_size=grid_sz,
                max_colors=max_c,
                epsilon=eps,
                target_max=target_max,
                fixed_box=fixed_box,
                shared_palette=shared_pal,
                smooth_iters=10,
                passes=2,
                round_digits=r_digits,
                thicken_dark=True,
                overlap_layers=True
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

            ip_f = idx * ticks_per_frame
            op_f = (idx + 1) * ticks_per_frame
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


def _extract_kf_points(prop):
    pts = []
    if not isinstance(prop, dict):
        return pts
    k = prop.get("k")
    if prop.get("a", 0) == 0:
        if isinstance(k, list) and len(k) >= 2 and isinstance(k[0], (int, float)):
            pts.append((float(k[0]), float(k[1])))
    elif isinstance(k, list):
        for kf in k:
            if isinstance(kf, dict):
                for key_name in ("s", "e"):
                    val = kf.get(key_name)
                    if isinstance(val, list) and len(val) >= 2 and isinstance(val[0], (int, float)):
                        pts.append((float(val[0]), float(val[1])))
    return pts


def _extract_kf_scalars(prop, default_val=0.0):
    vals = []
    if not isinstance(prop, dict):
        return [default_val]
    k = prop.get("k")
    if prop.get("a", 0) == 0:
        if isinstance(k, (int, float)):
            vals.append(float(k))
        elif isinstance(k, list) and k and isinstance(k[0], (int, float)):
            vals.append(float(k[0]))
    elif isinstance(k, list):
        for kf in k:
            if isinstance(kf, dict):
                for key_name in ("s", "e"):
                    val = kf.get(key_name)
                    if isinstance(val, (int, float)):
                        vals.append(float(val))
                    elif isinstance(val, list) and val and isinstance(val[0], (int, float)):
                        vals.append(float(val[0]))
    return vals if vals else [default_val]


def _collect_shape_local_bounds(items):
    xs = []
    ys = []

    def walk(it_list, ox=0.0, oy=0.0, sx=1.0, sy=1.0):
        if not isinstance(it_list, list):
            return
        cur_ox, cur_oy, cur_sx, cur_sy = ox, oy, sx, sy
        for item in it_list:
            if isinstance(item, dict) and item.get("ty") == "tr":
                p_pts = _extract_kf_points(item.get("p", {}))
                a_pts = _extract_kf_points(item.get("a", {}))
                s_pts = _extract_kf_points(item.get("s", {}))
                px, py = p_pts[0] if p_pts else (0.0, 0.0)
                ax, ay = a_pts[0] if a_pts else (0.0, 0.0)
                sp_x, sp_y = (s_pts[0][0] / 100.0, s_pts[0][1] / 100.0) if s_pts else (1.0, 1.0)
                cur_ox = ox + (px - ax * sp_x) * sx
                cur_oy = oy + (py - ay * sp_y) * sy
                cur_sx = sx * sp_x
                cur_sy = sy * sp_y

        for item in it_list:
            if not isinstance(item, dict):
                continue
            ty = item.get("ty")
            if ty == "gr":
                walk(item.get("it", []), cur_ox, cur_oy, cur_sx, cur_sy)
            elif ty == "sh":
                ks = item.get("ks", {})
                k = ks.get("k")
                k_list = [k] if ks.get("a", 0) == 0 else [kf.get("s") for kf in (k or []) if isinstance(kf, dict)]
                for shp in k_list:
                    if isinstance(shp, dict) and isinstance(shp.get("v"), list):
                        for pt in shp["v"]:
                            if isinstance(pt, list) and len(pt) >= 2:
                                xs.append(cur_ox + float(pt[0]) * cur_sx)
                                ys.append(cur_oy + float(pt[1]) * cur_sy)
            elif ty in ("rc", "el"):
                p_pts = _extract_kf_points(item.get("p", {})) or [(0.0, 0.0)]
                s_pts = _extract_kf_points(item.get("s", {})) or [(0.0, 0.0)]
                for px, py in p_pts:
                    for sw, sh in s_pts:
                        xs.extend([cur_ox + (px - sw * 0.5) * cur_sx, cur_ox + (px + sw * 0.5) * cur_sx])
                        ys.extend([cur_oy + (py - sh * 0.5) * cur_sy, cur_oy + (py + sh * 0.5) * cur_sy])

    walk(items)
    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    by_ind = {lyr.get("ind"): lyr for lyr in layers if isinstance(lyr, dict) and "ind" in lyr}
    world_xs = []
    world_ys = []

    def transform_corners(corners, lyr, visited):
        if lyr is None or id(lyr) in visited:
            return corners
        visited = visited | {id(lyr)}
        ks = lyr.get("ks", {})
        p_pts = _extract_kf_points(ks.get("p", {})) or [(0.0, 0.0)]
        a_pts = _extract_kf_points(ks.get("a", {})) or [(0.0, 0.0)]
        s_pts = _extract_kf_points(ks.get("s", {})) or [(100.0, 100.0)]
        r_vals = _extract_kf_scalars(ks.get("r", {}), 0.0)

        ax, ay = a_pts[0]
        out_pts = []
        for px, py in p_pts:
            for sx_p, sy_p in s_pts:
                sx, sy = sx_p / 100.0, sy_p / 100.0
                for deg in r_vals:
                    rad = math.radians(deg)
                    ca, sa = math.cos(rad), math.sin(rad)
                    for cx, cy in corners:
                        lx = (cx - ax) * sx
                        ly = (cy - ay) * sy
                        rx = lx * ca - ly * sa + px
                        ry = lx * sa + ly * ca + py
                        out_pts.append((rx, ry))

        parent_ind = lyr.get("parent")
        if parent_ind is not None and parent_ind in by_ind:
            return transform_corners(out_pts, by_ind[parent_ind], visited)
        return out_pts

    for lyr in layers:
        if not isinstance(lyr, dict) or lyr.get("ty") != 4:
            continue
        b = _collect_shape_local_bounds(lyr.get("shapes", []))
        if not b:
            continue
        x0, y0, x1, y1 = b
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        w_pts = transform_corners(corners, lyr, set())
        for wx, wy in w_pts:
            world_xs.append(wx)
            world_ys.append(wy)

    if not world_xs or not world_ys:
        return None
    min_x, max_x = min(world_xs), max(world_xs)
    min_y, max_y = min(world_ys), max(world_ys)
    if (max_x - min_x) < 1.0 or (max_y - min_y) < 1.0:
        return None
    return (min_x, min_y, max_x, max_y)


def wrap_lottie_with_effect(base_lottie, effect_id="none"):
    orig_op = int(base_lottie.get("op", 120) or 120)
    orig_ip = int(base_lottie.get("ip", 0) or 0)
    orig_fr = float(base_lottie.get("fr", 60) or 60)
    dur_sec = max(0.5, min(3.0, (orig_op - orig_ip) / orig_fr))
    total_frames = max(30, min(180, int(round(dur_sec * 60.0))))

    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    orig_w = float(base_lottie.get("w", 512) or 512)
    orig_h = float(base_lottie.get("h", 512) or 512)
    fit_box = 512.0 if effect_id == "none" else 488.0

    bounds = _collect_lottie_bounds(base_lottie)
    if bounds is not None:
        bx0, by0, bx1, by1 = bounds
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)
        anchor_x = (bx0 + bx1) * 0.5
        anchor_y = (by0 + by1) * 0.5
        fit_scale = min(fit_box / bw, fit_box / bh) * 100.0
    else:
        anchor_x = orig_w * 0.5
        anchor_y = orig_h * 0.5
        fit_scale = min(fit_box / orig_w, fit_box / orig_h) * 100.0

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
    used_inds = {lyr.get("ind") for lyr in orig_layers if isinstance(lyr, dict) and isinstance(lyr.get("ind"), int)}
    ctrl_ind = (max(used_inds) + 1) if used_inds else 99999

    time_ratio = total_frames / float(max(1, orig_op - orig_ip))
    for lyr in orig_layers:
        if not isinstance(lyr, dict):
            continue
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
            "a": {"a": 0, "k": [round(anchor_x, 2), round(anchor_y, 2)]},
            "s": {"a": 1, "k": [{**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 2), round(kf["s"][1] * fit_scale / 100.0, 2)]} for kf in scale_kf]}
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
        frames = src_tuple[1]
        total_frames = src_tuple[2] if len(src_tuple) > 2 else 60
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    im = src_tuple[1]
    target_max = 512.0 if effect_id == "none" else 488.0
    total_frames = 30 if effect_id == "none" else 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)

    presets = [
        (460, 26, 0.34, 1),
        (360, 20, 0.44, 1),
        (280, 15, 0.56, 0),
        (210, 11, 0.72, 0),
    ]

    best_tgs = None
    for grid_sz, max_c, eps, r_digits in presets:
        shapes = vectorize_pil_image(
            im,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            fixed_box=None,
            shared_palette=None,
            smooth_iters=10,
            passes=2,
            round_digits=r_digits,
            thicken_dark=True,
            overlap_layers=True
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

        ctrl_layer = {
            "ddd": 0, "ind": 9999, "ty": 3, "nm": "anim_controller", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_kf}
            },
            "ao": 0, "ip": 0, "op": total_frames, "st": 0, "bm": 0
        }

        shape_layer = {
            "ddd": 0, "ind": 1, "parent": 9999, "ty": 4,
            "nm": "vector_art", "sr": 1,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [256, 256]},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 0, "k": [100, 100]}
            },
            "ao": 0, "shapes": shapes, "ip": 0, "op": total_frames, "st": 0, "bm": 0
        }

        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": [ctrl_layer, shape_layer]
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs
