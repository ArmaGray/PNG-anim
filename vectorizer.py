import json
import gzip
import math
import io
from collections import deque
from PIL import Image, ImageFilter

try:
    import cairosvg
    HAS_CAIROSVG = True
except Exception:
    HAS_CAIROSVG = False

try:
    import imageio.v3 as iio
    HAS_IMAGEIO = True
except Exception:
    HAS_IMAGEIO = False

try:
    import av
    HAS_AV = True
except Exception:
    HAS_AV = False

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    text_head = raw_bytes[:500].decode("utf-8", errors="ignore").lower()
    if "<svg" in text_head:
        if HAS_CAIROSVG:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        raise RuntimeError("Для SVG требуется библиотека cairosvg.")
    return raw_bytes


def remove_solid_bg_if_opaque(frames):
    if not frames:
        return frames
    first = frames[0].convert("RGBA")
    w, h = first.size
    px = list(first.getdata())
    n = len(px)
    if n == 0:
        return frames

    transparent_cnt = sum(1 for p in px if p[3] < 32)
    if transparent_cnt > n * 0.18:
        return [f.convert("RGBA") for f in frames]

    border_coords = []
    for x in range(w):
        border_coords.append((x, 0))
        border_coords.append((x, h - 1))
    for y in range(h):
        border_coords.append((0, y))
        border_coords.append((w - 1, y))

    border_colors = [px[y * w + x][:3] for x, y in border_coords if px[y * w + x][3] >= 200]
    if not border_colors:
        return [f.convert("RGBA") for f in frames]

    buckets = {}
    for r, g, b in border_colors:
        key = (r // 16, g // 16, b // 16)
        buckets[key] = buckets.get(key, 0) + 1
    best_key, best_cnt = max(buckets.items(), key=lambda x: x[1])
    if best_cnt < len(border_colors) * 0.55:
        return [f.convert("RGBA") for f in frames]

    bg_samples = [c for c in border_colors if (c[0] // 16, c[1] // 16, c[2] // 16) == best_key]
    bg_r = sum(c[0] for c in bg_samples) // len(bg_samples)
    bg_g = sum(c[1] for c in bg_samples) // len(bg_samples)
    bg_b = sum(c[2] for c in bg_samples) // len(bg_samples)

    out_frames = []
    for frm in frames:
        im = frm.convert("RGBA")
        fw, fh = im.size
        fpx = list(im.getdata())
        visited = bytearray(fw * fh)
        q = deque()

        def is_bg(idx):
            r, g, b, a = fpx[idx]
            if a < 40:
                return True
            dr = r - bg_r
            dg = g - bg_g
            db = b - bg_b
            return (dr * dr + dg * dg + db * db) <= 2200

        for x in range(fw):
            for y in (0, fh - 1):
                idx = y * fw + x
                if not visited[idx] and is_bg(idx):
                    visited[idx] = 1
                    q.append((x, y))
        for y in range(fh):
            for x in (0, fw - 1):
                idx = y * fw + x
                if not visited[idx] and is_bg(idx):
                    visited[idx] = 1
                    q.append((x, y))

        while q:
            cx, cy = q.popleft()
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < fw and 0 <= ny < fh:
                    nidx = ny * fw + nx
                    if not visited[nidx] and is_bg(nidx):
                        visited[nidx] = 1
                        q.append((nx, ny))

        new_px = [
            (0, 0, 0, 0) if visited[i] else fpx[i]
            for i in range(fw * fh)
        ]
        im.putdata(new_px)
        out_frames.append(im)
    return out_frames


def extract_animation_frames(raw_bytes, is_video=False):
    frames = []
    durations_ms = []

    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            n_frames = getattr(im, "n_frames", 1)
            if n_frames > 1:
                step = max(1, n_frames // 90)
                for i in range(0, n_frames, step):
                    im.seek(i)
                    dur = im.info.get("duration", 40)
                    if not dur or dur < 16:
                        dur = 40
                    frames.append(im.convert("RGBA").copy())
                    durations_ms.append(float(dur) * step)
                    if len(frames) >= 90:
                        break
        except Exception:
            frames = []

    if not frames and HAS_AV:
        try:
            container = av.open(io.BytesIO(raw_bytes))
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 30.0
            if fps <= 1.0 or fps > 120.0:
                fps = 30.0
            step_ms = 1000.0 / fps
            raw_list = []
            for frame in container.decode(video=0):
                raw_list.append(frame.to_image().convert("RGBA"))
                if len(raw_list) >= 120:
                    break
            if raw_list:
                step = max(1, len(raw_list) // 60)
                for i in range(0, len(raw_list), step):
                    frames.append(raw_list[i])
                    durations_ms.append(step_ms * step)
        except Exception:
            frames = []

    if not frames and HAS_IMAGEIO:
        try:
            meta = iio.immeta(raw_bytes)
            fps = float(meta.get("fps", 30.0) or 30.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 30.0
            step_ms = 1000.0 / fps
            arrs = iio.imread(raw_bytes)
            step = max(1, len(arrs) // 60)
            for i in range(0, len(arrs), step):
                frames.append(Image.fromarray(arrs[i]).convert("RGBA"))
                durations_ms.append(step_ms * step)
                if len(frames) >= 60:
                    break
        except Exception:
            frames = []

    if not frames:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        frames = [im]
        durations_ms = [1000.0]

    frames = remove_solid_bg_if_opaque(frames)
    total_ms = sum(durations_ms) if durations_ms else 1000.0
    total_ms = max(250.0, min(3000.0, total_ms))
    total_frames = max(15, min(180, int(round((total_ms / 1000.0) * 60.0))))
    return frames, total_frames


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def _color_sat(c):
    mx = max(c[0], c[1], c[2])
    mn = min(c[0], c[1], c[2])
    return (mx - mn) / 255.0


def _color_lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def extract_clean_palette(opaque_rgbs, max_colors=14):
    if not opaque_rgbs:
        return [(20, 20, 22)]

    dark_pixels = [c for c in opaque_rgbs if _color_lum(c) < 105 and _color_sat(c) < 0.45]
    light_pixels = [c for c in opaque_rgbs if _color_lum(c) >= 105 or _color_sat(c) >= 0.45]

    palette = []
    if len(dark_pixels) >= max(4, int(len(opaque_rgbs) * 0.004)):
        avg_lum = sum(_color_lum(c) for c in dark_pixels) / len(dark_pixels)
        c_val = max(14, min(36, int(round(avg_lum * 0.35))))
        palette.append((c_val, c_val, min(255, c_val + 2)))

    if not light_pixels:
        return palette if palette else [(20, 20, 22)]

    white_pixels = [c for c in light_pixels if c[0] >= 225 and c[1] >= 225 and c[2] >= 225 and _color_sat(c) < 0.12]
    if len(white_pixels) >= max(4, int(len(opaque_rgbs) * 0.004)):
        palette.append((255, 255, 255))

    sample = light_pixels
    if len(sample) > 25000:
        step = len(sample) // 25000
        sample = sample[::step]

    side = int(math.ceil(math.sqrt(len(sample))))
    padded = sample + [sample[-1]] * (side * side - len(sample))
    tmp_im = Image.new("RGB", (side, side))
    tmp_im.putdata(padded)

    q_num = min(48, max(16, max_colors * 3))
    q_im = tmp_im.quantize(colors=q_num, method=Image.Quantize.MEDIANCUT)
    raw_pal = q_im.getpalette() or []
    hist = q_im.histogram()

    clusters = []
    for idx in range(q_num):
        cnt = hist[idx] if idx < len(hist) else 0
        if cnt <= 0:
            continue
        r = raw_pal[idx * 3]
        g = raw_pal[idx * 3 + 1]
        b = raw_pal[idx * 3 + 2]
        clusters.append(((r, g, b), cnt))

    clusters.sort(key=lambda x: (-_color_sat(x[0]) * 1.4 - (x[1] / float(max(1, len(sample))))))

    for col, cnt in clusters:
        if len(palette) >= max_colors:
            break
        if any(_rgb_dist_sq(col, ex) < 380 for ex in palette):
            continue
        palette.append(col)

    clusters.sort(key=lambda x: -x[1])
    for col, cnt in clusters:
        if len(palette) >= max_colors:
            break
        if any(_rgb_dist_sq(col, ex) < 220 for ex in palette):
            continue
        palette.append(col)

    return palette if palette else [(20, 20, 22)]


def build_shared_palette(frames, max_colors=14):
    all_rgbs = []
    step_f = max(1, len(frames) // 10)
    for frm in frames[::step_f]:
        sm = frm.resize((128, 128), Image.Resampling.BILINEAR)
        for r, g, b, a in sm.getdata():
            if a >= 175:
                all_rgbs.append((r, g, b))
    return extract_clean_palette(all_rgbs, max_colors=max_colors)


def clean_outer_fringe_colors(grid, w, h, palette):
    dark_set = {i for i, c in enumerate(palette) if _color_lum(c) < 105 and _color_sat(c) < 0.45}
    light_pale_set = {
        i for i, c in enumerate(palette)
        if i not in dark_set and _color_lum(c) > 205 and _color_sat(c) < 0.25
    }
    if not light_pale_set:
        return

    for _ in range(3):
        updates = []
        for y in range(h):
            row = grid[y]
            for x in range(w):
                c = row[x]
                if c not in light_pale_set:
                    continue
                touches_bg = False
                neighbor_counts = {}
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        touches_bg = True
                        continue
                    nrow = grid[ny]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= w:
                            touches_bg = True
                            continue
                        nc = nrow[nx]
                        if nc == -1:
                            touches_bg = True
                        elif nc != c and nc not in dark_set:
                            neighbor_counts[nc] = neighbor_counts.get(nc, 0) + 1
                if touches_bg and neighbor_counts:
                    best_nc, best_cnt = max(neighbor_counts.items(), key=lambda item: item[1])
                    if best_cnt >= 2:
                        updates.append((x, y, best_nc))
        if not updates:
            break
        for x, y, nc in updates:
            grid[y][x] = nc


def thicken_dark_lines_in_grid(grid, w, h, dark_set):
    if not dark_set:
        return
    dark_idx = next(iter(dark_set))
    to_dark = []
    for y in range(1, h - 1):
        row = grid[y]
        for x in range(1, w - 1):
            c = row[x]
            if c == -1 or c in dark_set:
                continue
            has_dark_4 = (
                grid[y - 1][x] in dark_set or
                grid[y + 1][x] in dark_set or
                row[x - 1] in dark_set or
                row[x + 1] in dark_set
            )
            if not has_dark_4:
                continue
            has_bg_8 = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if grid[y + dy][x + dx] == -1:
                        has_bg_8 = True
                        break
                if has_bg_8:
                    break
            if has_bg_8:
                to_dark.append((x, y))
    for x, y in to_dark:
        grid[y][x] = dark_idx


def clean_grid_majority(grid, w, h, passes=2, protected_indices=None):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        changes = []
        for y in range(h):
            row = grid[y]
            for x in range(w):
                c = row[x]
                if c == -1 or c in protected_indices:
                    continue
                same = 0
                counts = {}
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        continue
                    nrow = grid[ny]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= w:
                            continue
                        nc = nrow[nx]
                        if nc == c:
                            same += 1
                        elif nc != -1:
                            counts[nc] = counts.get(nc, 0) + 1
                if same <= 1 and counts:
                    best_c, best_cnt = max(counts.items(), key=lambda item: item[1])
                    if best_cnt >= 4:
                        changes.append((x, y, best_c))
        if not changes:
            break
        for x, y, bc in changes:
            grid[y][x] = bc


def dilate_mask_4(mask, w, h, allowed_mask=None):
    out = [row[:] for row in mask]
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if row[x]:
                if y > 0 and (allowed_mask is None or allowed_mask[y - 1][x]):
                    out[y - 1][x] = 1
                if y + 1 < h and (allowed_mask is None or allowed_mask[y + 1][x]):
                    out[y + 1][x] = 1
                if x > 0 and (allowed_mask is None or allowed_mask[y][x - 1]):
                    out[y][x - 1] = 1
                if x + 1 < w and (allowed_mask is None or allowed_mask[y][x + 1]):
                    out[y][x + 1] = 1
    return out


def extract_loops_from_mask(mask, w, h):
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
        while True:
            nbrs = edges.get(curr)
            if not nbrs:
                break
            if len(nbrs) == 1 or prev_dir is None:
                nxt = nbrs.pop(0)
            else:
                best_i = 0
                for idx_n, cand in enumerate(nbrs):
                    dx = cand[0] - curr[0]
                    dy = cand[1] - curr[1]
                    if (dx, dy) != prev_dir:
                        best_i = idx_n
                        break
                nxt = nbrs.pop(best_i)
            if not nbrs:
                del edges[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append(curr)

        if len(loop) >= 4:
            cleaned = []
            n_l = len(loop)
            for i in range(n_l):
                p0 = loop[(i - 1) % n_l]
                p1 = loop[i]
                p2 = loop[(i + 1) % n_l]
                if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) != 0:
                    cleaned.append(p1)
            if len(cleaned) >= 3:
                loops.append(cleaned)
    return loops


def smooth_diagonal_stairs(pts, iterations=8):
    cur = [(float(p[0]), float(p[1])) for p in pts]
    for _ in range(iterations):
        n = len(cur)
        if n < 5:
            break
        nxt = []
        for i in range(n):
            p_prev = cur[(i - 1) % n]
            p_curr = cur[i]
            p_next = cur[(i + 1) % n]
            v1x = p_curr[0] - p_prev[0]
            v1y = p_curr[1] - p_prev[1]
            v2x = p_next[0] - p_curr[0]
            v2y = p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 1e-5 and l2 > 1e-5:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.68:
                    nxt.append(p_curr)
                    continue
            nx = 0.25 * p_prev[0] + 0.5 * p_curr[0] + 0.25 * p_next[0]
            ny = 0.25 * p_prev[1] + 0.5 * p_curr[1] + 0.25 * p_next[1]
            nxt.append((nx, ny))
        cur = nxt
    return cur


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 4:
        return pts

    def perp_dist_sq(p, a, b):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        d2 = dx * dx + dy * dy
        if d2 <= 1e-9:
            return (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2
        t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / d2
        t = max(0.0, min(1.0, t))
        proj_x = a[0] + t * dx
        proj_y = a[1] + t * dy
        return (p[0] - proj_x) ** 2 + (p[1] - proj_y) ** 2

    eps_sq = epsilon * epsilon
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    stack = [(0, n - 1)]

    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        max_d = -1.0
        max_i = -1
        a = pts[s]
        b = pts[e]
        for i in range(s + 1, e):
            d = perp_dist_sq(pts[i], a, b)
            if d > max_d:
                max_d = d
                max_i = i
        if max_d > eps_sq and max_i != -1:
            keep[max_i] = 1
            stack.append((s, max_i))
            stack.append((max_i, e))

    res = [pts[i] for i in range(n) if keep[i]]
    return res if len(res) >= 3 else pts


def loop_signed_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += (x1 * y2 - x2 * y1)
    return 0.5 * area


def build_shape_group_for_mask(mask, w, h, rgb, scale_x, scale_y, off_x, off_y, epsilon, smooth_iters, round_digits=1, min_area=2.0):
    loops = extract_loops_from_mask(mask, w, h)
    if not loops:
        return None

    path_items = []
    for loop in loops:
        if abs(loop_signed_area(loop)) < min_area:
            continue
        sm = smooth_diagonal_stairs(loop, iterations=smooth_iters)
        simp = rdp_simplify(sm, epsilon=epsilon)
        if len(simp) < 3:
            continue
        if round_digits == 0:
            verts = [[int(round(p[0] * scale_x + off_x)), int(round(p[1] * scale_y + off_y))] for p in simp]
        else:
            verts = [[round(p[0] * scale_x + off_x, round_digits), round(p[1] * scale_y + off_y, round_digits)] for p in simp]

        dedup = []
        for v in verts:
            if not dedup or dedup[-1] != v:
                dedup.append(v)
        if len(dedup) > 1 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) < 3:
            continue

        zeros = [[0, 0]] * len(dedup)
        path_items.append({
            "ty": "sh",
            "ks": {
                "a": 0,
                "k": {
                    "i": zeros,
                    "o": zeros,
                    "v": dedup,
                    "c": True
                }
            }
        })

    if not path_items:
        return None

    r, g, b = rgb
    fill_item = {
        "ty": "fl",
        "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
        "o": {"a": 0, "k": 100},
        "r": 1
    }
    tr_item = {
        "ty": "tr",
        "p": {"a": 0, "k": [0, 0]},
        "a": {"a": 0, "k": [0, 0]},
        "s": {"a": 0, "k": [100, 100]},
        "r": {"a": 0, "k": 0},
        "o": {"a": 0, "k": 100}
    }
    return {
        "ty": "gr",
        "it": path_items + [fill_item, tr_item]
    }


def vectorize_pil_image(
    im,
    grid_size=240,
    max_colors=14,
    epsilon=0.32,
    target_max=512.0,
    fixed_box=None,
    smooth_iters=9,
    passes=2,
    shared_palette=None,
    round_digits=1
):
    im = im.convert("RGBA")
    box = fixed_box if fixed_box is not None else im.getbbox()
    if not box:
        return []

    cropped = im.crop(box)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    aspect = cw / float(ch)
    if aspect >= 1.0:
        gw = max(24, int(round(grid_size)))
        gh = max(24, int(round(grid_size / aspect)))
        dst_w = target_max
        dst_h = target_max / aspect
    else:
        gh = max(24, int(round(grid_size)))
        gw = max(24, int(round(grid_size * aspect)))
        dst_h = target_max
        dst_w = target_max * aspect

    off_x = (512.0 - dst_w) / 2.0
    off_y = (512.0 - dst_h) / 2.0
    scale_x = dst_w / float(gw)
    scale_y = dst_h / float(gh)

    resized = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    px = list(resized.getdata())

    if shared_palette is not None:
        palette = shared_palette
    else:
        opaque_rgbs = [(r, g, b) for r, g, b, a in px if a >= 175]
        palette = extract_clean_palette(opaque_rgbs, max_colors=max_colors)

    grid = [[-1] * gw for _ in range(gh)]
    cache = {}
    for idx_p, (r, g, b, a) in enumerate(px):
        if a < 175:
            continue
        key = (r >> 2, g >> 2, b >> 2)
        c_idx = cache.get(key)
        if c_idx is None:
            best_i = 0
            best_d = 10 ** 9
            for i_pal, pcol in enumerate(palette):
                d = _rgb_dist_sq((r, g, b), pcol)
                if d < best_d:
                    best_d = d
                    best_i = i_pal
            cache[key] = best_i
            c_idx = best_i
        grid[idx_p // gw][idx_p % gw] = c_idx

    clean_outer_fringe_colors(grid, gw, gh, palette)

    dark_indices = {i for i, c in enumerate(palette) if _color_lum(c) < 105 and _color_sat(c) < 0.45}
    thicken_dark_lines_in_grid(grid, gw, gh, dark_indices)
    clean_grid_majority(grid, gw, gh, passes=passes, protected_indices=dark_indices)

    color_counts = {}
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c != -1:
                color_counts[c] = color_counts.get(c, 0) + 1

    if not color_counts:
        return []

    non_dark_indices = [c for c in color_counts if c not in dark_indices]
    non_dark_indices.sort(key=lambda c: -color_counts[c])
    dark_present = [c for c in color_counts if c in dark_indices]
    dark_present.sort(key=lambda c: -color_counts[c])

    shapes = []
    min_poly_area = 1.6 if grid_size >= 200 else 1.2

    # 1. Единая базовая подложка всего силуэта (цветом контура, если есть тёмная обводка, иначе самым крупным цветом)
    base_rgb = palette[dark_present[0]] if dark_present else palette[non_dark_indices[0]]
    silhouette_mask = [[1 if grid[y][x] != -1 else 0 for x in range(gw)] for y in range(gh)]
    base_grp = build_shape_group_for_mask(
        silhouette_mask, gw, gh, base_rgb,
        scale_x, scale_y, off_x, off_y,
        epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits, min_area=min_poly_area
    )
    if base_grp:
        shapes.append(base_grp)

    # 2. Все цветные и белые заливки поверх базовой подложки (с микронахлёстом друг под друга, но без захода на контур)
    non_dark_mask = [[1 if (grid[y][x] != -1 and grid[y][x] not in dark_indices) else 0 for x in range(gw)] for y in range(gh)]
    for idx_nd, c_idx in enumerate(non_dark_indices):
        raw_mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        if len(non_dark_indices) > 1:
            draw_mask = dilate_mask_4(raw_mask, gw, gh, allowed_mask=non_dark_mask)
        else:
            draw_mask = raw_mask
        grp = build_shape_group_for_mask(
            draw_mask, gw, gh, palette[c_idx],
            scale_x, scale_y, off_x, off_y,
            epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits, min_area=min_poly_area
        )
        if grp:
            shapes.append(grp)

    # 3. Внутренние тёмные линии и детали (глаза, рот, лапки, усы) поверх светлых заливок
    if dark_present:
        dark_rgb = palette[dark_present[0]]
        interior_dark_mask = [[0] * gw for _ in range(gh)]
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                if grid[y][x] not in dark_indices:
                    continue
                touches_bg = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if grid[y + dy][x + dx] == -1:
                            touches_bg = True
                            break
                    if touches_bg:
                        break
                if not touches_bg:
                    interior_dark_mask[y][x] = 1

        int_grp = build_shape_group_for_mask(
            interior_dark_mask, gw, gh, dark_rgb,
            scale_x, scale_y, off_x, off_y,
            epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits, min_area=1.0
        )
        if int_grp:
            shapes.append(int_grp)

    # В Lottie порядок отрисовки layers/shapes идёт снизу вверх (первый в списке — самый верхний), поэтому переворачиваем!
    shapes.reverse()
    return shapes


def build_animated_gif_tgs(frames, total_frames, effect_id):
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

    shared_pal_14 = build_shared_palette(frames, max_colors=14)
    shared_pal_10 = build_shared_palette(frames, max_colors=10)
    shared_pal_8 = build_shared_palette(frames, max_colors=8)

    presets = [
        (min(len(frames), 14), 225, shared_pal_14, 0.32, 9, 1),
        (min(len(frames), 12), 205, shared_pal_14, 0.35, 8, 1),
        (min(len(frames), 10), 185, shared_pal_10, 0.38, 7, 0),
        (min(len(frames), 9), 165, shared_pal_10, 0.42, 7, 0),
        (min(len(frames), 8), 145, shared_pal_8, 0.46, 6, 0),
        (min(len(frames), 6), 115, shared_pal_8, 0.52, 5, 0),
        (min(len(frames), 5), 96, shared_pal_8, 0.58, 5, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, pal, eps, sm_it, r_dig in presets:
        n_src = len(frames)
        if n_src > max_f:
            sub_frames = [frames[min(n_src - 1, int(((i + 0.5) * n_src) / float(max_f)))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        ticks_per_frame = max(2, int(round(total_frames / float(n_f))))
        aligned_total = ticks_per_frame * n_f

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
                smooth_iters=sm_it,
                passes=2,
                shared_palette=pal,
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


def _extract_kf_points(prop, default_val):
    if not isinstance(prop, dict):
        return [default_val]
    if prop.get("a", 0) == 0:
        val = prop.get("k", default_val)
        return [val if isinstance(val, (list, int, float)) else default_val]
    kfs = prop.get("k", [])
    if not isinstance(kfs, list):
        return [default_val]
    vals = []
    for kf in kfs:
        if isinstance(kf, dict):
            if "s" in kf:
                vals.append(kf["s"])
            if "e" in kf:
                vals.append(kf["e"])
    return vals if vals else [default_val]


def _collect_shape_local_points(items):
    pts = []
    if not isinstance(items, list):
        return pts
    for it in items:
        if not isinstance(it, dict):
            continue
        ty = it.get("ty")
        if ty == "gr":
            sub_pts = _collect_shape_local_points(it.get("it", []))
            tr = None
            for sub in it.get("it", []):
                if isinstance(sub, dict) and sub.get("ty") == "tr":
                    tr = sub
                    break
            if tr and sub_pts:
                p_vals = _extract_kf_points(tr.get("p"), [0.0, 0.0])
                a_vals = _extract_kf_points(tr.get("a"), [0.0, 0.0])
                s_vals = _extract_kf_points(tr.get("s"), [100.0, 100.0])
                r_vals = _extract_kf_points(tr.get("r"), 0.0)
                for px, py in sub_pts:
                    for p_v in p_vals:
                        for a_v in a_vals:
                            for s_v in s_vals:
                                for r_v in r_vals:
                                    ang = math.radians(float(r_v[0] if isinstance(r_v, list) else r_v))
                                    sx = float(s_v[0]) / 100.0
                                    sy = float(s_v[1]) / 100.0
                                    dx = (px - float(a_v[0])) * sx
                                    dy = (py - float(a_v[1])) * sy
                                    rx = dx * math.cos(ang) - dy * math.sin(ang) + float(p_v[0])
                                    ry = dx * math.sin(ang) + dy * math.cos(ang) + float(p_v[1])
                                    pts.append((rx, ry))
            else:
                pts.extend(sub_pts)
        elif ty == "sh":
            ks = it.get("ks", {})
            k_data = ks.get("k")
            if isinstance(k_data, dict):
                for v in k_data.get("v", []):
                    if isinstance(v, list) and len(v) >= 2:
                        pts.append((float(v[0]), float(v[1])))
            elif isinstance(k_data, list):
                for kf in k_data:
                    if isinstance(kf, dict):
                        for key_se in ("s", "e"):
                            arr = kf.get(key_se)
                            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                                for v in arr[0].get("v", []):
                                    if isinstance(v, list) and len(v) >= 2:
                                        pts.append((float(v[0]), float(v[1])))
        elif ty in ("rc", "el"):
            p_vals = _extract_kf_points(it.get("p"), [0.0, 0.0])
            s_vals = _extract_kf_points(it.get("s"), [0.0, 0.0])
            for pv in p_vals:
                for sv in s_vals:
                    cx, cy = float(pv[0]), float(pv[1])
                    hw, hh = float(sv[0]) / 2.0, float(sv[1]) / 2.0
                    pts.extend([(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)])
    return pts


def _apply_layer_chain_transforms(pts, layer, layer_map, depth=0):
    if not pts or depth > 12:
        return pts
    ks = layer.get("ks", {})
    p_vals = _extract_kf_points(ks.get("p"), [0.0, 0.0])
    a_vals = _extract_kf_points(ks.get("a"), [0.0, 0.0])
    s_vals = _extract_kf_points(ks.get("s"), [100.0, 100.0])
    r_vals = _extract_kf_points(ks.get("r"), 0.0)

    if len(p_vals) > 4:
        p_vals = [p_vals[0], p_vals[len(p_vals) // 2], p_vals[-1]]
    if len(s_vals) > 3:
        s_vals = [s_vals[0], s_vals[-1]]
    if len(r_vals) > 3:
        r_vals = [r_vals[0], r_vals[-1]]

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox_pts = [(min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)), (min(xs), max(ys))]

    out = []
    for px, py in bbox_pts:
        for pv in p_vals:
            for av_pt in a_vals:
                for sv in s_vals:
                    for rv in r_vals:
                        ang = math.radians(float(rv[0] if isinstance(rv, list) else rv))
                        sx = float(sv[0]) / 100.0
                        sy = float(sv[1]) / 100.0
                        dx = (px - float(av_pt[0])) * sx
                        dy = (py - float(av_pt[1])) * sy
                        rx = dx * math.cos(ang) - dy * math.sin(ang) + float(pv[0])
                        ry = dx * math.sin(ang) + dy * math.cos(ang) + float(pv[1])
                        out.append((rx, ry))

    parent_id = layer.get("parent")
    if parent_id is not None and parent_id in layer_map:
        return _apply_layer_chain_transforms(out, layer_map[parent_id], layer_map, depth + 1)
    return out


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    layer_map = {lyr.get("ind"): lyr for lyr in layers if isinstance(lyr, dict) and "ind" in lyr}
    all_pts = []
    for lyr in layers:
        if not isinstance(lyr, dict):
            continue
        if lyr.get("ty") == 4:
            local_pts = _collect_shape_local_points(lyr.get("shapes", []))
            if local_pts:
                world_pts = _apply_layer_chain_transforms(local_pts, lyr, layer_map)
                all_pts.extend(world_pts)
    if not all_pts:
        return None
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 1.0 or max_y - min_y < 1.0:
        return None
    return (min_x, min_y, max_x, max_y)


def wrap_lottie_with_effect(base_lottie, effect_id):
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
        min_x, min_y, max_x, max_y = bounds
        bw = max_x - min_x
        bh = max_y - min_y
        anchor_x = (min_x + max_x) / 2.0
        anchor_y = (min_y + max_y) / 2.0
        fit_scale = min(fit_box / bw, fit_box / bh) * 100.0
    else:
        anchor_x = orig_w / 2.0
        anchor_y = orig_h / 2.0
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
    kind = src_tuple[0]
    if kind == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id)

    if kind == "gif_frames":
        if len(src_tuple) >= 3:
            frames, total_frames = src_tuple[1], src_tuple[2]
        elif len(src_tuple) == 2 and isinstance(src_tuple[1], tuple) and len(src_tuple[1]) == 2:
            frames, total_frames = src_tuple[1]
        else:
            frames = src_tuple[1]
            total_frames = 60
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    im = src_tuple[1]
    total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    presets = [
        (360, 24, 0.32, 10, 1),
        (280, 18, 0.38, 8, 1),
        (220, 14, 0.45, 7, 0),
        (170, 10, 0.55, 6, 0),
    ]

    best_tgs = None
    for grid_sz, max_c, eps, sm_it, r_dig in presets:
        shapes = vectorize_pil_image(
            im,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            fixed_box=None,
            smooth_iters=sm_it,
            passes=2,
            shared_palette=None,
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

        layer = {
            "ddd": 0, "ind": 1, "ty": 4, "nm": "vector_sticker", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_kf}
            },
            "ao": 0, "shapes": shapes, "ip": 0, "op": total_frames, "st": 0, "bm": 0
        }
        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": total_frames,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": [layer]
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs
