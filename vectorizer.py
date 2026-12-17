import io
import json
import gzip
import math
import re
from collections import deque
from PIL import Image, ImageFilter

try:
    import imageio.v3 as iio
except Exception:
    iio = None

try:
    import av
except Exception:
    av = None

try:
    import cairosvg
except Exception:
    cairosvg = None

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    if not raw_bytes:
        return raw_bytes
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:1024]):
        if cairosvg is not None:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        raise RuntimeError("Для конвертации SVG требуется библиотека cairosvg.")
    return raw_bytes


def remove_solid_bg_if_opaque(im):
    im = im.convert("RGBA")
    w, h = im.size
    if w < 4 or h < 4:
        return im
    px = list(im.getdata())
    n = len(px)

    border_indices = []
    for x in range(w):
        border_indices.append(x)
        border_indices.append((h - 1) * w + x)
    for y in range(1, h - 1):
        border_indices.append(y * w)
        border_indices.append(y * w + (w - 1))

    opaque_border = [px[idx] for idx in border_indices if px[idx][3] >= 180]
    if len(opaque_border) < len(border_indices) * 0.65:
        return im

    buckets = {}
    for r, g, b, a in opaque_border:
        key = (r >> 4, g >> 4, b >> 4)
        buckets[key] = buckets.get(key, 0) + 1
    dom_key, dom_cnt = max(buckets.items(), key=lambda x: x[1])
    if dom_cnt < len(opaque_border) * 0.55:
        return im

    dom_samples = [c for c in opaque_border if (c[0] >> 4, c[1] >> 4, c[2] >> 4) == dom_key]
    bg_r = sum(c[0] for c in dom_samples) // len(dom_samples)
    bg_g = sum(c[1] for c in dom_samples) // len(dom_samples)
    bg_b = sum(c[2] for c in dom_samples) // len(dom_samples)

    visited = bytearray(n)
    q = deque()
    thresh_sq = 48 * 48

    def is_bg_color(idx):
        r, g, b, a = px[idx]
        if a < 180:
            return True
        dr = r - bg_r
        dg = g - bg_g
        db = b - bg_b
        return (dr * dr + dg * dg + db * db) <= thresh_sq

    for idx in border_indices:
        if not visited[idx] and is_bg_color(idx):
            visited[idx] = 1
            q.append(idx)

    while q:
        curr = q.popleft()
        cx = curr % w
        cy = curr // w
        if cx > 0:
            ni = curr - 1
            if not visited[ni] and is_bg_color(ni):
                visited[ni] = 1
                q.append(ni)
        if cx + 1 < w:
            ni = curr + 1
            if not visited[ni] and is_bg_color(ni):
                visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = curr - w
            if not visited[ni] and is_bg_color(ni):
                visited[ni] = 1
                q.append(ni)
        if cy + 1 < h:
            ni = curr + w
            if not visited[ni] and is_bg_color(ni):
                visited[ni] = 1
                q.append(ni)

    new_px = list(px)
    for idx in range(n):
        if visited[idx]:
            new_px[idx] = (0, 0, 0, 0)
        elif px[idx][3] >= 180:
            r, g, b, a = px[idx]
            has_bg_neighbor = False
            cx = idx % w
            cy = idx // w
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and visited[ny * w + nx]:
                    has_bg_neighbor = True
                    break
            if has_bg_neighbor:
                dr = r - bg_r
                dg = g - bg_g
                db = b - bg_b
                dist = math.sqrt(dr * dr + dg * dg + db * db)
                if dist < 85.0:
                    new_a = max(0, min(255, int((dist / 85.0) * 255)))
                    new_px[idx] = (r, g, b, new_a)

    out = Image.new("RGBA", (w, h))
    out.putdata(new_px)
    return out


def extract_animation_frames(raw_bytes, is_video=False, max_frames=20):
    raw_frames = []
    durations_ms = []

    if is_video and av is not None:
        try:
            container = av.open(io.BytesIO(raw_bytes))
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 24.0
            if fps <= 1.0 or fps > 120.0:
                fps = 24.0
            step_ms = 1000.0 / fps
            for frame in container.decode(video=0):
                rgba = frame.to_image().convert("RGBA")
                raw_frames.append(rgba)
                durations_ms.append(step_ms)
                if len(raw_frames) >= 120:
                    break
            container.close()
        except Exception:
            raw_frames = []
            durations_ms = []

    if not raw_frames:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            n_frames = getattr(im, "n_frames", 1)
            for idx in range(min(n_frames, 120)):
                im.seek(idx)
                dur = float(im.info.get("duration", 42) or 42)
                if dur < 16.0:
                    dur = 42.0
                raw_frames.append(im.convert("RGBA").copy())
                durations_ms.append(dur)
        except Exception:
            raw_frames = []
            durations_ms = []

    if not raw_frames and iio is not None:
        try:
            imgs = iio.imread(raw_bytes)
            for arr in imgs[:120]:
                raw_frames.append(Image.fromarray(arr).convert("RGBA"))
                durations_ms.append(42.0)
        except Exception:
            pass

    if not raw_frames:
        raise ValueError("Не удалось извлечь кадры из анимации.")

    cleaned_frames = [remove_solid_bg_if_opaque(f) for f in raw_frames]
    total_ms = sum(durations_ms)
    if total_ms <= 0:
        total_ms = len(cleaned_frames) * 42.0

    dur_sec = max(0.30, min(3.0, total_ms / 1000.0))
    total_frames = max(18, min(180, int(round(dur_sec * 60.0))))

    if len(cleaned_frames) > max_frames:
        n_src = len(cleaned_frames)
        sampled = [cleaned_frames[int(((i + 0.5) * n_src) / float(max_frames))] for i in range(max_frames)]
        cleaned_frames = sampled

    return cleaned_frames, total_frames


def extract_clean_palette(images_rgba, max_colors=14):
    opaque_pixels = []
    for im in images_rgba:
        w, h = im.size
        step = 1 if (w * h) <= 90000 else 2
        px = list(im.getdata())
        for y in range(0, h, step):
            row_off = y * w
            for x in range(0, w, step):
                r, g, b, a = px[row_off + x]
                if a >= 185:
                    opaque_pixels.append((r, g, b))

    if not opaque_pixels:
        return [(0, 0, 0)]

    dark_rgbs = []
    white_rgbs = []
    color_rgbs = []

    for r, g, b in opaque_pixels:
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx) if mx > 0 else 0.0
        if lum < 105.0 and sat < 0.45:
            dark_rgbs.append((r, g, b))
        elif lum >= 220.0 and sat < 0.18:
            white_rgbs.append((r, g, b))
        else:
            color_rgbs.append((r, g, b))

    palette = []
    if dark_rgbs:
        avg_lum = sum(int(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) for c in dark_rgbs) // len(dark_rgbs)
        c_val = max(16, min(38, avg_lum // 2))
        palette.append((c_val, c_val, c_val + 2))

    if white_rgbs:
        palette.append((255, 255, 255))

    if color_rgbs:
        rem_slots = max(2, max_colors - len(palette))
        sample_img = Image.new("RGB", (len(color_rgbs), 1))
        sample_img.putdata(color_rgbs)
        q_count = min(56, max(rem_slots * 3, 12))
        q_img = sample_img.quantize(colors=q_count, method=Image.Quantize.MEDIANCUT)
        raw_pal = q_img.getpalette() or []
        hist = q_img.histogram()
        clusters = []
        for i in range(q_count):
            cnt = hist[i] if i < len(hist) else 0
            if cnt > 0 and (i * 3 + 2) < len(raw_pal):
                rgb = (raw_pal[i * 3], raw_pal[i * 3 + 1], raw_pal[i * 3 + 2])
                mx = max(rgb)
                mn = min(rgb)
                sat = (mx - mn) / float(mx) if mx > 0 else 0.0
                clusters.append((cnt, sat, rgb))

        clusters.sort(key=lambda item: item[0], reverse=True)
        accent_clusters = sorted(
            [c for c in clusters if c[1] > 0.36 and c[0] >= max(3, len(color_rgbs) // 900)],
            key=lambda item: item[1] * math.log(item[0] + 2),
            reverse=True
        )

        ordered_candidates = []
        for _, _, rgb in accent_clusters[:4]:
            ordered_candidates.append(rgb)
        for _, _, rgb in clusters:
            ordered_candidates.append(rgb)

        for rgb in ordered_candidates:
            if len(palette) >= max_colors:
                break
            too_close = False
            for ex in palette:
                dr = rgb[0] - ex[0]
                dg = rgb[1] - ex[1]
                db = rgb[2] - ex[2]
                if (dr * dr + dg * dg + db * db) < 380:
                    too_close = True
                    break
            if not too_close:
                palette.append(rgb)

    if not palette:
        palette = [(0, 0, 0)]
    return palette


def build_shared_palette(frames, max_colors=14):
    return extract_clean_palette(frames, max_colors=max_colors)


def clean_outer_fringe_colors(grid, w, h, palette, dark_indices):
    lum_list = [0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] for c in palette]
    for _ in range(3):
        updates = []
        for y in range(h):
            row = grid[y]
            for x in range(w):
                c = row[x]
                if c < 0 or c in dark_indices:
                    continue
                if lum_list[c] < 165.0:
                    continue
                touches_bg = False
                same_cnt = 0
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
                        if nc < 0:
                            touches_bg = True
                        elif nc == c:
                            same_cnt += 1
                        elif nc not in dark_indices:
                            neighbor_counts[nc] = neighbor_counts.get(nc, 0) + 1
                if touches_bg and same_cnt <= 4 and neighbor_counts:
                    best_nc = max(neighbor_counts.items(), key=lambda kv: kv[1])[0]
                    updates.append((y, x, best_nc))
        if not updates:
            break
        for y, x, best_nc in updates:
            grid[y][x] = best_nc


def thicken_dark_lines_in_grid(grid, w, h, dark_indices):
    if not dark_indices:
        return
    dark_idx = min(dark_indices)
    updates = []
    for y in range(1, h - 1):
        row = grid[y]
        for x in range(1, w - 1):
            c = row[x]
            if c < 0 or c in dark_indices:
                continue
            adj_dark = 0
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if grid[y + dy][x + dx] in dark_indices:
                    adj_dark += 1
            if adj_dark >= 1:
                has_interior_support = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = grid[y + dy][x + dx]
                        if nc >= 0 and nc not in dark_indices:
                            has_interior_support = True
                            break
                    if has_interior_support:
                        break
                if has_interior_support and adj_dark >= 2:
                    updates.append((y, x))
    for y, x in updates:
        grid[y][x] = dark_idx


def clean_grid_majority(grid, w, h, protected_indices=None, passes=2):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        updates = []
        for y in range(1, h - 1):
            row = grid[y]
            for x in range(1, w - 1):
                c = row[x]
                if c in protected_indices:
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
                        else:
                            counts[nc] = counts.get(nc, 0) + 1
                if same <= 2 and counts:
                    best_c, best_n = max(counts.items(), key=lambda kv: kv[1])
                    if best_n >= 5:
                        updates.append((y, x, best_c))
        if not updates:
            break
        for y, x, best_c in updates:
            grid[y][x] = best_c


def dilate_mask_4(mask, w, h, allowed_mask=None):
    out = [row[:] for row in mask]
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if row[x]:
                if x > 0 and (allowed_mask is None or allowed_mask[y][x - 1]):
                    out[y][x - 1] = 1
                if x + 1 < w and (allowed_mask is None or allowed_mask[y][x + 1]):
                    out[y][x + 1] = 1
                if y > 0 and (allowed_mask is None or allowed_mask[y - 1][x]):
                    out[y - 1][x] = 1
                if y + 1 < h and (allowed_mask is None or allowed_mask[y + 1][x]):
                    out[y + 1][x] = 1
    return out


def trace_mask_polygons(mask, w, h):
    visited = [[False] * w for _ in range(h)]
    components = []

    for sy in range(h):
        for sx in range(w):
            if mask[sy][sx] and not visited[sy][sx]:
                comp = []
                q = deque([(sx, sy)])
                visited[sy][sx] = True
                while q:
                    cx, cy = q.popleft()
                    comp.append((cx, cy))
                    if cx > 0 and mask[cy][cx - 1] and not visited[cy][cx - 1]:
                        visited[cy][cx - 1] = True
                        q.append((cx - 1, cy))
                    if cx + 1 < w and mask[cy][cx + 1] and not visited[cy][cx + 1]:
                        visited[cy][cx + 1] = True
                        q.append((cx + 1, cy))
                    if cy > 0 and mask[cy - 1][cx] and not visited[cy - 1][cx]:
                        visited[cy - 1][cx] = True
                        q.append((cx, cy - 1))
                    if cy + 1 < h and mask[cy + 1][cx] and not visited[cy + 1][cx]:
                        visited[cy + 1][cx] = True
                        q.append((cx, cy + 1))
                components.append(comp)

    all_loops = []
    for comp in components:
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        edges = {}
        for x, y in comp:
            if (x, y - 1) not in comp_set:
                edges.setdefault((x, y), []).append((x + 1, y))
            if (x + 1, y) not in comp_set:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if (x, y + 1) not in comp_set:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if (x - 1, y) not in comp_set:
                edges.setdefault((x, y + 1), []).append((x, y))

        used_edges = set()
        for start_pt, next_pts in edges.items():
            for nxt in next_pts:
                edge_key = (start_pt, nxt)
                if edge_key in used_edges:
                    continue
                loop = [start_pt]
                used_edges.add(edge_key)
                curr = nxt
                prev = start_pt
                guard = 0
                while curr != start_pt and guard < 50000:
                    guard += 1
                    loop.append(curr)
                    candidates = edges.get(curr, [])
                    chosen = None
                    if len(candidates) == 1:
                        chosen = candidates[0]
                    else:
                        dx_in = curr[0] - prev[0]
                        dy_in = curr[1] - prev[1]
                        best_score = -999
                        for cand in candidates:
                            if (curr, cand) in used_edges:
                                continue
                            dx_out = cand[0] - curr[0]
                            dy_out = cand[1] - curr[1]
                            cross = dx_in * dy_out - dy_in * dx_out
                            dot = dx_in * dx_out + dy_in * dy_out
                            score = (2 if cross < 0 else (1 if dot > 0 else 0))
                            if score > best_score:
                                best_score = score
                                chosen = cand
                    if chosen is None:
                        break
                    used_edges.add((curr, chosen))
                    prev = curr
                    curr = chosen

                if len(loop) >= 3:
                    collinear_clean = []
                    n_l = len(loop)
                    for i in range(n_l):
                        p0 = loop[(i - 1) % n_l]
                        p1 = loop[i]
                        p2 = loop[(i + 1) % n_l]
                        if (p1[0] - p0[0]) * (p2[1] - p1[1]) != (p1[1] - p0[1]) * (p2[0] - p1[0]):
                            collinear_clean.append(p1)
                    if len(collinear_clean) >= 3:
                        all_loops.append(collinear_clean)

    return all_loops


def smooth_diagonal_stairs(pts, iterations=10):
    res = [(float(p[0]), float(p[1])) for p in pts]
    for _ in range(iterations):
        n = len(res)
        if n < 4:
            break
        nxt = []
        for i in range(n):
            p_prev = res[(i - 1) % n]
            p_curr = res[i]
            p_next = res[(i + 1) % n]
            v1x = p_curr[0] - p_prev[0]
            v1y = p_curr[1] - p_prev[1]
            v2x = p_next[0] - p_curr[0]
            v2y = p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.74:
                    nxt.append(p_curr)
                    continue
            nxt.append((0.25 * p_prev[0] + 0.50 * p_curr[0] + 0.25 * p_next[0],
                        0.25 * p_prev[1] + 0.50 * p_curr[1] + 0.25 * p_next[1]))
        res = nxt
    return res


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n < 4 or epsilon <= 0:
        return pts
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    eps_sq = epsilon * epsilon
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        ax, ay = pts[s]
        bx, by = pts[e]
        dx = bx - ax
        dy = by - ay
        len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        max_idx = -1
        for i in range(s + 1, e):
            px, py = pts[i]
            if len_sq <= 1e-12:
                ddx = px - ax
                ddy = py - ay
                d_sq = ddx * ddx + ddy * ddy
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / len_sq
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                proj_x = ax + t * dx
                proj_y = ay + t * dy
                ddx = px - proj_x
                ddy = py - proj_y
                d_sq = ddx * ddx + ddy * ddy
            if d_sq > max_d_sq:
                max_d_sq = d_sq
                max_idx = i
        if max_d_sq > eps_sq and max_idx != -1:
            keep[max_idx] = 1
            stack.append((s, max_idx))
            stack.append((max_idx, e))
    return [pts[i] for i in range(n) if keep[i]]


def loop_signed_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area * 0.5


def vectorize_pil_image(
    im,
    grid_size=240,
    max_colors=14,
    epsilon=0.32,
    target_max=512.0,
    fixed_box=None,
    smooth_iters=10,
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

    scale_to_grid = min(grid_size / float(cw), grid_size / float(ch))
    gw = max(8, int(round(cw * scale_to_grid)))
    gh = max(8, int(round(ch * scale_to_grid)))
    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)

    palette = shared_palette if shared_palette is not None else extract_clean_palette([small], max_colors=max_colors)
    dark_indices = set()
    white_indices = set()
    for idx_c, (pr, pg, pb) in enumerate(palette):
        lum = 0.299 * pr + 0.587 * pg + 0.114 * pb
        if lum < 65.0:
            dark_indices.add(idx_c)
        elif pr >= 245 and pg >= 245 and pb >= 245:
            white_indices.add(idx_c)

    px = list(small.getdata())
    grid = [[-1] * gw for _ in range(gh)]
    for y in range(gh):
        row = grid[y]
        off = y * gw
        for x in range(gw):
            r, g, b, a = px[off + x]
            if a < 170:
                continue
            best_i = 0
            best_d = 10**9
            for idx_c, (pr, pg, pb) in enumerate(palette):
                dr = r - pr
                dg = g - pg
                db = b - pb
                d = dr * dr + dg * dg + db * db
                if d < best_d:
                    best_d = d
                    best_i = idx_c
            row[x] = best_i

    clean_outer_fringe_colors(grid, gw, gh, palette, dark_indices)
    clean_grid_majority(grid, gw, gh, protected_indices=dark_indices, passes=passes)
    thicken_dark_lines_in_grid(grid, gw, gh, dark_indices)

    all_fg_mask = [[1 if grid[y][x] >= 0 else 0 for x in range(gw)] for y in range(gh)]
    non_dark_mask = [[1 if (grid[y][x] >= 0 and grid[y][x] not in dark_indices) else 0 for x in range(gw)] for y in range(gh)]

    color_counts = {}
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c >= 0:
                color_counts[c] = color_counts.get(c, 0) + 1

    if not color_counts:
        return []

    non_dark_colors = [c for c in color_counts.keys() if c not in dark_indices]
    non_dark_colors.sort(key=lambda c: color_counts[c], reverse=True)
    dark_colors = [c for c in color_counts.keys() if c in dark_indices]
    dark_colors.sort(key=lambda c: color_counts[c], reverse=True)

    render_plan = []
    if dark_colors:
        render_plan.append((dark_colors[0], all_fg_mask))
    for idx_nd, c_idx in enumerate(non_dark_colors):
        c_mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        c_mask = dilate_mask_4(c_mask, gw, gh, allowed_mask=non_dark_mask)
        render_plan.append((c_idx, c_mask))

    if dark_colors:
        d0 = dark_colors[0]
        inner_dark_mask = [[0] * gw for _ in range(gh)]
        has_inner_dark = False
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                if grid[y][x] == d0:
                    touches_bg = False
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if grid[y + dy][x + dx] < 0:
                                touches_bg = True
                                break
                        if touches_bg:
                            break
                    if not touches_bg:
                        inner_dark_mask[y][x] = 1
                        has_inner_dark = True
        if has_inner_dark:
            render_plan.append((d0, inner_dark_mask))

    final_scale = min(target_max / float(gw), target_max / float(gh))
    off_x = (512.0 - gw * final_scale) * 0.5
    off_y = (512.0 - gh * final_scale) * 0.5

    def fmt_coord(val):
        if round_digits <= 0:
            return int(round(val))
        r_val = round(val, round_digits)
        if r_val == int(r_val):
            return int(r_val)
        return r_val

    shapes_out = []
    for c_idx, mask in render_plan:
        loops = trace_mask_polygons(mask, gw, gh)
        if not loops:
            continue
        r, g, b = palette[c_idx]
        rgba_norm = [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]

        group_items = []
        for loop in loops:
            area = abs(loop_signed_area(loop))
            if area < 1.5:
                continue
            sm = smooth_diagonal_stairs(loop, iterations=smooth_iters)
            simp = rdp_simplify(sm, epsilon=epsilon)
            if len(simp) < 3:
                continue
            verts = [[fmt_coord(off_x + px_i * final_scale), fmt_coord(off_y + py_i * final_scale)] for px_i, py_i in simp]
            zeros = [[0, 0]] * len(verts)
            group_items.append({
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

        if group_items:
            group_items.append({
                "ty": "fl",
                "c": {"a": 0, "k": rgba_norm},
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
            shapes_out.append({"ty": "gr", "it": group_items})

    return shapes_out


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

    presets = [
        (min(len(frames), 14), 220, 14, 0.30, 1),
        (min(len(frames), 12), 195, 13, 0.33, 1),
        (min(len(frames), 10), 170, 12, 0.36, 0),
        (min(len(frames), 8), 145, 11, 0.40, 0),
        (min(len(frames), 7), 125, 10, 0.44, 0),
        (min(len(frames), 6), 106, 9, 0.48, 0),
        (min(len(frames), 5), 90, 8, 0.54, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, max_c, eps, r_dig in presets:
        if len(frames) > max_f:
            n_src = len(frames)
            sub_frames = [frames[int(((i + 0.5) * n_src) / float(max_f))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        ticks_per_frame = max(1, int(round(total_frames / float(n_f))))
        aligned_total = max(18, min(180, ticks_per_frame * n_f))
        if ticks_per_frame * n_f > 180:
            ticks_per_frame = max(1, 180 // n_f)
            aligned_total = ticks_per_frame * n_f

        a_pos, a_scale, a_rot, a_op = build_keyframes(effect_id, aligned_total)
        shared_pal = build_shared_palette(sub_frames, max_colors=max_c)

        ctrl_layer = {
            "ddd": 0, "ind": 9999, "ty": 3, "nm": "anim_controller", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": a_op},
                "r": {"a": 1, "k": a_rot},
                "p": {"a": 1, "k": a_pos},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": a_scale}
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
                smooth_iters=10,
                passes=2,
                shared_palette=shared_pal,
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


def _extract_kf_values(prop):
    if not isinstance(prop, dict):
        return []
    val = prop.get("k")
    if prop.get("a", 0) == 0:
        return [val] if val is not None else []
    out = []
    if isinstance(val, list):
        for kf in val:
            if isinstance(kf, dict):
                if "s" in kf and kf["s"] is not None:
                    out.append(kf["s"])
                if "e" in kf and kf["e"] is not None:
                    out.append(kf["e"])
    return out


def _layer_local_points(layer):
    pts = []

    def walk_shapes(items):
        if not isinstance(items, list):
            return
        for it in items:
            if not isinstance(it, dict):
                continue
            ty = it.get("ty")
            if ty == "gr":
                walk_shapes(it.get("it", []))
            elif ty == "sh":
                ks = it.get("ks", {})
                k_val = ks.get("k")
                shapes_to_scan = []
                if isinstance(k_val, dict):
                    shapes_to_scan.append(k_val)
                elif isinstance(k_val, list):
                    for kf in k_val:
                        if isinstance(kf, dict):
                            for key_name in ("s", "e"):
                                sub = kf.get(key_name)
                                if isinstance(sub, list) and sub and isinstance(sub[0], dict):
                                    shapes_to_scan.append(sub[0])
                                elif isinstance(sub, dict):
                                    shapes_to_scan.append(sub)
                for sh_obj in shapes_to_scan:
                    verts = sh_obj.get("v")
                    if isinstance(verts, list):
                        for v in verts:
                            if isinstance(v, (list, tuple)) and len(v) >= 2:
                                pts.append((float(v[0]), float(v[1])))
            elif ty in ("rc", "el"):
                p_vals = _extract_kf_values(it.get("p", {}))
                s_vals = _extract_kf_values(it.get("s", {}))
                if not p_vals:
                    p_vals = [[0.0, 0.0]]
                if not s_vals:
                    s_vals = [[0.0, 0.0]]
                for pv in p_vals:
                    for sv in s_vals:
                        if isinstance(pv, (list, tuple)) and len(pv) >= 2 and isinstance(sv, (list, tuple)) and len(sv) >= 2:
                            cx, cy = float(pv[0]), float(pv[1])
                            hw, hh = abs(float(sv[0])) * 0.5, abs(float(sv[1])) * 0.5
                            pts.extend([(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)])

    walk_shapes(layer.get("shapes", []))
    return pts


def _apply_layer_transform_samples(layer, pts):
    if not pts:
        return []
    ks = layer.get("ks", {})
    a_vals = [v for v in _extract_kf_values(ks.get("a", {})) if isinstance(v, (list, tuple)) and len(v) >= 2] or [[0.0, 0.0]]
    p_vals = [v for v in _extract_kf_values(ks.get("p", {})) if isinstance(v, (list, tuple)) and len(v) >= 2] or [[0.0, 0.0]]
    s_vals = [v for v in _extract_kf_values(ks.get("s", {})) if isinstance(v, (list, tuple)) and len(v) >= 2] or [[100.0, 100.0]]
    r_raw = _extract_kf_values(ks.get("r", {}))
    r_vals = []
    for rv in r_raw:
        if isinstance(rv, (int, float)):
            r_vals.append(float(rv))
        elif isinstance(rv, (list, tuple)) and rv and isinstance(rv[0], (int, float)):
            r_vals.append(float(rv[0]))
    if not r_vals:
        r_vals = [0.0]

    min_x = min(p[0] for p in pts)
    max_x = max(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    max_y = max(p[1] for p in pts)
    corners = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]

    out_pts = []
    for ax, ay in [(float(v[0]), float(v[1])) for v in a_vals[:3]]:
        for px, py in [(float(v[0]), float(v[1])) for v in p_vals[:4]]:
            for sx, sy in [(float(v[0]) / 100.0, float(v[1]) / 100.0) for v in s_vals[:4]]:
                for deg in r_vals[:4]:
                    rad = math.radians(deg)
                    cos_r = math.cos(rad)
                    sin_r = math.sin(rad)
                    for x, y in corners:
                        dx = (x - ax) * sx
                        dy = (y - ay) * sy
                        rx = dx * cos_r - dy * sin_r + px
                        ry = dx * sin_r + dy * cos_r + py
                        out_pts.append((rx, ry))
    return out_pts


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    by_ind = {}
    for lyr in layers:
        if isinstance(lyr, dict) and isinstance(lyr.get("ind"), int):
            by_ind[lyr["ind"]] = lyr

    all_world_pts = []
    for lyr in layers:
        if not isinstance(lyr, dict):
            continue
        pts = _layer_local_points(lyr)
        if not pts:
            continue
        curr = lyr
        visited = set()
        while curr is not None:
            pts = _apply_layer_transform_samples(curr, pts)
            p_ind = curr.get("parent")
            if isinstance(p_ind, int) and p_ind in by_ind and p_ind not in visited:
                visited.add(p_ind)
                curr = by_ind[p_ind]
            else:
                curr = None
        all_world_pts.extend(pts)

    if not all_world_pts:
        return None
    min_x = min(p[0] for p in all_world_pts)
    max_x = max(p[0] for p in all_world_pts)
    min_y = min(p[1] for p in all_world_pts)
    max_y = max(p[1] for p in all_world_pts)
    if (max_x - min_x) < 1.0 or (max_y - min_y) < 1.0:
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
        bx0, by0, bx1, by1 = bounds
        bw = bx1 - bx0
        bh = by1 - by0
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


def generate_tgs(src_type, src_data, effect_id):
    if src_type == "lottie":
        return wrap_lottie_with_effect(src_data, effect_id)

    if src_type == "gif_frames":
        frames, total_frames = src_data
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    im = remove_solid_bg_if_opaque(src_data)
    target_max = 512.0 if effect_id == "none" else 488.0
    total_frames = 60 if effect_id == "none" else 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)

    presets = [
        (360, 20, 0.28, 1),
        (290, 16, 0.34, 1),
        (230, 14, 0.40, 0),
        (180, 12, 0.48, 0),
        (140, 10, 0.56, 0),
    ]

    best_tgs = None
    for grid_sz, max_c, eps, r_dig in presets:
        shapes = vectorize_pil_image(
            im,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            fixed_box=None,
            smooth_iters=10,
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
            "ddd": 0, "ind": 1, "ty": 4, "nm": "sticker_layer", "sr": 1,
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
