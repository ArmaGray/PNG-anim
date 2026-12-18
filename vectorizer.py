import io
import json
import gzip
import math
import zipfile
import tempfile
import os
from collections import deque
from PIL import Image, ImageFilter

try:
    import imageio.v3 as iio
    HAS_IMAGEIO = True
except Exception:
    HAS_IMAGEIO = False

try:
    import cairosvg
    HAS_CAIROSVG = True
except Exception:
    HAS_CAIROSVG = False

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    if not HAS_CAIROSVG:
        raise RuntimeError("Для конвертации SVG добавьте cairosvg в requirements.txt")
    return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)


def _decode_video_frames(raw_bytes):
    if not HAS_IMAGEIO:
        raise RuntimeError("Для видеостикеров добавьте imageio и imageio-ffmpeg в requirements.txt")
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    try:
        meta = {}
        try:
            meta = iio.immeta(tmp_path, plugin="pyav")
        except Exception:
            try:
                meta = iio.immeta(tmp_path)
            except Exception:
                meta = {}
        fps = float(meta.get("fps") or 30.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 30.0
        step_ms = 1000.0 / fps
        raw_frames = iio.imread(tmp_path, plugin="pyav")
        pil_frames = []
        for arr in raw_frames[:120]:
            im = Image.fromarray(arr).convert("RGBA")
            pil_frames.append((im, step_ms))
        return pil_frames
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def extract_animation_frames(raw_bytes, is_video=False):
    raw_frames = []
    if is_video:
        raw_frames = _decode_video_frames(raw_bytes)
    else:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            n_frames = getattr(im, "n_frames", 1)
            for idx in range(min(n_frames, 120)):
                im.seek(idx)
                dur = float(im.info.get("duration", 40) or 40)
                if dur < 16:
                    dur = 40.0
                raw_frames.append((im.convert("RGBA"), dur))
        except Exception:
            raw_frames = _decode_video_frames(raw_bytes)

    if not raw_frames:
        raise ValueError("Не удалось извлечь кадры из анимации")

    total_ms = sum(d for _, d in raw_frames)
    if total_ms <= 0:
        total_ms = len(raw_frames) * 40.0
    total_ms = min(total_ms, 3000.0)
    total_frames = max(12, min(180, int(round(total_ms * 60.0 / 1000.0))))
    return raw_frames, total_frames


def remove_solid_bg_if_opaque(im_rgba):
    w, h = im_rgba.size
    px = list(im_rgba.getdata())
    n = w * h
    transparent_cnt = sum(1 for p in px if p[3] < 30)
    if transparent_cnt > n * 0.18:
        return im_rgba

    border_idx = []
    for x in range(w):
        border_idx.append(x)
        border_idx.append((h - 1) * w + x)
    for y in range(1, h - 1):
        border_idx.append(y * w)
        border_idx.append(y * w + (w - 1))

    opaque_border = [px[i][:3] for i in border_idx if px[i][3] >= 180]
    if len(opaque_border) < len(border_idx) * 0.65:
        return im_rgba

    bins = {}
    for r, g, b in opaque_border:
        key = (r // 12, g // 12, b // 12)
        bins[key] = bins.get(key, 0) + 1
    dom_key, dom_cnt = max(bins.items(), key=lambda kv: kv[1])
    if dom_cnt < len(opaque_border) * 0.55:
        return im_rgba

    bg_r, bg_g, bg_b = dom_key[0] * 12 + 6, dom_key[1] * 12 + 6, dom_key[2] * 12 + 6

    def is_bg(idx):
        r, g, b, a = px[idx]
        if a < 180:
            return True
        dr, dg, db = r - bg_r, g - bg_g, b - bg_b
        return (dr * dr + dg * dg + db * db) <= 1350

    visited = bytearray(n)
    q = deque()
    for idx in border_idx:
        if not visited[idx] and is_bg(idx):
            visited[idx] = 1
            q.append(idx)

    while q:
        cur = q.popleft()
        cx, cy = cur % w, cur // w
        if cx > 0 and not visited[cur - 1] and is_bg(cur - 1):
            visited[cur - 1] = 1
            q.append(cur - 1)
        if cx + 1 < w and not visited[cur + 1] and is_bg(cur + 1):
            visited[cur + 1] = 1
            q.append(cur + 1)
        if cy > 0 and not visited[cur - w] and is_bg(cur - w):
            visited[cur - w] = 1
            q.append(cur - w)
        if cy + 1 < h and not visited[cur + w] and is_bg(cur + w):
            visited[cur + w] = 1
            q.append(cur + w)

    if sum(visited) < n * 0.04:
        return im_rgba

    new_px = []
    for i, p in enumerate(px):
        if visited[i]:
            new_px.append((0, 0, 0, 0))
        else:
            new_px.append(p)
    out = Image.new("RGBA", (w, h))
    out.putdata(new_px)
    return out


def _rgb_sat_lum(r, g, b):
    mx = max(r, g, b)
    mn = min(r, g, b)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = (mx - mn) / float(mx) if mx > 0 else 0.0
    return sat, lum


def extract_clean_palette(im_list, max_colors=15, dist_sq_thresh=420):
    sample_pixels = []
    for im in im_list:
        small = im.resize((96, 96), Image.Resampling.BILINEAR)
        for r, g, b, a in small.getdata():
            if a >= 210:
                sample_pixels.append((r, g, b))

    if not sample_pixels:
        return [(32, 32, 36)]

    side = int(math.ceil(math.sqrt(len(sample_pixels))))
    padded = sample_pixels + [sample_pixels[-1]] * (side * side - len(sample_pixels))
    sheet = Image.new("RGB", (side, side))
    sheet.putdata(padded)
    q_img = sheet.quantize(colors=56, method=Image.Quantize.MEDIANCUT)
    raw_pal = q_img.getpalette() or []
    hist = q_img.histogram()

    clusters = []
    for idx in range(56):
        cnt = hist[idx] if idx < len(hist) else 0
        if cnt > 0 and idx * 3 + 2 < len(raw_pal):
            r, g, b = raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2]
            clusters.append([cnt, r, g, b])

    clusters.sort(key=lambda x: x[0], reverse=True)

    dark_clusters = []
    white_clusters = []
    vivid_clusters = []
    normal_clusters = []

    for cnt, r, g, b in clusters:
        sat, lum = _rgb_sat_lum(r, g, b)
        if lum < 105:
            dark_clusters.append([cnt, r, g, b])
        elif lum >= 224 and sat < 0.16:
            white_clusters.append([cnt, r, g, b])
        elif sat >= 0.42 and lum >= 65:
            vivid_clusters.append([cnt, r, g, b])
        else:
            normal_clusters.append([cnt, r, g, b])

    palette = []

    def try_add(r, g, b, thresh):
        for pr, pg, pb in palette:
            dr, dg, db = r - pr, g - pg, b - pb
            if dr * dr + dg * dg + db * db < thresh:
                return False
        palette.append((int(r), int(g), int(b)))
        return True

    if dark_clusters:
        tot_d = sum(c[0] for c in dark_clusters)
        dr = sum(c[0] * c[1] for c in dark_clusters) / tot_d
        dg = sum(c[0] * c[2] for c in dark_clusters) / tot_d
        db = sum(c[0] * c[3] for c in dark_clusters) / tot_d
        if dr < 55 and dg < 55 and db < 55:
            avg_d = int((dr + dg + db) / 3)
            palette.append((avg_d, avg_d, min(255, avg_d + 2)))
        else:
            palette.append((int(dr), int(dg), int(db)))

    if white_clusters:
        palette.append((255, 255, 255))

    for cnt, r, g, b in vivid_clusters:
        if len(palette) >= max_colors:
            break
        try_add(r, g, b, max(280, dist_sq_thresh * 0.75))

    for cnt, r, g, b in normal_clusters:
        if len(palette) >= max_colors:
            break
        try_add(r, g, b, dist_sq_thresh)

    if not palette:
        palette.append((32, 32, 36))
    return palette[:max_colors]


def clean_grid_majority(grid, w, h, protected_indices, passes=1):
    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        for y in range(1, h - 1):
            row_prev = grid[y - 1]
            row_curr = grid[y]
            row_next = grid[y + 1]
            out_row = new_grid[y]
            for x in range(1, w - 1):
                c = row_curr[x]
                if c < 0 or c in protected_indices:
                    continue
                nbs = (
                    row_prev[x - 1], row_prev[x], row_prev[x + 1],
                    row_curr[x - 1],                row_curr[x + 1],
                    row_next[x - 1], row_next[x], row_next[x + 1],
                )
                same = 0
                counts = {}
                for nb in nbs:
                    if nb == c:
                        same += 1
                    elif nb >= 0:
                        counts[nb] = counts.get(nb, 0) + 1
                if same <= 1 and counts:
                    best_c, best_w = max(counts.items(), key=lambda kv: kv[1])
                    if best_w >= 5:
                        out_row[x] = best_c
        grid = new_grid
    return grid


def clean_outer_fringe_colors(grid, w, h, dark_indices, passes=1):
    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                c = grid[y][x]
                if c < 0 or c in dark_indices:
                    continue
                has_bg = (
                    grid[y - 1][x] < 0 or grid[y + 1][x] < 0 or
                    grid[y][x - 1] < 0 or grid[y][x + 1] < 0
                )
                if not has_bg:
                    continue
                same_8 = 0
                interior_counts = {}
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = grid[y + dy][x + dx]
                        if nb == c:
                            same_8 += 1
                        elif nb >= 0 and nb not in dark_indices:
                            interior_counts[nb] = interior_counts.get(nb, 0) + 1
                if same_8 <= 2 and interior_counts:
                    best_c, best_cnt = max(interior_counts.items(), key=lambda kv: kv[1])
                    if best_cnt >= 3:
                        new_grid[y][x] = best_c
        grid = new_grid
    return grid


def extract_components_4(mask, w, h, min_area=3):
    visited = [bytearray(w) for _ in range(h)]
    components = []
    for sy in range(h):
        row_m = mask[sy]
        row_v = visited[sy]
        for sx in range(w):
            if row_m[sx] and not row_v[sx]:
                comp = []
                q = deque([(sx, sy)])
                row_v[sx] = 1
                while q:
                    cx, cy = q.popleft()
                    comp.append((cx, cy))
                    if cx > 0 and mask[cy][cx - 1] and not visited[cy][cx - 1]:
                        visited[cy][cx - 1] = 1
                        q.append((cx - 1, cy))
                    if cx + 1 < w and mask[cy][cx + 1] and not visited[cy][cx + 1]:
                        visited[cy][cx + 1] = 1
                        q.append((cx + 1, cy))
                    if cy > 0 and mask[cy - 1][cx] and not visited[cy - 1][cx]:
                        visited[cy - 1][cx] = 1
                        q.append((cx, cy - 1))
                    if cy + 1 < h and mask[cy + 1][cx] and not visited[cy + 1][cx]:
                        visited[cy + 1][cx] = 1
                        q.append((cx, cy + 1))
                if len(comp) >= min_area:
                    components.append(comp)
    return components


def dilate_mask_4(mask, w, h, allowed_mask):
    out = [row[:] for row in mask]
    for y in range(1, h - 1):
        row_m = mask[y]
        row_a = allowed_mask[y]
        row_o = out[y]
        for x in range(1, w - 1):
            if not row_m[x] and row_a[x]:
                if mask[y - 1][x] or mask[y + 1][x] or row_m[x - 1] or row_m[x + 1]:
                    row_o[x] = 1
    return out


def trace_component_boundary(comp_pixels):
    pix_set = set(comp_pixels)
    edges = {}
    for x, y in comp_pixels:
        if (x, y - 1) not in pix_set:
            edges.setdefault((x, y), []).append((x + 1, y))
        if (x + 1, y) not in pix_set:
            edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
        if (x, y + 1) not in pix_set:
            edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
        if (x - 1, y) not in pix_set:
            edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = min(edges.keys())
        loop = [start]
        curr = start
        prev_dx, prev_dy = 1, 0
        guard = 0
        while guard < 20000:
            guard += 1
            nxt_list = edges.get(curr)
            if not nxt_list:
                break
            if len(nxt_list) == 1:
                nxt = nxt_list.pop()
                del edges[curr]
            else:
                best_i = 0
                best_score = -999
                for idx_n, cand in enumerate(nxt_list):
                    dx, dy = cand[0] - curr[0], cand[1] - curr[1]
                    cross = prev_dx * dy - prev_dy * dx
                    dot = prev_dx * dx + prev_dy * dy
                    score = (2 if cross > 0 else (1 if dot > 0 else 0))
                    if score > best_score:
                        best_score = score
                        best_i = idx_n
                nxt = nxt_list.pop(best_i)
                if not nxt_list:
                    del edges[curr]
            prev_dx, prev_dy = nxt[0] - curr[0], nxt[1] - curr[1]
            if nxt == start:
                break
            loop.append(nxt)
            curr = nxt
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def smooth_diagonal_stairs(pts, iterations=7):
    n = len(pts)
    if n < 5:
        return pts
    curr = [(float(p[0]), float(p[1])) for p in pts]
    for _ in range(iterations):
        m = len(curr)
        nxt = []
        for i in range(m):
            p_prev = curr[(i - 1) % m]
            p_curr = curr[i]
            p_next = curr[(i + 1) % m]
            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.25:
                    nxt.append(p_curr)
                    continue
            nxt.append((
                0.20 * p_prev[0] + 0.60 * p_curr[0] + 0.20 * p_next[0],
                0.20 * p_prev[1] + 0.60 * p_curr[1] + 0.20 * p_next[1],
            ))
        curr = nxt
    return curr


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 4 or epsilon <= 0:
        return pts
    keep = bytearray(n)
    keep[0] = 1
    keep[-1] = 1
    stack = [(0, n - 1)]
    eps_sq = epsilon * epsilon
    while stack:
        s_idx, e_idx = stack.pop()
        if e_idx <= s_idx + 1:
            continue
        ax, ay = pts[s_idx]
        bx, by = pts[e_idx]
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        far_idx = -1
        for i in range(s_idx + 1, e_idx):
            px, py = pts[i]
            if len_sq == 0:
                d_sq = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / len_sq
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                proj_x = ax + t * dx
                proj_y = ay + t * dy
                d_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d_sq > max_d_sq:
                max_d_sq = d_sq
                far_idx = i
        if max_d_sq > eps_sq and far_idx != -1:
            keep[far_idx] = 1
            stack.append((s_idx, far_idx))
            stack.append((far_idx, e_idx))
    return [pts[i] for i in range(n) if keep[i]]


def _fit_bezier_tangents(verts, round_digits=1, tension=0.22):
    m = len(verts)
    in_t = [[0.0, 0.0] for _ in range(m)]
    out_t = [[0.0, 0.0] for _ in range(m)]
    if m < 4:
        return in_t, out_t
    for i in range(m):
        p_prev = verts[(i - 1) % m]
        p_curr = verts[i]
        p_next = verts[(i + 1) % m]
        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if cos_a < -0.20:
            continue
        tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        tl = math.hypot(tx, ty)
        if tl < 1e-4:
            continue
        ux, uy = tx / tl, ty / tl
        h_in = min(l1 * tension, 18.0)
        h_out = min(l2 * tension, 18.0)
        in_t[i] = [round(-ux * h_in, round_digits), round(-uy * h_in, round_digits)]
        out_t[i] = [round(ux * h_out, round_digits), round(uy * h_out, round_digits)]
    return in_t, out_t


def _build_lottie_shape_group(loops, rgb, scale, off_x, off_y, smooth_iters, epsilon, round_digits, name="shape"):
    items = []
    for loop in loops:
        sm = smooth_diagonal_stairs(loop, iterations=smooth_iters)
        simp = rdp_simplify(sm, epsilon=epsilon)
        if len(simp) < 3:
            continue
        verts = []
        for vx, vy in simp:
            cx = round(off_x + vx * scale, round_digits)
            cy = round(off_y + vy * scale, round_digits)
            if not verts or verts[-1] != [cx, cy]:
                verts.append([cx, cy])
        if len(verts) > 2 and verts[0] == verts[-1]:
            verts.pop()
        if len(verts) < 3:
            continue
        in_t, out_t = _fit_bezier_tangents(verts, round_digits=round_digits)
        items.append({
            "ty": "sh",
            "closed": True,
            "ks": {
                "a": 0,
                "k": {
                    "i": in_t,
                    "o": out_t,
                    "v": verts,
                    "c": True,
                }
            }
        })
    if not items:
        return None
    r, g, b = rgb
    items.append({
        "ty": "fl",
        "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
        "o": {"a": 0, "k": 100},
        "r": 1,
        "nm": "Fill"
    })
    items.append({
        "ty": "tr",
        "p": {"a": 0, "k": [0, 0]},
        "a": {"a": 0, "k": [0, 0]},
        "s": {"a": 0, "k": [100, 100]},
        "r": {"a": 0, "k": 0},
        "o": {"a": 0, "k": 100}
    })
    return {"ty": "gr", "it": items, "nm": name}


def vectorize_pil_image(
    im_rgba,
    target_box=512.0,
    grid_size=210,
    max_colors=14,
    epsilon=0.32,
    round_digits=1,
    shared_palette=None,
    smooth_iters=7,
):
    im_clean = remove_solid_bg_if_opaque(im_rgba)
    bbox = im_clean.getbbox()
    if not bbox:
        return []
    cropped = im_clean.crop(bbox)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    if cw >= ch:
        gw = grid_size
        gh = max(12, int(round(grid_size * ch / float(cw))))
    else:
        gh = grid_size
        gw = max(12, int(round(grid_size * cw / float(ch))))

    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    palette = shared_palette if shared_palette else extract_clean_palette([small], max_colors=max_colors)

    dark_indices = {i for i, (r, g, b) in enumerate(palette) if _rgb_sat_lum(r, g, b)[1] < 105}
    darkest_idx = None
    if dark_indices:
        darkest_idx = min(dark_indices, key=lambda idx: _rgb_sat_lum(*palette[idx])[1])

    rgb_cache = {}

    def nearest_pal(r, g, b):
        key = (r >> 2, g >> 2, b >> 2)
        res = rgb_cache.get(key)
        if res is not None:
            return res
        best_i = 0
        best_d = 10 ** 9
        for i, (pr, pg, pb) in enumerate(palette):
            dr, dg, db = r - pr, g - pg, b - pb
            d = dr * dr + dg * dg + db * db
            if d < best_d:
                best_d = d
                best_i = i
        rgb_cache[key] = best_i
        return best_i

    px = list(small.getdata())
    grid = [[-1] * gw for _ in range(gh)]
    all_fg_mask = [bytearray(gw) for _ in range(gh)]
    fg_count = 0

    for y in range(gh):
        row_off = y * gw
        g_row = grid[y]
        fg_row = all_fg_mask[y]
        for x in range(gw):
            r, g, b, a = px[row_off + x]
            if a >= 180:
                c_idx = nearest_pal(r, g, b)
                g_row[x] = c_idx
                fg_row[x] = 1
                fg_count += 1

    if fg_count == 0:
        return []

    grid = clean_grid_majority(grid, gw, gh, protected_indices=dark_indices, passes=1)
    grid = clean_outer_fringe_colors(grid, gw, gh, dark_indices=dark_indices, passes=1)

    scale = min(target_box / float(gw), target_box / float(gh))
    off_x = (512.0 - gw * scale) / 2.0
    off_y = (512.0 - gh * scale) / 2.0

    shapes = []

    if darkest_idx is not None:
        base_comps = extract_components_4(all_fg_mask, gw, gh, min_area=4)
        base_loops = []
        for comp in base_comps:
            base_loops.extend(trace_component_boundary(comp))
        base_grp = _build_lottie_shape_group(
            base_loops,
            palette[darkest_idx],
            scale,
            off_x,
            off_y,
            smooth_iters=smooth_iters,
            epsilon=epsilon,
            round_digits=round_digits,
            name="base_outline",
        )
        if base_grp:
            shapes.append(base_grp)

    color_areas = {}
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c >= 0:
                color_areas[c] = color_areas.get(c, 0) + 1

    non_dark_colors = [c for c in color_areas if c not in dark_indices]
    non_dark_colors.sort(key=lambda c: color_areas[c], reverse=True)

    non_dark_allowed = [bytearray(gw) for _ in range(gh)]
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c >= 0 and c not in dark_indices:
                non_dark_allowed[y][x] = 1

    for c_idx in non_dark_colors:
        mask = [bytearray(gw) for _ in range(gh)]
        for y in range(gh):
            for x in range(gw):
                if grid[y][x] == c_idx:
                    mask[y][x] = 1
        if color_areas[c_idx] >= 45:
            mask = dilate_mask_4(mask, gw, gh, non_dark_allowed)
        comps = extract_components_4(mask, gw, gh, min_area=3)
        loops = []
        for comp in comps:
            loops.extend(trace_component_boundary(comp))
        grp = _build_lottie_shape_group(
            loops,
            palette[c_idx],
            scale,
            off_x,
            off_y,
            smooth_iters=smooth_iters,
            epsilon=epsilon,
            round_digits=round_digits,
            name=f"color_{c_idx}",
        )
        if grp:
            shapes.append(grp)

    for c_idx in sorted(dark_indices, key=lambda c: color_areas.get(c, 0), reverse=True):
        if color_areas.get(c_idx, 0) == 0:
            continue
        mask = [bytearray(gw) for _ in range(gh)]
        for y in range(gh):
            for x in range(gw):
                if grid[y][x] == c_idx:
                    mask[y][x] = 1
        comps = extract_components_4(mask, gw, gh, min_area=2)
        loops = []
        for comp in comps:
            loops.extend(trace_component_boundary(comp))
        grp = _build_lottie_shape_group(
            loops,
            palette[c_idx],
            scale,
            off_x,
            off_y,
            smooth_iters=max(4, smooth_iters - 1),
            epsilon=epsilon,
            round_digits=round_digits,
            name=f"dark_{c_idx}",
        )
        if grp:
            shapes.append(grp)

    return shapes


def build_static_tgs(im_rgba, effect_id="none"):
    target_box = 512.0 if effect_id == "none" else 488.0
    presets = [
        (250, 16, 0.28, 1, 8),
        (215, 14, 0.34, 1, 7),
        (180, 12, 0.42, 0, 6),
        (145, 10, 0.50, 0, 5),
    ]
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=120)
    last_bytes = b""
    for g_size, m_col, eps, r_dig, sm_it in presets:
        shapes = vectorize_pil_image(
            im_rgba,
            target_box=target_box,
            grid_size=g_size,
            max_colors=m_col,
            epsilon=eps,
            round_digits=r_dig,
            smooth_iters=sm_it,
        )
        lottie = {
            "v": "5.5.2",
            "fr": 60,
            "ip": 0,
            "op": 120,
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
                    "nm": "Character",
                    "sr": 1,
                    "ks": {
                        "o": {"a": 1, "k": op_kf},
                        "r": {"a": 1, "k": rot_kf},
                        "p": {"a": 1, "k": pos_kf},
                        "a": {"a": 0, "k": [256, 256, 0]},
                        "s": {"a": 1, "k": scale_kf},
                    },
                    "ao": 0,
                    "shapes": shapes,
                    "ip": 0,
                    "op": 120,
                    "st": 0,
                    "bm": 0,
                }
            ],
        }
        raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(raw_json, compresslevel=9)
        last_bytes = gz
        if len(gz) <= 62 * 1024:
            return gz
    return last_bytes


def build_animated_gif_tgs(raw_frames, total_frames, effect_id="none"):
    target_box = 512.0 if effect_id == "none" else 488.0
    cleaned_src = [remove_solid_bg_if_opaque(im) for im, _ in raw_frames]
    n_src = len(cleaned_src)

    presets = [
        (14, 210, 14, 0.34, 1, 7),
        (12, 185, 13, 0.38, 1, 6),
        (11, 165, 12, 0.44, 0, 6),
        (10, 150, 11, 0.50, 0, 5),
        (8, 132, 10, 0.56, 0, 5),
        (7, 116, 9, 0.62, 0, 4),
    ]

    last_bytes = b""
    for max_f, g_size, m_col, eps, r_dig, sm_it in presets:
        n_f = min(n_src, max_f)
        if n_f <= 1:
            return build_static_tgs(cleaned_src[0], effect_id=effect_id)

        indices = [min(n_src - 1, int((i + 0.5) * n_src / n_f)) for i in range(n_f)]
        sampled = [cleaned_src[idx] for idx in indices]
        shared_pal = extract_clean_palette(sampled[::max(1, len(sampled) // 5)], max_colors=m_col)

        ticks_per_frame = max(2, int(round(total_frames / float(n_f))))
        aligned_total = ticks_per_frame * n_f
        if aligned_total > 180:
            ticks_per_frame = max(2, 180 // n_f)
            aligned_total = ticks_per_frame * n_f

        pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=aligned_total)

        layers = [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 3,
                "nm": "anim_controller",
                "sr": 1,
                "ks": {
                    "o": {"a": 1, "k": op_kf},
                    "r": {"a": 1, "k": rot_kf},
                    "p": {"a": 1, "k": pos_kf},
                    "a": {"a": 0, "k": [256, 256, 0]},
                    "s": {"a": 1, "k": scale_kf},
                },
                "ao": 0,
                "ip": 0,
                "op": aligned_total,
                "st": 0,
                "bm": 0,
            }
        ]

        for f_idx, frame_im in enumerate(sampled):
            shapes = vectorize_pil_image(
                frame_im,
                target_box=target_box,
                grid_size=g_size,
                max_colors=m_col,
                epsilon=eps,
                round_digits=r_dig,
                shared_palette=shared_pal,
                smooth_iters=sm_it,
            )
            ip_f = f_idx * ticks_per_frame
            op_f = aligned_total if f_idx == n_f - 1 else (f_idx + 1) * ticks_per_frame
            layers.append({
                "ddd": 0,
                "ind": f_idx + 2,
                "parent": 1,
                "ty": 4,
                "nm": f"frame_{f_idx}",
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
                "st": 0,
                "bm": 0,
            })

        lottie = {
            "v": "5.5.2",
            "fr": 60,
            "ip": 0,
            "op": aligned_total,
            "w": 512,
            "h": 512,
            "nm": "AnimatedSticker",
            "ddd": 0,
            "assets": [],
            "layers": layers,
        }
        raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(raw_json, compresslevel=9)
        last_bytes = gz
        if len(gz) <= 62 * 1024:
            return gz
    return last_bytes


def _extract_static_val(prop, default):
    if not isinstance(prop, dict):
        return default
    k = prop.get("k")
    if prop.get("a", 0) == 0:
        return k if k is not None else default
    if isinstance(k, list) and k:
        first = k[0]
        if isinstance(first, dict) and "s" in first:
            return first["s"]
    return default


def _extract_all_keyframe_vals(prop, default):
    if not isinstance(prop, dict):
        return [default]
    k = prop.get("k")
    if prop.get("a", 0) == 0:
        return [k if k is not None else default]
    vals = []
    if isinstance(k, list):
        for kf in k:
            if isinstance(kf, dict):
                if "s" in kf:
                    vals.append(kf["s"])
                if "e" in kf:
                    vals.append(kf["e"])
    return vals if vals else [default]


def _transform_pt(x, y, ks):
    ax_v = _extract_static_val(ks.get("a"), [0.0, 0.0])
    px_v = _extract_static_val(ks.get("p"), [0.0, 0.0])
    sx_v = _extract_static_val(ks.get("s"), [100.0, 100.0])
    rot_v = _extract_static_val(ks.get("r"), 0.0)

    ax = float(ax_v[0]) if isinstance(ax_v, (list, tuple)) and len(ax_v) > 0 else 0.0
    ay = float(ax_v[1]) if isinstance(ax_v, (list, tuple)) and len(ax_v) > 1 else 0.0
    px = float(px_v[0]) if isinstance(px_v, (list, tuple)) and len(px_v) > 0 else 0.0
    py = float(px_v[1]) if isinstance(px_v, (list, tuple)) and len(px_v) > 1 else 0.0
    sx = (float(sx_v[0]) if isinstance(sx_v, (list, tuple)) and len(sx_v) > 0 else 100.0) / 100.0
    sy = (float(sx_v[1]) if isinstance(sx_v, (list, tuple)) and len(sx_v) > 1 else 100.0) / 100.0
    rot = float(rot_v[0]) if isinstance(rot_v, (list, tuple)) and len(rot_v) > 0 else float(rot_v or 0.0)

    lx = (x - ax) * sx
    ly = (y - ay) * sy
    if abs(rot) > 1e-4:
        rad = math.radians(rot)
        c, s = math.cos(rad), math.sin(rad)
        rx = lx * c - ly * s
        ry = lx * s + ly * c
        lx, ly = rx, ry
    return lx + px, ly + py


def _collect_lottie_bounds(lottie_obj):
    layers = lottie_obj.get("layers", [])
    layer_map = {ly.get("ind"): ly for ly in layers if isinstance(ly, dict) and "ind" in ly}
    pts = []

    def walk_items(items, parent_chain):
        if not isinstance(items, list):
            return
        local_tr = None
        for it in items:
            if isinstance(it, dict) and it.get("ty") == "tr":
                local_tr = it
                break
        chain = ([local_tr] if local_tr else []) + parent_chain

        for it in items:
            if not isinstance(it, dict):
                continue
            ty = it.get("ty")
            if ty == "gr":
                walk_items(it.get("it", []), chain)
            elif ty == "sh":
                for shape_val in _extract_all_keyframe_vals(it.get("ks"), {}):
                    if isinstance(shape_val, dict):
                        verts = shape_val.get("v", [])
                        for v in verts:
                            if isinstance(v, (list, tuple)) and len(v) >= 2:
                                x, y = float(v[0]), float(v[1])
                                for tr in chain:
                                    x, y = _transform_pt(x, y, tr)
                                pts.append((x, y))
            elif ty in ("rc", "el"):
                p_vals = _extract_all_keyframe_vals(it.get("p"), [0.0, 0.0])
                s_vals = _extract_all_keyframe_vals(it.get("s"), [0.0, 0.0])
                for pv in p_vals:
                    for sv in s_vals:
                        if isinstance(pv, (list, tuple)) and isinstance(sv, (list, tuple)) and len(pv) >= 2 and len(sv) >= 2:
                            cx, cy = float(pv[0]), float(pv[1])
                            hw, hh = abs(float(sv[0])) / 2.0, abs(float(sv[1])) / 2.0
                            for bx, by in ((cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)):
                                x, y = bx, by
                                for tr in chain:
                                    x, y = _transform_pt(x, y, tr)
                                pts.append((x, y))

    for ly in layers:
        if not isinstance(ly, dict) or ly.get("ty") != 4:
            continue
        chain = []
        curr = ly
        guard = 0
        while curr and guard < 15:
            guard += 1
            ks = curr.get("ks")
            if isinstance(ks, dict):
                chain.append(ks)
            pid = curr.get("parent")
            curr = layer_map.get(pid) if pid is not None else None
        walk_items(ly.get("shapes", []), chain)

    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 2.0 or max_y - min_y < 2.0:
        return None
    return min_x, min_y, max_x, max_y


def wrap_lottie_with_effect(raw_bytes, effect_id="none"):
    try:
        data_bytes = gzip.decompress(raw_bytes)
    except Exception:
        data_bytes = raw_bytes
    lottie = json.loads(data_bytes.decode("utf-8"))

    orig_w = float(lottie.get("w") or 512.0)
    orig_h = float(lottie.get("h") or 512.0)
    fr = float(lottie.get("fr") or 60.0)
    ip = float(lottie.get("ip") or 0.0)
    op = float(lottie.get("op") or 120.0)
    dur_frames = max(12, min(180, int(round((op - ip) * (60.0 / fr)))))

    lottie["w"] = 512
    lottie["h"] = 512
    lottie["fr"] = 60
    lottie["ip"] = 0
    lottie["op"] = dur_frames

    target_box = 512.0 if effect_id == "none" else 488.0
    bounds = _collect_lottie_bounds(lottie)
    if bounds:
        min_x, min_y, max_x, max_y = bounds
        bw = max_x - min_x
        bh = max_y - min_y
        sc = min(target_box / bw, target_box / bh) * 100.0
        anc_x = (min_x + max_x) / 2.0
        anc_y = (min_y + max_y) / 2.0
    else:
        sc = min(target_box / orig_w, target_box / orig_h) * 100.0
        anc_x = orig_w / 2.0
        anc_y = orig_h / 2.0

    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=dur_frames)
    for kf in scale_kf:
        if "s" in kf:
            kf["s"] = [round(kf["s"][0] * sc / 100.0, 2), round(kf["s"][1] * sc / 100.0, 2)]

    existing_layers = lottie.get("layers", [])
    used_inds = {ly.get("ind") for ly in existing_layers if isinstance(ly, dict) and "ind" in ly}
    ctrl_ind = 9999
    while ctrl_ind in used_inds:
        ctrl_ind += 1

    scale_factor = 60.0 / fr
    for ly in existing_layers:
        if not isinstance(ly, dict):
            continue
        if ly.get("parent") is None:
            ly["parent"] = ctrl_ind
        if "ip" in ly:
            ly["ip"] = int(round(float(ly["ip"]) * scale_factor))
        if "op" in ly:
            ly["op"] = int(round(float(ly["op"]) * scale_factor))
        if "st" in ly:
            ly["st"] = int(round(float(ly["st"]) * scale_factor))

    ctrl_layer = {
        "ddd": 0,
        "ind": ctrl_ind,
        "ty": 3,
        "nm": "MasterController",
        "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [round(anc_x, 2), round(anc_y, 2), 0]},
            "s": {"a": 1, "k": scale_kf},
        },
        "ao": 0,
        "ip": 0,
        "op": dur_frames,
        "st": 0,
        "bm": 0,
    }
    lottie["layers"] = [ctrl_layer] + existing_layers
    raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=9)


def generate_tgs(src_tuple, effect_id="none"):
    if not isinstance(src_tuple, (tuple, list)) or len(src_tuple) < 2:
        raise ValueError("Некорректные данные источника для рендера")

    src_type = src_tuple[0]
    if src_type == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id=effect_id)

    if src_type == "gif_frames":
        payload = src_tuple[1]
        if isinstance(payload, (tuple, list)) and len(payload) == 2 and isinstance(payload[0], list):
            frames, total_frames = payload[0], payload[1]
        else:
            frames = payload
            total_frames = src_tuple[2] if len(src_tuple) >= 3 else 60
        return build_animated_gif_tgs(frames, total_frames, effect_id=effect_id)

    if src_type == "image":
        raw_bytes = src_tuple[1]
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        return build_static_tgs(im, effect_id=effect_id)

    raise ValueError(f"Неизвестный тип источника: {src_type}")
