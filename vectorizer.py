import json
import gzip
import math
import io
import os
import tempfile
from collections import deque
from PIL import Image, ImageFilter, ImageOps

try:
    import cairosvg
except Exception:
    cairosvg = None

try:
    import imageio.v3 as iio
except Exception:
    iio = None

from effects import build_keyframes


def extract_clean_palette(im_rgba, max_colors=15, dist_sq_thresh=380):
    w, h = im_rgba.size
    px = list(im_rgba.getdata())

    opaque_rgbs = []
    dark_rgbs = []
    white_rgbs = []
    vivid_rgbs = []
    pastel_rgbs = []

    for r, g, b, a in px:
        if a < 180:
            continue
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx + 1)

        if lum < 105 and sat < 0.42:
            dark_rgbs.append((r, g, b))
        else:
            opaque_rgbs.append((r, g, b))
            if lum >= 220 and sat < 0.15:
                white_rgbs.append((r, g, b))
            elif sat > 0.42 and lum > 65:
                vivid_rgbs.append((r, g, b))
            elif sat > 0.16 and lum > 110:
                pastel_rgbs.append((r, g, b))

    if not opaque_rgbs and not dark_rgbs:
        return [(0, 0, 0)]

    n_op = len(opaque_rgbs)
    n_dk = len(dark_rgbs)
    total_px = n_op + n_dk

    final_palette = []

    if n_dk > max(3, total_px * 0.002):
        avg_lum = sum(0.299 * r + 0.587 * g + 0.114 * b for r, g, b in dark_rgbs) / n_dk
        c_val = max(14, min(32, int(round(avg_lum * 0.30))))
        final_palette.append((c_val, c_val, min(255, c_val + 2)))

    if len(white_rgbs) > max(3, total_px * 0.003):
        final_palette.append((255, 255, 255))

    def _add_unique(c, thresh):
        for ec in final_palette:
            d = (c[0] - ec[0]) ** 2 + (c[1] - ec[1]) ** 2 + (c[2] - ec[2]) ** 2
            if d < thresh:
                return False
        final_palette.append(c)
        return True

    if len(vivid_rgbs) > max(2, total_px * 0.001):
        side_v = max(1, int(math.ceil(math.sqrt(len(vivid_rgbs)))))
        pad_v = vivid_rgbs + [vivid_rgbs[-1]] * (side_v * side_v - len(vivid_rgbs))
        im_v = Image.new("RGB", (side_v, side_v))
        im_v.putdata(pad_v)
        q_v = im_v.quantize(colors=min(8, max(2, len(vivid_rgbs))), method=Image.Quantize.MEDIANCUT)
        pal_v = q_v.getpalette() or []
        hist_v = q_v.histogram()
        v_clusters = []
        for idx in range(min(8, len(pal_v) // 3)):
            cnt = hist_v[idx] if idx < len(hist_v) else 0
            if cnt > 0:
                v_clusters.append((cnt, (pal_v[idx * 3], pal_v[idx * 3 + 1], pal_v[idx * 3 + 2])))
        v_clusters.sort(key=lambda x: -x[0])
        for _, vc in v_clusters[:5]:
            if len(final_palette) < max_colors:
                _add_unique(vc, 450)

    if len(pastel_rgbs) > max(3, total_px * 0.002):
        side_p = max(1, int(math.ceil(math.sqrt(len(pastel_rgbs)))))
        pad_p = pastel_rgbs + [pastel_rgbs[-1]] * (side_p * side_p - len(pastel_rgbs))
        im_p = Image.new("RGB", (side_p, side_p))
        im_p.putdata(pad_p)
        q_p = im_p.quantize(colors=min(12, max(2, len(pastel_rgbs))), method=Image.Quantize.MEDIANCUT)
        pal_p = q_p.getpalette() or []
        hist_p = q_p.histogram()
        p_clusters = []
        for idx in range(min(12, len(pal_p) // 3)):
            cnt = hist_p[idx] if idx < len(hist_p) else 0
            if cnt > 0:
                p_clusters.append((cnt, (pal_p[idx * 3], pal_p[idx * 3 + 1], pal_p[idx * 3 + 2])))
        p_clusters.sort(key=lambda x: -x[0])
        for _, pc in p_clusters[:6]:
            if len(final_palette) < max_colors:
                _add_unique(pc, 340)

    if n_op > 0:
        side = max(1, int(math.ceil(math.sqrt(n_op))))
        padded = opaque_rgbs + [opaque_rgbs[-1]] * (side * side - n_op)
        im_flat = Image.new("RGB", (side, side))
        im_flat.putdata(padded)

        raw_k = min(56, max(4, n_op))
        q = im_flat.quantize(colors=raw_k, method=Image.Quantize.MEDIANCUT)
        pal_raw = q.getpalette() or []
        hist = q.histogram()

        clusters = []
        for idx in range(min(raw_k, len(pal_raw) // 3)):
            cnt = hist[idx] if idx < len(hist) else 0
            if cnt > 0:
                clusters.append([cnt, pal_raw[idx * 3], pal_raw[idx * 3 + 1], pal_raw[idx * 3 + 2]])

        clusters.sort(key=lambda c: -c[0])
        for cnt, r, g, b in clusters:
            if len(final_palette) >= max_colors:
                break
            _add_unique((r, g, b), dist_sq_thresh)

    if not final_palette:
        final_palette = [(0, 0, 0)]

    return final_palette[:max_colors]


def build_shared_palette(frames, max_colors=15, dist_sq_thresh=380):
    samples = []
    step = max(1, len(frames) // 10)
    for f in frames[::step]:
        small = f.resize((128, 128), Image.Resampling.BILINEAR)
        for r, g, b, a in small.getdata():
            if a >= 180:
                samples.append((r, g, b, a))
    if not samples:
        return [(0, 0, 0)]
    side = max(1, int(math.ceil(math.sqrt(len(samples)))))
    padded = samples + [samples[-1]] * (side * side - len(samples))
    im_comb = Image.new("RGBA", (side, side))
    im_comb.putdata(padded)
    return extract_clean_palette(im_comb, max_colors=max_colors, dist_sq_thresh=dist_sq_thresh)


def clean_outer_fringe_colors(grid, palette, w, h, passes=3):
    dark_set = {
        i for i, (r, g, b) in enumerate(palette)
        if (0.299 * r + 0.587 * g + 0.114 * b) < 105
    }
    white_set = {
        i for i, (r, g, b) in enumerate(palette)
        if (0.299 * r + 0.587 * g + 0.114 * b) >= 220 and (max(r, g, b) - min(r, g, b)) < 35
    }
    if not white_set:
        return grid

    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        changed = False
        for y in range(h):
            row = grid[y]
            for x in range(w):
                c = row[x]
                if c not in white_set:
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
                        if nc == -1:
                            touches_bg = True
                        elif nc == c:
                            same_cnt += 1
                        elif nc not in dark_set and nc not in white_set:
                            neighbor_counts[nc] = neighbor_counts.get(nc, 0) + 1
                if touches_bg and same_cnt <= 5 and neighbor_counts:
                    best_c = max(neighbor_counts.items(), key=lambda kv: kv[1])[0]
                    new_grid[y][x] = best_c
                    changed = True
        grid = new_grid
        if not changed:
            break
    return grid


def clean_grid_majority(grid, w, h, passes=2, protected_indices=None):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        changed = False
        for y in range(1, h - 1):
            row_m1 = grid[y - 1]
            row_0 = grid[y]
            row_p1 = grid[y + 1]
            for x in range(1, w - 1):
                c = row_0[x]
                if c == -1 or c in protected_indices:
                    continue
                n0 = row_m1[x]
                n1 = row_p1[x]
                n2 = row_0[x - 1]
                n3 = row_0[x + 1]
                same = (n0 == c) + (n1 == c) + (n2 == c) + (n3 == c)
                if same <= 1:
                    counts = {}
                    for nb in (n0, n1, n2, n3, row_m1[x - 1], row_m1[x + 1], row_p1[x - 1], row_p1[x + 1]):
                        if nb != -1 and nb != c:
                            counts[nb] = counts.get(nb, 0) + 1
                    if counts:
                        best_c, best_w = max(counts.items(), key=lambda kv: kv[1])
                        if best_w >= 4:
                            new_grid[y][x] = best_c
                            changed = True
        grid = new_grid
        if not changed:
            break
    return grid


def thicken_dark_lines_in_grid(grid, dark_indices, w, h):
    if not dark_indices:
        return grid
    new_grid = [row[:] for row in grid]
    for y in range(1, h - 1):
        row_m1 = grid[y - 1]
        row_0 = grid[y]
        row_p1 = grid[y + 1]
        for x in range(1, w - 1):
            c = row_0[x]
            if c == -1 or c in dark_indices:
                continue
            dark_nb = None
            dark_neighbors = 0
            for nb in (row_m1[x], row_p1[x], row_0[x - 1], row_0[x + 1]):
                if nb in dark_indices:
                    dark_nb = nb
                    dark_neighbors += 1
            if dark_nb is not None and dark_neighbors >= 2:
                new_grid[y][x] = dark_nb
    return new_grid


def dilate_mask_4(mask, allowed_mask, w, h):
    out = [row[:] for row in mask]
    for y in range(h):
        row = mask[y]
        arow = allowed_mask[y]
        orow = out[y]
        for x in range(w):
            if row[x] == 1:
                continue
            if arow[x] == 0:
                continue
            if (x > 0 and row[x - 1] == 1) or (x + 1 < w and row[x + 1] == 1) or (y > 0 and mask[y - 1][x] == 1) or (y + 1 < h and mask[y + 1][x] == 1):
                orow[x] = 1
    return out


def extract_loops_from_mask(mask, w, h):
    edges = {}
    for y in range(h):
        row = mask[y]
        row_up = mask[y - 1] if y > 0 else None
        row_dn = mask[y + 1] if y + 1 < h else None
        for x in range(w):
            if row[x] == 0:
                continue
            if y == 0 or row_up[x] == 0:
                edges.setdefault((x, y), []).append((x + 1, y))
            if x + 1 == w or row[x + 1] == 0:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if y + 1 == h or row_dn[x] == 0:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or row[x - 1] == 0:
                edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        curr = start
        prev_dir = None
        loop = []
        guard = 0
        while guard < 100000:
            guard += 1
            nbrs = edges.get(curr)
            if not nbrs:
                break
            if len(nbrs) == 1:
                nxt = nbrs.pop()
                del edges[curr]
            else:
                best_i = 0
                if prev_dir is not None:
                    best_score = -999
                    for i, cand in enumerate(nbrs):
                        dx = cand[0] - curr[0]
                        dy = cand[1] - curr[1]
                        cross = prev_dir[0] * dy - prev_dir[1] * dx
                        dot = prev_dir[0] * dx + prev_dir[1] * dy
                        score = (2 if cross > 0 else (1 if dot > 0 else 0))
                        if score > best_score:
                            best_score = score
                            best_i = i
                nxt = nbrs.pop(best_i)
                if not nbrs:
                    del edges[curr]
            d = (nxt[0] - curr[0], nxt[1] - curr[1])
            if prev_dir is None or d != prev_dir:
                loop.append(curr)
                prev_dir = d
            curr = nxt
            if curr == start:
                break
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def smooth_diagonal_stairs(pts, iterations=12):
    n = len(pts)
    if n < 4:
        return pts
    curr = [(float(x), float(y)) for x, y in pts]
    for _ in range(iterations):
        nxt = []
        m = len(curr)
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
                if cos_a < -0.74:
                    nxt.append(p_curr)
                    continue

            nx = 0.23 * p_prev[0] + 0.54 * p_curr[0] + 0.23 * p_next[0]
            ny = 0.23 * p_prev[1] + 0.54 * p_curr[1] + 0.23 * p_next[1]
            nxt.append((nx, ny))
        curr = nxt
    return curr


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 3:
        return pts

    def perp_dist(p, a, b):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        if dx == 0 and dy == 0:
            return math.hypot(p[0] - a[0], p[1] - a[1])
        t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))
        proj_x = a[0] + t * dx
        proj_y = a[1] + t * dy
        return math.hypot(p[0] - proj_x, p[1] - proj_y)

    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]

    while stack:
        s_idx, e_idx = stack.pop()
        if e_idx - s_idx <= 1:
            continue
        max_d = -1.0
        idx = s_idx
        a = pts[s_idx]
        b = pts[e_idx]
        for i in range(s_idx + 1, e_idx):
            d = perp_dist(pts[i], a, b)
            if d > max_d:
                max_d = d
                idx = i
        if max_d > epsilon:
            keep[idx] = True
            stack.append((s_idx, idx))
            stack.append((idx, e_idx))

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


def build_smooth_shape_group(loops, rgb, scale, ox, oy, epsilon=0.45, min_area=1.2, smooth_iters=12, round_digits=1):
    path_items = []
    for raw_loop in loops:
        if abs(loop_signed_area(raw_loop)) < min_area:
            continue
        smoothed = smooth_diagonal_stairs(raw_loop, iterations=smooth_iters)
        simp = rdp_simplify(smoothed, epsilon)
        if len(simp) < 3 or abs(loop_signed_area(simp)) < min_area * 0.7:
            continue

        verts = []
        in_tangents = []
        out_tangents = []
        m = len(simp)
        for i in range(m):
            p_prev = simp[(i - 1) % m]
            p_curr = simp[i]
            p_next = simp[(i + 1) % m]

            vx = round(ox + p_curr[0] * scale, round_digits)
            vy = round(oy + p_curr[1] * scale, round_digits)
            if round_digits == 0:
                vx, vy = int(vx), int(vy)
            verts.append([vx, vy])

            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)

            is_corner = False
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.50:
                    is_corner = True

            if is_corner or l1 == 0 or l2 == 0:
                in_tangents.append([0, 0])
                out_tangents.append([0, 0])
            else:
                tx = (p_next[0] - p_prev[0]) * 0.16 * scale
                ty = (p_next[1] - p_prev[1]) * 0.16 * scale
                ix = round(-tx, round_digits)
                iy = round(-ty, round_digits)
                ox_t = round(tx, round_digits)
                oy_t = round(ty, round_digits)
                if round_digits == 0:
                    ix, iy, ox_t, oy_t = int(ix), int(iy), int(ox_t), int(oy_t)
                in_tangents.append([ix, iy])
                out_tangents.append([ox_t, oy_t])

        if len(verts) >= 3:
            path_items.append({
                "ty": "sh",
                "ks": {
                    "a": 0,
                    "k": {
                        "i": in_tangents,
                        "o": out_tangents,
                        "v": verts,
                        "c": True
                    }
                }
            })

    if not path_items:
        return None

    r, g, b = rgb
    path_items.append({
        "ty": "fl",
        "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
        "o": {"a": 0, "k": 100},
        "r": 1
    })
    path_items.append({
        "ty": "tr",
        "p": {"a": 0, "k": [0, 0]},
        "a": {"a": 0, "k": [0, 0]},
        "s": {"a": 0, "k": [100, 100]},
        "r": {"a": 0, "k": 0},
        "o": {"a": 0, "k": 100}
    })
    return {"ty": "gr", "it": path_items}


def vectorize_pil_image(im_rgba, grid_size=440, max_colors=24, epsilon=0.45, target_max=512.0, fixed_box=None, smooth_iters=12, passes=2, shared_palette=None, round_digits=1, thicken_dark=False):
    bbox = fixed_box if fixed_box is not None else im_rgba.getbbox()
    if not bbox:
        return []
    im_crop = im_rgba.crop(bbox)
    cw, ch = im_crop.size
    if cw <= 0 or ch <= 0:
        return []

    if cw >= ch:
        gw = grid_size
        gh = max(12, int(round(grid_size * (ch / float(cw)))))
    else:
        gh = grid_size
        gw = max(12, int(round(grid_size * (cw / float(ch)))))

    im_small = im_crop.resize((gw, gh), Image.Resampling.BILINEAR)
    palette = shared_palette if shared_palette is not None else extract_clean_palette(im_small, max_colors=max_colors)
    num_pal = len(palette)

    dark_pal_indices = {
        i for i, (r, g, b) in enumerate(palette)
        if (0.299 * r + 0.587 * g + 0.114 * b) < 105
    }

    px = list(im_small.getdata())
    grid = [[-1] * gw for _ in range(gh)]
    color_counts = [0] * num_pal

    for idx_p, (r, g, b, a) in enumerate(px):
        if a < 180:
            continue
        best_i = 0
        best_d = 10 ** 9
        for i, (pr, pg, pb) in enumerate(palette):
            d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if d < best_d:
                best_d = d
                best_i = i
        y = idx_p // gw
        x = idx_p % gw
        grid[y][x] = best_i
        color_counts[best_i] += 1

    grid = clean_outer_fringe_colors(grid, palette, gw, gh, passes=3)
    grid = clean_grid_majority(grid, gw, gh, passes=passes, protected_indices=dark_pal_indices)
    if thicken_dark and dark_pal_indices:
        grid = thicken_dark_lines_in_grid(grid, dark_pal_indices, gw, gh)

    color_counts = [0] * num_pal
    for y in range(gh):
        for x in range(gw):
            c = grid[y][x]
            if c != -1:
                color_counts[c] += 1

    scale = min(target_max / float(gw), target_max / float(gh))
    ox = (512.0 - gw * scale) / 2.0
    oy = (512.0 - gh * scale) / 2.0
    min_a = max(2.2, (gw * gh) * 0.00010)

    shapes = []

    dark_order = sorted([i for i in dark_pal_indices if color_counts[i] > 0], key=lambda i: -color_counts[i])
    non_dark_order = sorted([i for i in range(num_pal) if i not in dark_pal_indices and color_counts[i] > 0], key=lambda i: -color_counts[i])

    fg_mask = [[1 if grid[y][x] != -1 else 0 for x in range(gw)] for y in range(gh)]
    non_dark_mask = [[1 if (grid[y][x] != -1 and grid[y][x] not in dark_pal_indices) else 0 for x in range(gw)] for y in range(gh)]

    if dark_order:
        base_dark_idx = dark_order[0]
        base_loops = extract_loops_from_mask(fg_mask, gw, gh)
        base_grp = build_smooth_shape_group(
            base_loops, palette[base_dark_idx], scale, ox, oy,
            epsilon=epsilon, min_area=min_a, smooth_iters=smooth_iters, round_digits=round_digits
        )
        if base_grp:
            shapes.append(base_grp)

    for idx_nd, c_idx in enumerate(non_dark_order):
        mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        if idx_nd < len(non_dark_order) - 1:
            mask = dilate_mask_4(mask, non_dark_mask, gw, gh)
        loops = extract_loops_from_mask(mask, gw, gh)
        grp = build_smooth_shape_group(
            loops, palette[c_idx], scale, ox, oy,
            epsilon=epsilon, min_area=min_a, smooth_iters=smooth_iters, round_digits=round_digits
        )
        if grp:
            shapes.append(grp)

    if len(dark_order) > 1:
        for c_idx in dark_order[1:]:
            mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
            loops = extract_loops_from_mask(mask, gw, gh)
            grp = build_smooth_shape_group(
                loops, palette[c_idx], scale, ox, oy,
                epsilon=epsilon, min_area=min_a, smooth_iters=smooth_iters, round_digits=round_digits
            )
            if grp:
                shapes.append(grp)

    return shapes


def remove_solid_bg_if_opaque(im):
    im = im.convert("RGBA")
    w, h = im.size
    px = list(im.getdata())

    border_colors = []
    for x in range(w):
        for y in (0, h - 1):
            r, g, b, a = px[y * w + x]
            if a >= 180:
                border_colors.append((r, g, b))
    for y in range(1, h - 1):
        for x in (0, w - 1):
            r, g, b, a = px[y * w + x]
            if a >= 180:
                border_colors.append((r, g, b))

    if len(border_colors) < (w + h):
        return im

    buckets = {}
    for r, g, b in border_colors:
        key = (r // 12, g // 12, b // 12)
        buckets[key] = buckets.get(key, 0) + 1
    dom_key, dom_cnt = max(buckets.items(), key=lambda kv: kv[1])
    if dom_cnt < len(border_colors) * 0.65:
        return im

    samples = [c for c in border_colors if (c[0] // 12, c[1] // 12, c[2] // 12) == dom_key]
    bg_r = sum(c[0] for c in samples) // len(samples)
    bg_g = sum(c[1] for c in samples) // len(samples)
    bg_b = sum(c[2] for c in samples) // len(samples)

    def is_bg_pixel(idx):
        r, g, b, a = px[idx]
        if a < 180:
            return True
        dist = abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b)
        return dist <= 52

    visited = bytearray(w * h)
    q = deque()

    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append((x, y))
    for y in range(1, h - 1):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append((x, y))

    while q:
        cx, cy = q.popleft()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                nidx = ny * w + nx
                if not visited[nidx] and is_bg_pixel(nidx):
                    visited[nidx] = 1
                    q.append((nx, ny))

    out = []
    for idx, (r, g, b, a) in enumerate(px):
        if visited[idx]:
            out.append((0, 0, 0, 0))
        else:
            out.append((r, g, b, a))
    res = Image.new("RGBA", (w, h))
    res.putdata(out)
    return res


def load_image_from_bytes(raw_bytes, filename=""):
    fname = (filename or "").lower()
    if fname.endswith(".svg") or raw_bytes.lstrip()[:100].startswith(b"<svg") or b"<svg" in raw_bytes[:400]:
        if cairosvg is None:
            raise RuntimeError("SVG support is unavailable")
        png_bytes = cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        return im
    im = Image.open(io.BytesIO(raw_bytes))
    im = ImageOps.exif_transpose(im).convert("RGBA")
    return remove_solid_bg_if_opaque(im)


def extract_animation_frames(raw_bytes, filename="", max_frames=24):
    fname = (filename or "").lower()
    frames = []
    durations_ms = []

    try:
        im = Image.open(io.BytesIO(raw_bytes))
        n_frames = getattr(im, "n_frames", 1)
        if n_frames > 1:
            raw_list = []
            raw_durs = []
            for i in range(min(n_frames, 120)):
                im.seek(i)
                dur = im.info.get("duration", 40)
                if not dur or dur < 15:
                    dur = 40
                raw_list.append(remove_solid_bg_if_opaque(im.convert("RGBA")))
                raw_durs.append(float(dur))
            total_ms = sum(raw_durs)
            if len(raw_list) > max_frames:
                step = len(raw_list) / float(max_frames)
                for i in range(max_frames):
                    idx = min(len(raw_list) - 1, int((i + 0.5) * step))
                    frames.append(raw_list[idx])
            else:
                frames = raw_list
            total_frames = max(12, min(180, int(round((total_ms / 1000.0) * 60.0))))
            return frames, total_frames
    except Exception:
        pass

    if iio is not None:
        ext = os.path.splitext(fname)[1] if os.path.splitext(fname)[1] else ".mp4"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
                tf.write(raw_bytes)
                tmp_path = tf.name
            meta = iio.immeta(tmp_path, plugin="pyav")
            fps = float(meta.get("fps", 25.0) or 25.0)
            if fps <= 1 or fps > 120:
                fps = 25.0
            vid_frames = list(iio.imiter(tmp_path, plugin="pyav"))
            if vid_frames:
                limit_vid = vid_frames[:120]
                total_ms = (len(limit_vid) / fps) * 1000.0
                if len(limit_vid) > max_frames:
                    step = len(limit_vid) / float(max_frames)
                    chosen = [limit_vid[min(len(limit_vid) - 1, int((i + 0.5) * step))] for i in range(max_frames)]
                else:
                    chosen = limit_vid
                for arr in chosen:
                    pil_f = Image.fromarray(arr).convert("RGBA")
                    frames.append(remove_solid_bg_if_opaque(pil_f))
                total_frames = max(12, min(180, int(round((total_ms / 1000.0) * 60.0))))
                return frames, total_frames
        except Exception:
            pass
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    im_single = load_image_from_bytes(raw_bytes, filename)
    return [im_single], 120


def build_animated_gif_tgs(frames, total_frames, effect_id):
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

    shared_pal_hi = build_shared_palette(frames, max_colors=15, dist_sq_thresh=380)
    shared_pal_mid = build_shared_palette(frames, max_colors=12, dist_sq_thresh=520)
    shared_pal_lo = build_shared_palette(frames, max_colors=8, dist_sq_thresh=750)

    presets = [
        (min(len(frames), 14), 220, 0.30, 1, shared_pal_hi),
        (min(len(frames), 12), 195, 0.34, 1, shared_pal_hi),
        (min(len(frames), 10), 170, 0.38, 0, shared_pal_mid),
        (min(len(frames), 8), 148, 0.42, 0, shared_pal_mid),
        (min(len(frames), 7), 128, 0.48, 0, shared_pal_mid),
        (min(len(frames), 6), 108, 0.55, 0, shared_pal_lo),
        (min(len(frames), 5), 92, 0.65, 0, shared_pal_lo),
    ]

    best_tgs = None
    for max_f, grid_sz, eps, r_digits, s_pal in presets:
        if len(frames) > max_f:
            step = len(frames) / float(max_f)
            sub_frames = [frames[min(len(frames) - 1, int((i + 0.5) * step))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        ticks_per_frame = max(2, int(round(total_frames / float(max(1, n_f)))))
        aligned_total = max(12, min(180, ticks_per_frame * n_f))
        pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, aligned_total)

        ctrl_layer = {
            "ddd": 0, "ind": 9999, "ty": 3, "nm": "anim_controller", "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [256, 256]},
                "s": {"a": 1, "k": scale_kf}
            },
            "ao": 0, "ip": 0, "op": aligned_total, "st": 0, "bm": 0
        }

        layers = [ctrl_layer]
        for idx, frm in enumerate(sub_frames):
            shapes = vectorize_pil_image(
                frm,
                grid_size=grid_sz,
                max_colors=len(s_pal),
                epsilon=eps,
                target_max=target_max,
                fixed_box=fixed_box,
                smooth_iters=11,
                passes=2,
                shared_palette=s_pal,
                round_digits=r_digits,
                thicken_dark=True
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

            ip_f = int(round((idx * aligned_total) / float(n_f)))
            op_f = int(round(((idx + 1) * aligned_total) / float(n_f)))
            if op_f <= ip_f:
                op_f = ip_f + 1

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


def _extract_k_samples(prop, default_val):
    if not isinstance(prop, dict):
        return [default_val]
    k = prop.get("k", default_val)
    if prop.get("a", 0) == 0 or not isinstance(k, list):
        return [k if k is not None else default_val]
    vals = []
    for kf in k:
        if isinstance(kf, dict):
            if "s" in kf and kf["s"] is not None:
                vals.append(kf["s"])
            if "e" in kf and kf["e"] is not None:
                vals.append(kf["e"])
    return vals if vals else [default_val]


def _layer_transform_samples(ks):
    if not isinstance(ks, dict):
        return [([0.0, 0.0], [0.0, 0.0], [100.0, 100.0], 0.0)]
    p_list = _extract_k_samples(ks.get("p"), [0.0, 0.0])
    a_list = _extract_k_samples(ks.get("a"), [0.0, 0.0])
    s_list = _extract_k_samples(ks.get("s"), [100.0, 100.0])
    r_list = _extract_k_samples(ks.get("r"), 0.0)

    n = max(len(p_list), len(a_list), len(s_list), len(r_list))
    out = []
    for i in range(n):
        p = p_list[min(i, len(p_list) - 1)]
        a = a_list[min(i, len(a_list) - 1)]
        s = s_list[min(i, len(s_list) - 1)]
        r = r_list[min(i, len(r_list) - 1)]
        px = float(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
        py = float(p[1]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
        ax = float(a[0]) if isinstance(a, (list, tuple)) and len(a) >= 2 else 0.0
        ay = float(a[1]) if isinstance(a, (list, tuple)) and len(a) >= 2 else 0.0
        sx = float(s[0]) if isinstance(s, (list, tuple)) and len(s) >= 2 else 100.0
        sy = float(s[1]) if isinstance(s, (list, tuple)) and len(s) >= 2 else 100.0
        rv = float(r[0]) if isinstance(r, (list, tuple)) and len(r) >= 1 else (float(r) if isinstance(r, (int, float)) else 0.0)
        out.append(([px, py], [ax, ay], [sx, sy], rv))
    return out


def _apply_xform(pt, xform):
    p, a, s, r_deg = xform
    x = (pt[0] - a[0]) * (s[0] / 100.0)
    y = (pt[1] - a[1]) * (s[1] / 100.0)
    if r_deg != 0.0:
        rad = math.radians(r_deg)
        c = math.cos(rad)
        sn = math.sin(rad)
        rx = x * c - y * sn
        ry = x * sn + y * c
        x, y = rx, ry
    return (x + p[0], y + p[1])


def _collect_shape_local_pts(items):
    pts = []
    if not isinstance(items, list):
        return pts
    for it in items:
        if not isinstance(it, dict):
            continue
        ty = it.get("ty")
        if ty == "gr":
            sub_pts = _collect_shape_local_pts(it.get("it", []))
            tr_item = None
            for sub in it.get("it", []):
                if isinstance(sub, dict) and sub.get("ty") == "tr":
                    tr_item = sub
                    break
            if tr_item and sub_pts:
                xforms = _layer_transform_samples(tr_item)
                for xf in xforms:
                    for sp in sub_pts:
                        pts.append(_apply_xform(sp, xf))
            else:
                pts.extend(sub_pts)
        elif ty == "sh":
            for k_val in _extract_k_samples(it.get("ks"), None):
                if isinstance(k_val, dict):
                    verts = k_val.get("v", [])
                    in_t = k_val.get("i", [])
                    out_t = k_val.get("o", [])
                    for idx, v in enumerate(verts):
                        if isinstance(v, (list, tuple)) and len(v) >= 2:
                            vx, vy = float(v[0]), float(v[1])
                            pts.append((vx, vy))
                            if idx < len(in_t) and isinstance(in_t[idx], (list, tuple)) and len(in_t[idx]) >= 2:
                                pts.append((vx + float(in_t[idx][0]) * 0.5, vy + float(in_t[idx][1]) * 0.5))
                            if idx < len(out_t) and isinstance(out_t[idx], (list, tuple)) and len(out_t[idx]) >= 2:
                                pts.append((vx + float(out_t[idx][0]) * 0.5, vy + float(out_t[idx][1]) * 0.5))
        elif ty in ("rc", "el"):
            p_vals = _extract_k_samples(it.get("p"), [0.0, 0.0])
            s_vals = _extract_k_samples(it.get("s"), [0.0, 0.0])
            for pv in p_vals:
                for sv in s_vals:
                    if isinstance(pv, (list, tuple)) and isinstance(sv, (list, tuple)) and len(pv) >= 2 and len(sv) >= 2:
                        cx, cy = float(pv[0]), float(pv[1])
                        hw, hh = abs(float(sv[0])) * 0.5, abs(float(sv[1])) * 0.5
                        pts.extend([(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)])
    return pts


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    by_ind = {lyr.get("ind"): lyr for lyr in layers if isinstance(lyr, dict) and lyr.get("ind") is not None}

    def get_chain_xforms(lyr):
        chain = []
        curr = lyr
        seen = set()
        while isinstance(curr, dict):
            ind = curr.get("ind")
            if ind is not None:
                if ind in seen:
                    break
                seen.add(ind)
            chain.append(_layer_transform_samples(curr.get("ks", {})))
            pid = curr.get("parent")
            curr = by_ind.get(pid) if pid is not None else None
        return chain

    all_pts = []
    for lyr in layers:
        if not isinstance(lyr, dict):
            continue
        if lyr.get("ty") != 4:
            continue
        local_pts = _collect_shape_local_pts(lyr.get("shapes", []))
        if not local_pts:
            continue
        chain = get_chain_xforms(lyr)
        max_steps = max((len(c) for c in chain), default=1)
        for step in range(max_steps):
            for pt in local_pts:
                cur_pt = pt
                for xforms in chain:
                    xf = xforms[min(step, len(xforms) - 1)]
                    cur_pt = _apply_xform(cur_pt, xf)
                all_pts.append(cur_pt)

    if len(all_pts) < 2:
        return None
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 1.0 or max_y - min_y < 1.0:
        return None
    return min_x, min_y, max_x, max_y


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


def generate_tgs(source_tuple, effect_id):
    src_type, src_data = source_tuple
    if src_type == "lottie":
        return wrap_lottie_with_effect(src_data, effect_id)

    if src_type == "gif_frames":
        frames, total_frames = src_data
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    im_rgba = src_data
    total_frames = 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    presets = [
        (460, 22, 0.34, 12, 1),
        (360, 18, 0.42, 10, 1),
        (280, 14, 0.52, 8, 0),
        (210, 10, 0.65, 6, 0),
        (160, 8, 0.80, 4, 0),
    ]

    best_tgs = None
    for grid_sz, max_c, eps, s_iters, r_dig in presets:
        shapes = vectorize_pil_image(
            im_rgba,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            smooth_iters=s_iters,
            passes=2,
            round_digits=r_dig,
            thicken_dark=False
        )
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
            "layers": [
                {
                    "ddd": 0,
                    "ind": 1,
                    "ty": 4,
                    "nm": "art",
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
                }
            ]
        }
        raw_json = json.dumps(lottie, separators=(",", ":")).encode("utf-8")
        gz = gzip.compress(raw_json, compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break

    return best_tgs
