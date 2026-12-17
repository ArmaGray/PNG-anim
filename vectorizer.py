import io
import json
import gzip
import math
from collections import deque
from PIL import Image, ImageSequence, ImageFilter

try:
    import imageio.v3 as iio
    HAS_IIO = True
except Exception:
    HAS_IIO = False

try:
    import cairosvg
    HAS_CAIROSVG = True
except Exception:
    HAS_CAIROSVG = False

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or b"<svg" in head:
        if HAS_CAIROSVG:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        raise RuntimeError("Для конвертации SVG добавьте cairosvg в requirements.txt")
    return raw_bytes


def remove_solid_bg_if_opaque(im_rgba):
    w, h = im_rgba.size
    if w < 4 or h < 4:
        return im_rgba
    px = list(im_rgba.getdata())
    n = len(px)
    transparent_cnt = sum(1 for p in px if p[3] < 200)
    if transparent_cnt > n * 0.18:
        return im_rgba

    border_coords = []
    for x in range(w):
        border_coords.append((x, 0))
        border_coords.append((x, h - 1))
    for y in range(1, h - 1):
        border_coords.append((0, y))
        border_coords.append((w - 1, y))

    opaque_border = [px[y * w + x][:3] for x, y in border_coords if px[y * w + x][3] >= 200]
    if len(opaque_border) < len(border_coords) * 0.5:
        return im_rgba

    buckets = {}
    for rgb in opaque_border:
        key = (rgb[0] // 16, rgb[1] // 16, rgb[2] // 16)
        buckets[key] = buckets.get(key, 0) + 1
    best_key, best_cnt = max(buckets.items(), key=lambda kv: kv[1])
    if best_cnt < len(opaque_border) * 0.45:
        return im_rgba

    samples = [rgb for rgb in opaque_border if (rgb[0] // 16, rgb[1] // 16, rgb[2] // 16) == best_key]
    bg_r = sum(c[0] for c in samples) // len(samples)
    bg_g = sum(c[1] for c in samples) // len(samples)
    bg_b = sum(c[2] for c in samples) // len(samples)

    visited = bytearray(n)
    q = deque()
    thresh_sq = 48 * 48

    def is_bg(idx):
        r, g, b, a = px[idx]
        if a < 200:
            return True
        dr = r - bg_r
        dg = g - bg_g
        db = b - bg_b
        return (dr * dr + dg * dg + db * db) <= thresh_sq

    for x, y in border_coords:
        idx = y * w + x
        if not visited[idx] and is_bg(idx):
            visited[idx] = 1
            q.append((x, y))

    while q:
        cx, cy = q.popleft()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                nidx = ny * w + nx
                if not visited[nidx] and is_bg(nidx):
                    visited[nidx] = 1
                    q.append((nx, ny))

    if sum(visited) < n * 0.04:
        return im_rgba

    out_px = []
    for idx, p in enumerate(px):
        if visited[idx]:
            out_px.append((p[0], p[1], p[2], 0))
        else:
            out_px.append(p)
    res = Image.new("RGBA", (w, h))
    res.putdata(out_px)
    return res


def extract_animation_frames(raw_bytes, is_video=False):
    frames = []
    durations_ms = []

    if is_video:
        if not HAS_IIO:
            raise RuntimeError("Для видеостикеров и MP4 добавьте imageio[ffmpeg] в requirements.txt")
        meta = {}
        try:
            meta = iio.immeta(raw_bytes, plugin="pyav")
        except Exception:
            meta = {}
        fps = float(meta.get("fps", 24) or 24)
        if fps <= 1 or fps > 120:
            fps = 24.0
        step_ms = 1000.0 / fps

        raw_imgs = iio.imiter(raw_bytes, plugin="pyav")
        for idx, arr in enumerate(raw_imgs):
            if idx >= 120:
                break
            im = Image.fromarray(arr).convert("RGBA")
            im = remove_solid_bg_if_opaque(im)
            frames.append(im)
            durations_ms.append(step_ms)
    else:
        im = Image.open(io.BytesIO(raw_bytes))
        n_frames = getattr(im, "n_frames", 1)
        if n_frames <= 1:
            return None, 0
        for idx, frame in enumerate(ImageSequence.Iterator(im)):
            if idx >= 120:
                break
            dur = float(frame.info.get("duration", 60) or 60)
            if dur < 16:
                dur = 40.0
            fr_rgba = frame.convert("RGBA")
            fr_rgba = remove_solid_bg_if_opaque(fr_rgba)
            frames.append(fr_rgba)
            durations_ms.append(dur)

    if len(frames) <= 1:
        return None, 0

    total_ms = sum(durations_ms)
    total_ms = max(250.0, min(3000.0, total_ms))
    total_frames = max(15, min(180, int(round((total_ms / 1000.0) * 60.0))))
    return frames, total_frames


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def _rgb_sat(c):
    mx = max(c[0], c[1], c[2])
    mn = min(c[0], c[1], c[2])
    if mx == 0:
        return 0.0
    return (mx - mn) / float(mx)


def _rgb_lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def extract_clean_palette(sample_images, max_colors=15):
    opaque_pixels = []
    for im in sample_images:
        w, h = im.size
        scale = min(1.0, 140.0 / max(w, h))
        if scale < 1.0:
            sm = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        else:
            sm = im
        for r, g, b, a in sm.getdata():
            if a >= 185:
                opaque_pixels.append((r, g, b))

    if not opaque_pixels:
        return [(34, 34, 36)]

    dark_rgbs = [p for p in opaque_pixels if _rgb_lum(p) < 105]
    light_opaque = [p for p in opaque_pixels if _rgb_lum(p) >= 105]

    palette = []
    if dark_rgbs:
        avg_lum = sum(_rgb_lum(p) for p in dark_rgbs) / float(len(dark_rgbs))
        c_val = max(24, min(48, int(round(avg_lum * 0.52))))
        palette.append((c_val, c_val, min(255, c_val + 2)))

    white_rgbs = [p for p in light_opaque if min(p[0], p[1], p[2]) >= 220 and _rgb_sat(p) <= 0.12]
    if len(white_rgbs) >= max(4, len(opaque_pixels) // 450):
        wr = sum(p[0] for p in white_rgbs) // len(white_rgbs)
        wg = sum(p[1] for p in white_rgbs) // len(white_rgbs)
        wb = sum(p[2] for p in white_rgbs) // len(white_rgbs)
        if min(wr, wg, wb) >= 238:
            palette.append((255, 255, 255))
        else:
            palette.append((wr, wg, wb))

    if not light_opaque:
        return palette if palette else [(34, 34, 36)]

    side = int(math.ceil(math.sqrt(len(light_opaque))))
    padded = light_opaque + [light_opaque[-1]] * (side * side - len(light_opaque))
    strip = Image.new("RGB", (side, side))
    strip.putdata(padded)
    q_count = min(56, max(16, max_colors * 4))
    q_im = strip.quantize(colors=q_count, method=Image.Quantize.MEDIANCUT)
    raw_pal = q_im.getpalette() or []
    hist = q_im.histogram()

    clusters = []
    for idx in range(q_count):
        cnt = hist[idx] if idx < len(hist) else 0
        if cnt > 0 and idx * 3 + 2 < len(raw_pal):
            rgb = (raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2])
            if _rgb_lum(rgb) >= 102:
                clusters.append((cnt, rgb))

    clusters.sort(key=lambda x: x[0], reverse=True)

    for _, rgb in clusters:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, existing) >= 380 for existing in palette):
            palette.append(rgb)

    vivid = sorted(clusters, key=lambda x: (_rgb_sat(x[1]) * 100.0 + math.log1p(x[0])), reverse=True)
    for cnt, rgb in vivid:
        if len(palette) >= max_colors:
            break
        if cnt >= 2 and _rgb_sat(rgb) > 0.35 and all(_rgb_dist_sq(rgb, existing) >= 340 for existing in palette):
            palette.append(rgb)

    return palette if palette else [(34, 34, 36)]


def clean_outer_fringe_colors(grid, palette, gw, gh):
    if not palette:
        return
    dark_set = {i for i, c in enumerate(palette) if _rgb_lum(c) < 105}
    light_set = {i for i, c in enumerate(palette) if _rgb_lum(c) > 205 and _rgb_sat(c) < 0.18}
    if not light_set:
        return

    for _ in range(3):
        updates = []
        for y in range(gh):
            row = grid[y]
            for x in range(gw):
                c = row[x]
                if c not in light_set:
                    continue
                touches_bg = False
                touches_dark = False
                color_counts = {}
                same_8 = 0
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= gh:
                        touches_bg = True
                        continue
                    nrow = grid[ny]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= gw:
                            touches_bg = True
                            continue
                        nc = nrow[nx]
                        if nc == -1:
                            touches_bg = True
                        elif nc == c:
                            same_8 += 1
                        elif nc in dark_set:
                            touches_dark = True
                        else:
                            color_counts[nc] = color_counts.get(nc, 0) + 1
                if touches_bg and not touches_dark and color_counts and same_8 <= 5:
                    best_c = max(color_counts.items(), key=lambda kv: kv[1])[0]
                    updates.append((x, y, best_c))
        if not updates:
            break
        for x, y, best_c in updates:
            grid[y][x] = best_c


def clean_grid_majority(grid, gw, gh, protected_indices=None, passes=2):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        changed = False
        new_grid = [row[:] for row in grid]
        for y in range(1, gh - 1):
            r_prev = grid[y - 1]
            r_curr = grid[y]
            r_next = grid[y + 1]
            for x in range(1, gw - 1):
                c = r_curr[x]
                if c in protected_indices:
                    continue
                counts = {}
                for nc, w in (
                    (r_prev[x], 2), (r_next[x], 2), (r_curr[x - 1], 2), (r_curr[x + 1], 2),
                    (r_prev[x - 1], 1), (r_prev[x + 1], 1), (r_next[x - 1], 1), (r_next[x + 1], 1),
                ):
                    counts[nc] = counts.get(nc, 0) + w
                same_w = counts.get(c, 0)
                if same_w <= 3:
                    best_c = c
                    best_w = same_w
                    for nc, w in counts.items():
                        if w > best_w:
                            best_w = w
                            best_c = nc
                    if best_c != c and best_w >= 7:
                        new_grid[y][x] = best_c
                        changed = True
        grid = new_grid
        if not changed:
            break
    return grid


def thicken_dark_lines_in_grid(grid, gw, gh, dark_indices):
    if not dark_indices:
        return grid
    main_dark = min(dark_indices)
    new_grid = [row[:] for row in grid]
    for y in range(1, gh - 1):
        for x in range(1, gw - 1):
            c = grid[y][x]
            if c == -1 or c in dark_indices:
                continue
            dark_adj = 0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if grid[y + dy][x + dx] in dark_indices:
                    dark_adj += 1
            if dark_adj >= 1:
                has_dark_support = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if (dx != 0 or dy != 0) and grid[y + dy][x + dx] in dark_indices:
                            nx2, ny2 = x + dx * 2, y + dy * 2
                            if 0 <= nx2 < gw and 0 <= ny2 < gh and grid[ny2][nx2] in dark_indices:
                                has_dark_support = True
                                break
                    if has_dark_support:
                        break
                if has_dark_support:
                    new_grid[y][x] = main_dark
    return new_grid


def dilate_mask_4(mask, w, h, allowed_mask=None):
    out = [row[:] for row in mask]
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if row[x]:
                if x > 0 and not out[y][x - 1] and (allowed_mask is None or allowed_mask[y][x - 1]):
                    out[y][x - 1] = 1
                if x + 1 < w and not out[y][x + 1] and (allowed_mask is None or allowed_mask[y][x + 1]):
                    out[y][x + 1] = 1
                if y > 0 and not out[y - 1][x] and (allowed_mask is None or allowed_mask[y - 1][x]):
                    out[y - 1][x] = 1
                if y + 1 < h and not out[y + 1][x] and (allowed_mask is None or allowed_mask[y + 1][x]):
                    out[y + 1][x] = 1
    return out


def trace_mask_contours(mask, w, h):
    directed_edges = {}
    for y in range(h):
        row = mask[y]
        prev_row = mask[y - 1] if y > 0 else None
        next_row = mask[y + 1] if y + 1 < h else None
        for x in range(w):
            if not row[x]:
                continue
            if prev_row is None or not prev_row[x]:
                directed_edges.setdefault((x, y), []).append((x + 1, y))
            if x + 1 == w or not row[x + 1]:
                directed_edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if next_row is None or not next_row[x]:
                directed_edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or not row[x - 1]:
                directed_edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    for start_pt in list(directed_edges.keys()):
        while directed_edges.get(start_pt):
            curr = start_pt
            prev_dir = None
            loop = []
            while True:
                nbrs = directed_edges.get(curr)
                if not nbrs:
                    break
                if len(nbrs) == 1 or prev_dir is None:
                    nxt = nbrs.pop(0)
                else:
                    best_idx = 0
                    best_score = -999
                    rx, ry = -prev_dir[1], prev_dir[0]
                    for idx_n, cand in enumerate(nbrs):
                        dx = cand[0] - curr[0]
                        dy = cand[1] - curr[1]
                        score = dx * rx + dy * ry
                        if score > best_score:
                            best_score = score
                            best_idx = idx_n
                    nxt = nbrs.pop(best_idx)
                d = (nxt[0] - curr[0], nxt[1] - curr[1])
                if prev_dir == d and loop:
                    loop[-1] = nxt
                else:
                    loop.append(curr)
                    prev_dir = d
                curr = nxt
                if curr == start_pt:
                    break
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def polygon_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def smooth_diagonal_stairs(pts, iterations=10):
    n = len(pts)
    if n < 6:
        return pts
    res = [(float(p[0]), float(p[1])) for p in pts]
    for _ in range(iterations):
        nxt_pts = []
        m = len(res)
        for i in range(m):
            p_prev = res[(i - 1) % m]
            p_curr = res[i]
            p_next = res[(i + 1) % m]
            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.74 and max(l1, l2) > 2.2:
                    nxt_pts.append(p_curr)
                    continue
            nx = 0.22 * p_prev[0] + 0.56 * p_curr[0] + 0.22 * p_next[0]
            ny = 0.22 * p_prev[1] + 0.56 * p_curr[1] + 0.22 * p_next[1]
            nxt_pts.append((nx, ny))
        res = nxt_pts
    return res


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 3:
        return pts
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    stack = [(0, n - 1)]
    while stack:
        s_idx, e_idx = stack.pop()
        if e_idx <= s_idx + 1:
            continue
        x1, y1 = pts[s_idx]
        x2, y2 = pts[e_idx]
        dx = x2 - x1
        dy = y2 - y1
        len_sq = dx * dx + dy * dy
        max_d = -1.0
        idx = s_idx
        for i in range(s_idx + 1, e_idx):
            px, py = pts[i]
            if len_sq == 0:
                d = math.hypot(px - x1, py - y1)
            else:
                t = ((px - x1) * dx + (py - y1) * dy) / len_sq
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
            if d > max_d:
                max_d = d
                idx = i
        if max_d > epsilon:
            keep[idx] = 1
            stack.append((s_idx, idx))
            stack.append((idx, e_idx))
    return [pts[i] for i in range(n) if keep[i]]


def simplify_closed_loop(pts, epsilon):
    if len(pts) < 4:
        return pts
    idx_a = 0
    idx_b = len(pts) // 2
    path1 = pts[idx_a:idx_b + 1]
    path2 = pts[idx_b:] + [pts[idx_a]]
    s1 = rdp_simplify(path1, epsilon)
    s2 = rdp_simplify(path2, epsilon)
    combined = s1[:-1] + s2[:-1]
    return combined if len(combined) >= 3 else pts


def loop_to_lottie_shape(pts, scale_x, scale_y, off_x, off_y, round_digits=1):
    verts = []
    for x, y in pts:
        vx = round(off_x + x * scale_x, round_digits)
        vy = round(off_y + y * scale_y, round_digits)
        if round_digits == 0:
            vx, vy = int(vx), int(vy)
        verts.append([vx, vy])
    n = len(verts)
    return {
        "ty": "sh",
        "ks": {
            "a": 0,
            "k": {
                "i": [[0, 0]] * n,
                "o": [[0, 0]] * n,
                "v": verts,
                "c": True
            }
        }
    }


def vectorize_pil_image(
    im,
    grid_size=260,
    max_colors=15,
    epsilon=0.35,
    target_max=512.0,
    fixed_box=None,
    smooth_iters=10,
    passes=2,
    shared_palette=None,
    round_digits=1,
    thicken_dark=True
):
    im = im.convert("RGBA")
    bbox = fixed_box if fixed_box is not None else im.getbbox()
    if bbox:
        im = im.crop(bbox)
    w, h = im.size
    if w == 0 or h == 0:
        return []

    scale_fit = min(target_max / w, target_max / h)
    final_w = w * scale_fit
    final_h = h * scale_fit
    off_x = (512.0 - final_w) / 2.0
    off_y = (512.0 - final_h) / 2.0

    g_scale = min(1.0, float(grid_size) / max(w, h))
    gw = max(16, int(round(w * g_scale)))
    gh = max(16, int(round(h * g_scale)))
    small = im.resize((gw, gh), Image.Resampling.BILINEAR)

    palette = shared_palette if shared_palette else extract_clean_palette([im], max_colors=max_colors)
    pal_len = len(palette)

    grid = [[-1] * gw for _ in range(gh)]
    px_data = list(small.getdata())
    for idx_p, (r, g, b, a) in enumerate(px_data):
        if a < 175:
            continue
        best_i = 0
        best_d = 10**9
        for pi in range(pal_len):
            pr, pg, pb = palette[pi]
            dr = r - pr
            dg = g - pg
            db = b - pb
            d = dr * dr + dg * dg + db * db
            if d < best_d:
                best_d = d
                best_i = pi
        grid[idx_p // gw][idx_p % gw] = best_i

    clean_outer_fringe_colors(grid, palette, gw, gh)

    dark_pal_indices = {i for i, c in enumerate(palette) if _rgb_lum(c) < 105}
    grid = clean_grid_majority(grid, gw, gh, protected_indices=dark_pal_indices, passes=passes)
    if thicken_dark and dark_pal_indices:
        grid = thicken_dark_lines_in_grid(grid, gw, gh, dark_pal_indices)

    color_counts = {}
    all_fg_mask = [[0] * gw for _ in range(gh)]
    for y in range(gh):
        row = grid[y]
        fg_row = all_fg_mask[y]
        for x in range(gw):
            c = row[x]
            if c != -1:
                fg_row[x] = 1
                color_counts[c] = color_counts.get(c, 0) + 1

    if not color_counts:
        return []

    sx = final_w / gw
    sy = final_h / gh
    min_area = max(1.8, (gw * gh) * 0.00004)
    shapes = []

    def add_mask_group(mask, rgb_color, eps_val, sm_iters):
        loops = trace_mask_contours(mask, gw, gh)
        group_items = []
        for loop in loops:
            area = abs(polygon_area(loop))
            if area < min_area:
                continue
            sm = smooth_diagonal_stairs(loop, iterations=sm_iters)
            simp = simplify_closed_loop(sm, eps_val)
            if len(simp) >= 3:
                group_items.append(loop_to_lottie_shape(simp, sx, sy, off_x, off_y, round_digits=round_digits))
        if group_items:
            r, g, b = rgb_color
            group_items.append({
                "ty": "fl",
                "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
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
            shapes.append({"ty": "gr", "it": group_items})

    dark_indices = [c for c in color_counts if c in dark_pal_indices]
    non_dark_indices = [c for c in color_counts if c not in dark_pal_indices]
    non_dark_indices.sort(key=lambda c: color_counts[c], reverse=True)

    non_dark_allowed = [[1 if (grid[y][x] != -1 and grid[y][x] not in dark_pal_indices) else 0 for x in range(gw)] for y in range(gh)]

    if dark_indices:
        main_dark = max(dark_indices, key=lambda c: color_counts[c])
        add_mask_group(all_fg_mask, palette[main_dark], epsilon, smooth_iters)

    for c_idx in non_dark_indices:
        mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        mask = dilate_mask_4(mask, gw, gh, allowed_mask=non_dark_allowed)
        add_mask_group(mask, palette[c_idx], epsilon, smooth_iters)

    if dark_indices and non_dark_indices:
        for c_idx in dark_indices:
            inner_dark_mask = [[0] * gw for _ in range(gh)]
            has_any = False
            for y in range(1, gh - 1):
                for x in range(1, gw - 1):
                    if grid[y][x] != c_idx:
                        continue
                    touches_bg = False
                    touches_light = False
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nc = grid[y + dy][x + dx]
                            if nc == -1:
                                touches_bg = True
                            elif nc not in dark_pal_indices:
                                touches_light = True
                    if touches_light and not touches_bg:
                        inner_dark_mask[y][x] = 1
                        has_any = True
            if has_any:
                add_mask_group(inner_dark_mask, palette[c_idx], epsilon * 0.9, max(4, smooth_iters - 2))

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

    sample_step = max(1, len(frames) // 10)
    sample_list = [frames[i].crop(fixed_box) if fixed_box else frames[i] for i in range(0, len(frames), sample_step)][:10]
    shared_pal_15 = extract_clean_palette(sample_list, max_colors=15)
    shared_pal_12 = extract_clean_palette(sample_list, max_colors=12)
    shared_pal_9 = extract_clean_palette(sample_list, max_colors=9)
    shared_pal_7 = extract_clean_palette(sample_list, max_colors=7)

    presets = [
        (min(len(frames), 14), 220, shared_pal_15, 0.34, 10, 1),
        (min(len(frames), 12), 195, shared_pal_15, 0.38, 9, 1),
        (min(len(frames), 10), 170, shared_pal_12, 0.42, 8, 0),
        (min(len(frames), 8), 145, shared_pal_12, 0.48, 7, 0),
        (min(len(frames), 7), 120, shared_pal_9, 0.54, 6, 0),
        (min(len(frames), 6), 104, shared_pal_9, 0.60, 5, 0),
        (min(len(frames), 5), 90, shared_pal_7, 0.68, 4, 0),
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
        if aligned_total > 180:
            ticks_per_frame = max(2, 180 // n_f)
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
                round_digits=r_dig,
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


def vectorize_high_quality(im, effect_id):
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, 120)
    target_max = 512.0 if effect_id == "none" else 488.0
    im = remove_solid_bg_if_opaque(im.convert("RGBA"))
    presets = [
        (460, 24, 0.34, 12, 1),
        (360, 18, 0.42, 10, 1),
        (280, 14, 0.50, 8, 1),
        (210, 10, 0.60, 6, 0),
        (160, 8, 0.72, 5, 0),
    ]
    best_tgs = None
    for grid_sz, max_c, eps, sm_it, r_dig in presets:
        shapes = vectorize_pil_image(
            im,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            smooth_iters=sm_it,
            passes=2,
            round_digits=r_dig,
            thicken_dark=True
        )
        lottie = {
            "tgs": 1, "v": "5.7.4", "fr": 60, "ip": 0, "op": 120,
            "w": 512, "h": 512, "nm": "sticker", "ddd": 0, "assets": [],
            "layers": [{
                "ddd": 0, "ind": 1, "ty": 4, "nm": "art", "sr": 1,
                "ks": {
                    "o": {"a": 1, "k": op_kf},
                    "r": {"a": 1, "k": rot_kf},
                    "p": {"a": 1, "k": pos_kf},
                    "a": {"a": 0, "k": [256, 256]},
                    "s": {"a": 1, "k": scale_kf}
                },
                "ao": 0, "shapes": shapes, "ip": 0, "op": 120, "st": 0, "bm": 0
            }]
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs


def _mat_mul(m1, m2):
    return (
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    )


def _mat_pt(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _eval_prop_samples(prop, default_val):
    if not isinstance(prop, dict):
        return [default_val]
    if prop.get("a") == 1 and isinstance(prop.get("k"), list):
        vals = []
        for kf in prop["k"]:
            if isinstance(kf, dict):
                if "s" in kf:
                    vals.append(kf["s"])
                if "e" in kf:
                    vals.append(kf["e"])
        return vals if vals else [default_val]
    k = prop.get("k", default_val)
    return [k]


def _build_local_matrix(ks, sample_idx=0):
    if not isinstance(ks, dict):
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    p_list = _eval_prop_samples(ks.get("p"), [0.0, 0.0])
    a_list = _eval_prop_samples(ks.get("a"), [0.0, 0.0])
    s_list = _eval_prop_samples(ks.get("s"), [100.0, 100.0])
    r_list = _eval_prop_samples(ks.get("r"), 0.0)

    p = p_list[sample_idx % len(p_list)]
    a = a_list[sample_idx % len(a_list)]
    s = s_list[sample_idx % len(s_list)]
    r = r_list[sample_idx % len(r_list)]

    px = float(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
    py = float(p[1]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
    ax = float(a[0]) if isinstance(a, (list, tuple)) and len(a) >= 2 else 0.0
    ay = float(a[1]) if isinstance(a, (list, tuple)) and len(a) >= 2 else 0.0
    sx = (float(s[0]) / 100.0) if isinstance(s, (list, tuple)) and len(s) >= 2 else 1.0
    sy = (float(s[1]) / 100.0) if isinstance(s, (list, tuple)) and len(s) >= 2 else 1.0
    ang = math.radians(float(r[0] if isinstance(r, (list, tuple)) else r))

    cos_a = math.cos(ang)
    sin_a = math.sin(ang)

    m_t_pos = (1.0, 0.0, 0.0, 1.0, px, py)
    m_rot = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
    m_scl = (sx, 0.0, 0.0, sy, 0.0, 0.0)
    m_t_anc = (1.0, 0.0, 0.0, 1.0, -ax, -ay)

    return _mat_mul(_mat_mul(_mat_mul(m_t_pos, m_rot), m_scl), m_t_anc)


def _collect_lottie_bounds(layers, orig_w, orig_h):
    bounds = [float("inf"), float("inf"), float("-inf"), float("-inf")]
    layer_map = {lyr.get("ind"): lyr for lyr in layers if isinstance(lyr, dict) and "ind" in lyr}

    def add_pt(x, y):
        if -orig_w * 2 <= x <= orig_w * 3 and -orig_h * 2 <= y <= orig_h * 3:
            if x < bounds[0]:
                bounds[0] = x
            if y < bounds[1]:
                bounds[1] = y
            if x > bounds[2]:
                bounds[2] = x
            if y > bounds[3]:
                bounds[3] = y

    def get_layer_chain(lyr):
        chain = []
        seen = set()
        curr = lyr
        while isinstance(curr, dict):
            chain.append(curr)
            pid = curr.get("parent")
            if pid is None or pid in seen or pid not in layer_map:
                break
            seen.add(pid)
            curr = layer_map[pid]
        chain.reverse()
        return chain

    def walk_items(items, mat):
        if not isinstance(items, list):
            return
        tr_item = None
        for it in items:
            if isinstance(it, dict) and it.get("ty") == "tr":
                tr_item = it
                break
        cur_mat = _mat_mul(mat, _build_local_matrix(tr_item, 0)) if tr_item else mat

        for it in items:
            if not isinstance(it, dict):
                continue
            ty = it.get("ty")
            if ty == "gr":
                walk_items(it.get("it", []), cur_mat)
            elif ty == "sh":
                for k_obj in _eval_prop_samples(it.get("ks"), {}):
                    if isinstance(k_obj, dict) and isinstance(k_obj.get("v"), list):
                        verts = k_obj["v"]
                        ins = k_obj.get("i", [])
                        outs = k_obj.get("o", [])
                        for idx_v, v in enumerate(verts):
                            if isinstance(v, (list, tuple)) and len(v) >= 2:
                                vx, vy = float(v[0]), float(v[1])
                                tx, ty_p = _mat_pt(cur_mat, vx, vy)
                                add_pt(tx, ty_p)
                                if idx_v < len(ins) and isinstance(ins[idx_v], (list, tuple)) and len(ins[idx_v]) >= 2:
                                    tx2, ty2 = _mat_pt(cur_mat, vx + float(ins[idx_v][0]), vy + float(ins[idx_v][1]))
                                    add_pt(tx2, ty2)
                                if idx_v < len(outs) and isinstance(outs[idx_v], (list, tuple)) and len(outs[idx_v]) >= 2:
                                    tx3, ty3 = _mat_pt(cur_mat, vx + float(outs[idx_v][0]), vy + float(outs[idx_v][1]))
                                    add_pt(tx3, ty3)
            elif ty in ("rc", "el"):
                p_vals = _eval_prop_samples(it.get("p"), [0.0, 0.0])
                s_vals = _eval_prop_samples(it.get("s"), [0.0, 0.0])
                for pv in p_vals:
                    for sv in s_vals:
                        if isinstance(pv, (list, tuple)) and isinstance(sv, (list, tuple)) and len(pv) >= 2 and len(sv) >= 2:
                            cx, cy = float(pv[0]), float(pv[1])
                            hw, hh = float(sv[0]) / 2.0, float(sv[1]) / 2.0
                            for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
                                tx, ty_p = _mat_pt(cur_mat, cx + dx, cy + dy)
                                add_pt(tx, ty_p)

    for lyr in layers:
        if not isinstance(lyr, dict) or lyr.get("ty") != 4:
            continue
        chain = get_layer_chain(lyr)
        for sample_idx in range(8):
            world_mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            for node in chain:
                world_mat = _mat_mul(world_mat, _build_local_matrix(node.get("ks"), sample_idx))
            walk_items(lyr.get("shapes", []), world_mat)

    if bounds[0] == float("inf") or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return (0.0, 0.0, orig_w, orig_h)
    return tuple(bounds)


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

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
    bx0, by0, bx1, by1 = _collect_lottie_bounds(orig_layers, orig_w, orig_h)
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    bcx = (bx0 + bx1) / 2.0
    bcy = (by0 + by1) / 2.0

    fit_scale = min(fit_box / bw, fit_box / bh) * 100.0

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
            "a": {"a": 0, "k": [round(bcx, 1), round(bcy, 1)]},
            "s": {"a": 1, "k": [{**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 1), round(kf["s"][1] * fit_scale / 100.0, 1)]} for kf in scale_kf]}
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
        return build_animated_gif_tgs(src_tuple[1], src_tuple[2], effect_id)
    return vectorize_high_quality(src_tuple[1], effect_id)
