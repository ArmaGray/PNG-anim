import io
import os
import re
import json
import gzip
import math
import zipfile
from collections import Counter, deque
from PIL import Image, ImageFilter, ImageSequence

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

from effects import build_keyframes, clamp_to_canvas


def rasterize_svg_if_needed(raw_bytes):
    head = raw_bytes[:512].lstrip()
    if b"<svg" in head.lower() or head.startswith(b"<?xml"):
        if cairosvg is not None:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    return raw_bytes


def _is_close_rgb(c1, c2, tol_sq=900):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return (dr * dr + dg * dg + db * db) <= tol_sq


def remove_solid_bg_if_opaque(im):
    im = im.convert("RGBA")
    w, h = im.size
    if w < 4 or h < 4:
        return im
    px = list(im.getdata())
    n = len(px)

    edge_indices = []
    for x in range(w):
        edge_indices.append(x)
        edge_indices.append((h - 1) * w + x)
    for y in range(1, h - 1):
        edge_indices.append(y * w)
        edge_indices.append(y * w + (w - 1))

    opaque_edge = [px[i][:3] for i in edge_indices if px[i][3] >= 200]
    if len(opaque_edge) < len(edge_indices) * 0.45:
        return im

    quant_edge = [((r // 12) * 12, (g // 12) * 12, (b // 12) * 12) for r, g, b in opaque_edge]
    top_col, top_cnt = Counter(quant_edge).most_common(1)[0]
    if top_cnt < len(opaque_edge) * 0.50:
        return im

    bg_samples = [c for c in opaque_edge if _is_close_rgb(c, top_col, 900)]
    if not bg_samples:
        return im
    bg_rgb = (
        sum(c[0] for c in bg_samples) // len(bg_samples),
        sum(c[1] for c in bg_samples) // len(bg_samples),
        sum(c[2] for c in bg_samples) // len(bg_samples),
    )

    visited = bytearray(n)
    q = deque()
    for idx in edge_indices:
        r, g, b, a = px[idx]
        if a < 80 or _is_close_rgb((r, g, b), bg_rgb, 1150):
            visited[idx] = 1
            q.append(idx)

    if len(q) < len(edge_indices) * 0.35:
        return im

    while q:
        cur = q.popleft()
        cx = cur % w
        cy = cur // w
        if cx > 0:
            ni = cur - 1
            if not visited[ni]:
                r, g, b, a = px[ni]
                if a < 80 or _is_close_rgb((r, g, b), bg_rgb, 1150):
                    visited[ni] = 1
                    q.append(ni)
        if cx + 1 < w:
            ni = cur + 1
            if not visited[ni]:
                r, g, b, a = px[ni]
                if a < 80 or _is_close_rgb((r, g, b), bg_rgb, 1150):
                    visited[ni] = 1
                    q.append(ni)
        if cy > 0:
            ni = cur - w
            if not visited[ni]:
                r, g, b, a = px[ni]
                if a < 80 or _is_close_rgb((r, g, b), bg_rgb, 1150):
                    visited[ni] = 1
                    q.append(ni)
        if cy + 1 < h:
            ni = cur + w
            if not visited[ni]:
                r, g, b, a = px[ni]
                if a < 80 or _is_close_rgb((r, g, b), bg_rgb, 1150):
                    visited[ni] = 1
                    q.append(ni)

    new_px = list(px)
    for i in range(n):
        if visited[i]:
            new_px[i] = (0, 0, 0, 0)
        else:
            r, g, b, a = new_px[i]
            if a > 0 and _is_close_rgb((r, g, b), bg_rgb, 650):
                has_bg_neighbor = False
                cx = i % w
                cy = i // w
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and visited[ny * w + nx]:
                        has_bg_neighbor = True
                        break
                if has_bg_neighbor:
                    new_px[i] = (0, 0, 0, 0)

    out = Image.new("RGBA", (w, h))
    out.putdata(new_px)
    return out


def extract_animation_frames(raw_bytes, is_video=False):
    frames = []
    durations_ms = []

    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            for frame in ImageSequence.Iterator(im):
                fr_rgba = remove_solid_bg_if_opaque(frame.convert("RGBA"))
                frames.append(fr_rgba)
                dur = frame.info.get("duration", 80)
                try:
                    dur = int(dur)
                except Exception:
                    dur = 80
                if dur <= 10:
                    dur = 80
                durations_ms.append(dur)
                if len(frames) >= 120:
                    break
        except Exception:
            frames = []
            durations_ms = []

    if not frames and av is not None:
        try:
            container = av.open(io.BytesIO(raw_bytes))
            stream = container.streams.video[0]
            avg_rate = float(stream.average_rate) if stream.average_rate else 25.0
            if avg_rate <= 0:
                avg_rate = 25.0
            step_ms = 1000.0 / avg_rate
            for packet in container.demux(stream):
                for frame in packet.decode():
                    pil_fr = frame.to_image().convert("RGBA")
                    pil_fr = remove_solid_bg_if_opaque(pil_fr)
                    frames.append(pil_fr)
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
            meta = iio.immeta(raw_bytes, plugin="FFMPEG")
            fps = float(meta.get("fps", 25.0) or 25.0)
            if fps <= 0:
                fps = 25.0
            step_ms = 1000.0 / fps
            for idx, arr in enumerate(iio.imiter(raw_bytes, plugin="FFMPEG")):
                pil_fr = Image.fromarray(arr).convert("RGBA")
                pil_fr = remove_solid_bg_if_opaque(pil_fr)
                frames.append(pil_fr)
                durations_ms.append(step_ms)
                if len(frames) >= 120:
                    break
        except Exception:
            frames = []
            durations_ms = []

    if not frames:
        raise ValueError("Не удалось извлечь кадры из анимации.")

    total_ms = sum(durations_ms) if durations_ms else len(frames) * 80.0
    total_ms = max(250.0, min(3000.0, total_ms))
    total_frames = max(15, min(180, int(round((total_ms / 1000.0) * 60.0))))
    return frames, total_frames


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def _rgb_sat(c):
    mx = max(c)
    mn = min(c)
    if mx == 0:
        return 0.0
    return (mx - mn) / float(mx)


def _rgb_lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def extract_clean_palette(pil_images, max_colors=14):
    sample_pixels = []
    for im in pil_images:
        w, h = im.size
        scale = min(1.0, 140.0 / max(1, max(w, h)))
        sw = max(1, int(round(w * scale)))
        sh = max(1, int(round(h * scale)))
        sm = im.resize((sw, sh), Image.Resampling.BILINEAR)
        for r, g, b, a in sm.getdata():
            if a >= 180:
                sample_pixels.append((r, g, b))

    if not sample_pixels:
        return [(20, 20, 22), (255, 255, 255)]

    dark_rgbs = [p for p in sample_pixels if _rgb_lum(p) < 105]
    white_rgbs = [p for p in sample_pixels if _rgb_lum(p) >= 222 and _rgb_sat(p) < 0.16]

    anchors = []
    if dark_rgbs:
        dr = sum(p[0] for p in dark_rgbs) // len(dark_rgbs)
        dg = sum(p[1] for p in dark_rgbs) // len(dark_rgbs)
        db = sum(p[2] for p in dark_rgbs) // len(dark_rgbs)
        c_val = max(12, min(32, (dr + dg + db) // 3))
        anchors.append((c_val, c_val, c_val + 2))

    if white_rgbs:
        anchors.append((255, 255, 255))

    non_extreme = [
        p for p in sample_pixels
        if not (_rgb_lum(p) < 105) and not (_rgb_lum(p) >= 222 and _rgb_sat(p) < 0.16)
    ]

    if not non_extreme:
        return anchors if anchors else [(20, 20, 22), (255, 255, 255)]

    side = int(math.ceil(math.sqrt(len(non_extreme))))
    while len(non_extreme) < side * side:
        non_extreme.append(non_extreme[-1])
    tmp_im = Image.new("RGB", (side, side))
    tmp_im.putdata(non_extreme[:side * side])
    q_im = tmp_im.quantize(colors=min(56, max(16, max_colors * 4)), method=Image.Quantize.MEDIANCUT)
    raw_pal = q_im.getpalette() or []
    counts = Counter(q_im.getdata())

    clusters = []
    for idx, cnt in counts.most_common():
        if idx * 3 + 2 < len(raw_pal):
            rgb = (raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2])
            if _rgb_lum(rgb) < 105 or (_rgb_lum(rgb) >= 222 and _rgb_sat(rgb) < 0.16):
                continue
            clusters.append((rgb, cnt))

    vivid_clusters = [c for c in clusters if _rgb_sat(c[0]) > 0.35 and c[1] >= 4]
    vivid_clusters.sort(key=lambda x: (_rgb_sat(x[0]) * math.log1p(x[1])), reverse=True)

    palette = list(anchors)
    for rgb, _ in vivid_clusters:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, existing) > 360 for existing in palette):
            palette.append(rgb)

    for rgb, _ in clusters:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, existing) > 360 for existing in palette):
            palette.append(rgb)

    if not palette:
        palette = [(20, 20, 22), (255, 255, 255)]
    return palette


def clean_outer_fringe_colors(grid, w, h, palette):
    dark_idx = None
    white_idx = None
    for idx, c in enumerate(palette):
        if _rgb_lum(c) < 105:
            dark_idx = idx
        elif c == (255, 255, 255):
            white_idx = idx

    if white_idx is None:
        return

    for _ in range(3):
        updates = []
        for y in range(h):
            row_off = y * w
            for x in range(w):
                cur = grid[row_off + x]
                if cur != white_idx:
                    continue
                touches_bg = False
                same_white = 0
                neighbor_colors = Counter()
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        touches_bg = True
                        continue
                    nrow = ny * w
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= w:
                            touches_bg = True
                            continue
                        nc = grid[nrow + nx]
                        if nc == -1:
                            touches_bg = True
                        elif nc == white_idx:
                            same_white += 1
                        elif nc != dark_idx:
                            neighbor_colors[nc] += 1
                if touches_bg and same_white <= 4 and neighbor_colors:
                    best_c, best_cnt = neighbor_colors.most_common(1)[0]
                    if best_cnt >= 2:
                        updates.append((row_off + x, best_c))
        if not updates:
            break
        for pos, new_c in updates:
            grid[pos] = new_c


def clean_grid_majority(grid, w, h, passes=2, protected_indices=None):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        updates = []
        for y in range(1, h - 1):
            row_off = y * w
            for x in range(1, w - 1):
                cur = grid[row_off + x]
                if cur == -1 or cur in protected_indices:
                    continue
                same = 0
                counts = {}
                for dy in (-1, 0, 1):
                    nrow = (y + dy) * w
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = grid[nrow + x + dx]
                        if nc == cur:
                            same += 1
                        elif nc != -1:
                            counts[nc] = counts.get(nc, 0) + 1
                if same <= 2 and counts:
                    best_c = max(counts.items(), key=lambda kv: kv[1])
                    if best_c[1] >= 4:
                        updates.append((row_off + x, best_c[0]))
        if not updates:
            break
        for pos, new_c in updates:
            grid[pos] = new_c


def thicken_dark_lines_in_grid(grid, w, h, dark_indices):
    if not dark_indices:
        return
    dark_idx = next(iter(dark_indices))
    to_dark = []
    for y in range(1, h - 1):
        row_off = y * w
        for x in range(1, w - 1):
            cur = grid[row_off + x]
            if cur == -1 or cur in dark_indices:
                continue
            touches_bg = False
            dark_neighbors = 0
            for dy in (-1, 0, 1):
                nrow = (y + dy) * w
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nc = grid[nrow + x + dx]
                    if nc == -1:
                        touches_bg = True
                    elif nc in dark_indices:
                        dark_neighbors += 1
            if not touches_bg and dark_neighbors >= 2:
                to_dark.append(row_off + x)
    for pos in to_dark:
        grid[pos] = dark_idx


def dilate_mask_4(mask, w, h, grid=None, dark_indices=None):
    if dark_indices is None:
        dark_indices = set()
    out = bytearray(mask)
    for y in range(1, h - 1):
        row_off = y * w
        for x in range(1, w - 1):
            idx = row_off + x
            if mask[idx]:
                for nidx in (idx - 1, idx + 1, idx - w, idx + w):
                    if not out[nidx] and grid is not None:
                        nc = grid[nidx]
                        if nc != -1 and nc not in dark_indices:
                            out[nidx] = 1
    return out


def extract_contours_from_mask(mask, w, h):
    edges = {}
    for y in range(h):
        row_off = y * w
        for x in range(w):
            if mask[row_off + x]:
                if y == 0 or not mask[(y - 1) * w + x]:
                    edges.setdefault((x, y), []).append((x + 1, y))
                if x + 1 == w or not mask[row_off + x + 1]:
                    edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
                if y + 1 == h or not mask[(y + 1) * w + x]:
                    edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
                if x == 0 or not mask[row_off + x - 1]:
                    edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        nxt_list = edges[start]
        nxt = nxt_list.pop()
        if not nxt_list:
            del edges[start]
        poly = [start, nxt]
        cur = nxt
        prev = start
        guard = 0
        while cur != start and guard < 20000:
            guard += 1
            cands = edges.get(cur)
            if not cands:
                break
            if len(cands) == 1:
                chosen = cands.pop()
                del edges[cur]
            else:
                dx_in = cur[0] - prev[0]
                dy_in = cur[1] - prev[1]
                best_i = 0
                best_score = -999
                for i, pt in enumerate(cands):
                    dx_out = pt[0] - cur[0]
                    dy_out = pt[1] - cur[1]
                    cross = dx_in * dy_out - dy_in * dx_out
                    dot = dx_in * dx_out + dy_in * dy_out
                    score = 2 if cross < 0 else (1 if dot > 0 else 0)
                    if score > best_score:
                        best_score = score
                        best_i = i
                chosen = cands.pop(best_i)
                if not cands:
                    del edges[cur]
            poly.append(chosen)
            prev = cur
            cur = chosen
        if len(poly) >= 4:
            if poly[0] == poly[-1]:
                poly.pop()
            loops.append(poly)
    return loops


def simplify_collinear(pts):
    n = len(pts)
    if n < 3:
        return pts
    out = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) != 0:
            out.append(p1)
    return out if len(out) >= 3 else pts


def smooth_diagonal_stairs(pts, iterations=10):
    cur = [(float(x), float(y)) for x, y in pts]
    for _ in range(iterations):
        n = len(cur)
        if n < 4:
            break
        nxt = []
        for i in range(n):
            p_prev = cur[(i - 1) % n]
            p_curr = cur[i]
            p_next = cur[(i + 1) % n]
            v1x = p_prev[0] - p_curr[0]
            v1y = p_prev[1] - p_curr[1]
            v2x = p_next[0] - p_curr[0]
            v2y = p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 0 and l2 > 0:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.74:
                    nxt.append(p_curr)
                    continue
            nxt.append((
                0.25 * p_prev[0] + 0.50 * p_curr[0] + 0.25 * p_next[0],
                0.25 * p_prev[1] + 0.50 * p_curr[1] + 0.25 * p_next[1]
            ))
        cur = nxt
    return cur


def rdp_simplify_open(pts, epsilon):
    n = len(pts)
    if n <= 2:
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
        x1, y1 = pts[s]
        x2, y2 = pts[e]
        dx = x2 - x1
        dy = y2 - y1
        seg_len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        max_i = -1
        for i in range(s + 1, e):
            px, py = pts[i]
            if seg_len_sq == 0.0:
                d_sq = (px - x1) ** 2 + (py - y1) ** 2
            else:
                t = ((px - x1) * dx + (py - y1) * dy) / seg_len_sq
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                proj_x = x1 + t * dx
                proj_y = y1 + t * dy
                d_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d_sq > max_d_sq:
                max_d_sq = d_sq
                max_i = i
        if max_d_sq > eps_sq and max_i != -1:
            keep[max_i] = 1
            stack.append((s, max_i))
            stack.append((max_i, e))
    return [pts[i] for i in range(n) if keep[i]]


def rdp_closed(pts, epsilon):
    n = len(pts)
    if n <= 4:
        return pts
    half = n // 2
    p1 = rdp_simplify_open(pts[:half + 1], epsilon)
    p2 = rdp_simplify_open(pts[half:] + [pts[0]], epsilon)
    res = p1[:-1] + p2[:-1]
    return res if len(res) >= 3 else pts


def polygon_signed_area(pts):
    n = len(pts)
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area * 0.5


def make_lottie_shape_group(loops, rgb, scale_x, scale_y, off_x, off_y, round_digits=1, min_area=1.5):
    items = []
    for raw_poly in loops:
        poly = simplify_collinear(raw_poly)
        if abs(polygon_signed_area(poly)) < min_area:
            continue
        sm_poly = smooth_diagonal_stairs(poly, iterations=10)
        sim_poly = rdp_closed(sm_poly, epsilon=0.30)
        if len(sim_poly) < 3:
            continue
        verts = []
        for vx, vy in sim_poly:
            fx = round(vx * scale_x + off_x, round_digits)
            fy = round(vy * scale_y + off_y, round_digits)
            if round_digits == 0:
                fx = int(fx)
                fy = int(fy)
            verts.append([fx, fy])
        zeros = [[0, 0] for _ in verts]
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
    r_f = round(rgb[0] / 255.0, 3)
    g_f = round(rgb[1] / 255.0, 3)
    b_f = round(rgb[2] / 255.0, 3)
    items.append({
        "ty": "fl",
        "c": {"a": 0, "k": [r_f, g_f, b_f, 1]},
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


def vectorize_pil_image(im, palette, grid_size=225, epsilon=0.30, target_max=512.0, fixed_box=None, round_digits=1):
    im = im.convert("RGBA")
    box = fixed_box if fixed_box is not None else im.getbbox()
    if box is None:
        return []
    cropped = im.crop(box)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    fit_scale = min(target_max / float(cw), target_max / float(ch))
    out_w = cw * fit_scale
    out_h = ch * fit_scale
    off_x = (512.0 - out_w) * 0.5
    off_y = (512.0 - out_h) * 0.5

    g_scale = min(1.0, float(grid_size) / float(max(cw, ch)))
    gw = max(4, int(round(cw * g_scale)))
    gh = max(4, int(round(ch * g_scale)))
    small = cropped.resize((gw, gh), Image.Resampling.BILINEAR)

    scale_x = out_w / float(gw)
    scale_y = out_h / float(gh)

    grid = [-1] * (gw * gh)
    dark_indices = set()
    white_indices = set()
    for idx, c in enumerate(palette):
        if _rgb_lum(c) < 105:
            dark_indices.add(idx)
        elif c == (255, 255, 255):
            white_indices.add(idx)

    cache = {}
    for i, (r, g, b, a) in enumerate(small.getdata()):
        if a < 175:
            continue
        key = (r >> 2, g >> 2, b >> 2)
        c_idx = cache.get(key)
        if c_idx is None:
            best_i = 0
            best_d = 999999999
            for pi, pc in enumerate(palette):
                d = (r - pc[0]) ** 2 + (g - pc[1]) ** 2 + (b - pc[2]) ** 2
                if d < best_d:
                    best_d = d
                    best_i = pi
            c_idx = best_i
            cache[key] = c_idx
        grid[i] = c_idx

    clean_outer_fringe_colors(grid, gw, gh, palette)
    clean_grid_majority(grid, gw, gh, passes=2, protected_indices=dark_indices)
    thicken_dark_lines_in_grid(grid, gw, gh, dark_indices)

    shapes = []
    fg_mask = bytearray(gw * gh)
    for i, c_idx in enumerate(grid):
        if c_idx != -1:
            fg_mask[i] = 1

    base_rgb = (20, 20, 22)
    for di in dark_indices:
        base_rgb = palette[di]
        break

    base_loops = extract_contours_from_mask(fg_mask, gw, gh)
    base_grp = make_lottie_shape_group(base_loops, base_rgb, scale_x, scale_y, off_x, off_y, round_digits=round_digits, min_area=2.0)
    if base_grp:
        shapes.append(base_grp)

    color_counts = Counter(c for c in grid if c != -1 and c not in dark_indices)
    ordered_colors = [c for c, _ in color_counts.most_common()]

    for c_idx in ordered_colors:
        cmask = bytearray(gw * gh)
        for i, val in enumerate(grid):
            if val == c_idx:
                cmask[i] = 1
        cmask = dilate_mask_4(cmask, gw, gh, grid=grid, dark_indices=dark_indices)
        cloops = extract_contours_from_mask(cmask, gw, gh)
        cgrp = make_lottie_shape_group(cloops, palette[c_idx], scale_x, scale_y, off_x, off_y, round_digits=round_digits, min_area=1.5)
        if cgrp:
            shapes.append(cgrp)

    for di in dark_indices:
        dmask = bytearray(gw * gh)
        for y in range(1, gh - 1):
            row_off = y * gw
            for x in range(1, gw - 1):
                idx = row_off + x
                if grid[idx] == di:
                    touches_bg = False
                    for dy in (-1, 0, 1):
                        nrow = (y + dy) * gw
                        for dx in (-1, 0, 1):
                            if grid[nrow + x + dx] == -1:
                                touches_bg = True
                                break
                        if touches_bg:
                            break
                    if not touches_bg:
                        dmask[idx] = 1
        dloops = extract_contours_from_mask(dmask, gw, gh)
        dgrp = make_lottie_shape_group(dloops, palette[di], scale_x, scale_y, off_x, off_y, round_digits=round_digits, min_area=1.2)
        if dgrp:
            shapes.append(dgrp)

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

    shared_palette_14 = extract_clean_palette(frames, max_colors=14)
    shared_palette_10 = extract_clean_palette(frames, max_colors=10)
    shared_palette_8 = extract_clean_palette(frames, max_colors=8)

    presets = [
        (min(len(frames), 14), 225, shared_palette_14, 0.30, 1),
        (min(len(frames), 12), 205, shared_palette_14, 0.34, 1),
        (min(len(frames), 11), 190, shared_palette_10, 0.38, 0),
        (min(len(frames), 9), 175, shared_palette_10, 0.42, 0),
        (min(len(frames), 8), 160, shared_palette_8, 0.48, 0),
        (min(len(frames), 7), 142, shared_palette_8, 0.54, 0),
        (min(len(frames), 6), 120, shared_palette_8, 0.62, 0),
        (min(len(frames), 5), 98, shared_palette_8, 0.72, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, pal, eps, r_dig in presets:
        n_src = len(frames)
        if n_src > max_f:
            sub_frames = [frames[min(n_src - 1, int(((i + 0.5) * n_src) / float(max_f)))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        ticks_per_frame = max(1, int(round(total_frames / float(max(1, n_f)))))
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
                palette=pal,
                grid_size=grid_sz,
                epsilon=eps,
                target_max=target_max,
                fixed_box=fixed_box,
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


def build_static_image_tgs(im, effect_id):
    total_frames = 60 if effect_id == "none" else 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    im_clean = remove_solid_bg_if_opaque(im)
    pal_16 = extract_clean_palette([im_clean], max_colors=16)
    pal_12 = extract_clean_palette([im_clean], max_colors=12)

    presets = [
        (340, pal_16, 0.28, 1),
        (280, pal_16, 0.32, 1),
        (230, pal_12, 0.38, 0),
        (180, pal_12, 0.45, 0),
    ]

    best_tgs = None
    for grid_sz, pal, eps, r_dig in presets:
        shapes = vectorize_pil_image(
            im_clean,
            palette=pal,
            grid_size=grid_sz,
            epsilon=eps,
            target_max=target_max,
            fixed_box=None,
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


def _eval_prop_samples(prop, default_val):
    if not isinstance(prop, dict):
        return [default_val]
    if prop.get("a", 0) == 0:
        v = prop.get("k", default_val)
        return [v] if v is not None else [default_val]
    kfs = prop.get("k")
    if not isinstance(kfs, list) or not kfs:
        return [default_val]
    vals = []
    for kf in kfs:
        if isinstance(kf, dict):
            if "s" in kf and kf["s"] is not None:
                vals.append(kf["s"])
            if "e" in kf and kf["e"] is not None:
                vals.append(kf["e"])
    return vals if vals else [default_val]


def _mat_mul(m1, m2):
    a1, b1, c1, d1, tx1, ty1 = m1
    a2, b2, c2, d2, tx2, ty2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * tx2 + c1 * ty2 + tx1,
        b1 * tx2 + d1 * ty2 + ty1,
    )


def _mat_apply(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _tr_to_matrices(ks):
    if not isinstance(ks, dict):
        return [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    p_list = _eval_prop_samples(ks.get("p"), [0.0, 0.0])
    a_list = _eval_prop_samples(ks.get("a"), [0.0, 0.0])
    s_list = _eval_prop_samples(ks.get("s"), [100.0, 100.0])
    r_list = _eval_prop_samples(ks.get("r"), 0.0)

    n_samples = max(len(p_list), len(a_list), len(s_list), len(r_list))
    mats = []
    for i in range(n_samples):
        p = p_list[min(i, len(p_list) - 1)]
        a = a_list[min(i, len(a_list) - 1)]
        s = s_list[min(i, len(s_list) - 1)]
        r = r_list[min(i, len(r_list) - 1)]

        px = float(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 1 else 0.0
        py = float(p[1]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
        ax = float(a[0]) if isinstance(a, (list, tuple)) and len(a) >= 1 else 0.0
        ay = float(a[1]) if isinstance(a, (list, tuple)) and len(a) >= 2 else 0.0
        sx = (float(s[0]) / 100.0) if isinstance(s, (list, tuple)) and len(s) >= 1 else 1.0
        sy = (float(s[1]) / 100.0) if isinstance(s, (list, tuple)) and len(s) >= 2 else 1.0
        ang = math.radians(float(r[0]) if isinstance(r, (list, tuple)) and r else float(r or 0.0))

        cos_a = math.cos(ang)
        sin_a = math.sin(ang)

        m_t1 = (1.0, 0.0, 0.0, 1.0, -ax, -ay)
        m_s = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        m_r = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
        m_t2 = (1.0, 0.0, 0.0, 1.0, px, py)

        m = _mat_mul(m_s, m_t1)
        m = _mat_mul(m_r, m)
        m = _mat_mul(m_t2, m)
        mats.append(m)
    return mats


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    if not isinstance(layers, list):
        return None
    by_ind = {}
    for lyr in layers:
        if isinstance(lyr, dict) and "ind" in lyr:
            by_ind[lyr["ind"]] = lyr

    def layer_chain_mats(lyr):
        chain = []
        cur = lyr
        seen = set()
        while isinstance(cur, dict):
            ind = cur.get("ind")
            if ind is not None:
                if ind in seen:
                    break
                seen.add(ind)
            chain.append(cur)
            p_ind = cur.get("parent")
            cur = by_ind.get(p_ind) if p_ind is not None else None
        chain.reverse()
        mats = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
        for item in chain:
            l_mats = _tr_to_matrices(item.get("ks", {}))
            next_mats = []
            for m_parent in mats[-4:]:
                for m_cur in l_mats[:4]:
                    next_mats.append(_mat_mul(m_parent, m_cur))
            mats = next_mats[:8]
        return mats

    pts = []

    def walk_items(items, cur_mats):
        if not isinstance(items, list):
            return
        local_mats = cur_mats
        for it in reversed(items):
            if isinstance(it, dict) and it.get("ty") == "tr":
                tr_mats = _tr_to_matrices(it)
                next_m = []
                for mp in cur_mats[:4]:
                    for mc in tr_mats[:4]:
                        next_m.append(_mat_mul(mp, mc))
                local_mats = next_m[:8]
                break

        for it in items:
            if not isinstance(it, dict):
                continue
            ty = it.get("ty")
            if ty == "gr":
                walk_items(it.get("it", []), local_mats)
            elif ty == "sh":
                ks = it.get("ks", {})
                samples = _eval_prop_samples(ks, None)
                for sp in samples:
                    if isinstance(sp, dict) and isinstance(sp.get("v"), list):
                        for vx, vy in sp["v"]:
                            for m in local_mats:
                                pts.append(_mat_apply(m, float(vx), float(vy)))
            elif ty == "rc":
                p_vals = _eval_prop_samples(it.get("p"), [0.0, 0.0])
                s_vals = _eval_prop_samples(it.get("s"), [0.0, 0.0])
                for pv in p_vals:
                    for sv in s_vals:
                        px, py = float(pv[0]), float(pv[1])
                        hw, hh = float(sv[0]) * 0.5, float(sv[1]) * 0.5
                        for cx, cy in ((px - hw, py - hh), (px + hw, py - hh), (px + hw, py + hh), (px - hw, py + hh)):
                            for m in local_mats:
                                pts.append(_mat_apply(m, cx, cy))
            elif ty == "el":
                p_vals = _eval_prop_samples(it.get("p"), [0.0, 0.0])
                s_vals = _eval_prop_samples(it.get("s"), [0.0, 0.0])
                for pv in p_vals:
                    for sv in s_vals:
                        px, py = float(pv[0]), float(pv[1])
                        rx, ry = float(sv[0]) * 0.5, float(sv[1]) * 0.5
                        for cx, cy in ((px - rx, py - ry), (px + rx, py - ry), (px + rx, py + ry), (px - rx, py + ry)):
                            for m in local_mats:
                                pts.append(_mat_apply(m, cx, cy))

    for lyr in layers:
        if not isinstance(lyr, dict) or lyr.get("ty") != 4:
            continue
        lm = layer_chain_mats(lyr)
        walk_items(lyr.get("shapes", []), lm)

    if len(pts) < 3:
        return None
    min_x = min(p[0] for p in pts)
    max_x = max(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    max_y = max(p[1] for p in pts)
    if max_x - min_x < 2.0 or max_y - min_y < 2.0:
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


def generate_tgs(src_tuple, effect_id="none"):
    if not isinstance(src_tuple, (tuple, list)) or len(src_tuple) < 2:
        raise ValueError("Некорректные данные исходного файла.")
    kind = src_tuple[0]
    if kind == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id)
    if kind == "gif_frames":
        frames = src_tuple[1]
        total_frames = src_tuple[2] if len(src_tuple) >= 3 else max(15, min(180, len(frames) * 5))
        return build_animated_gif_tgs(frames, total_frames, effect_id)
    if kind == "image":
        return build_static_image_tgs(src_tuple[1], effect_id)
    raise ValueError(f"Неизвестный тип данных: {kind}")
