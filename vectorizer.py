import io
import json
import gzip
import math
import zipfile
from collections import Counter
from PIL import Image, ImageSequence, ImageFilter
from effects import build_keyframes

try:
    import imageio.v3 as iio
except Exception:
    iio = None

try:
    import cairosvg
except Exception:
    cairosvg = None


def rasterize_svg_if_needed(raw_bytes):
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:1024].lower()):
        if cairosvg is None:
            raise RuntimeError("Для SVG требуется библиотека cairosvg.")
        return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    return raw_bytes


def remove_solid_bg_if_opaque(im):
    rgba = im.convert("RGBA")
    w, h = rgba.size
    if w < 4 or h < 4:
        return rgba
    px = list(rgba.getdata())
    n = len(px)

    border_indices = []
    for x in range(w):
        border_indices.append(x)
        border_indices.append((h - 1) * w + x)
    for y in range(1, h - 1):
        border_indices.append(y * w)
        border_indices.append(y * w + (w - 1))

    transparent_border = sum(1 for i in border_indices if px[i][3] < 40)
    if transparent_border > len(border_indices) * 0.45:
        return rgba

    corners = [0, w - 1, (h - 1) * w, (h - 1) * w + (w - 1)]
    opaque_corners = [(px[i][0], px[i][1], px[i][2]) for i in corners if px[i][3] >= 180]
    if not opaque_corners:
        return rgba

    quant_corners = [(r >> 3, g >> 3, b >> 3) for r, g, b in opaque_corners]
    bg_q, cnt = Counter(quant_corners).most_common(1)[0]
    if cnt < 2:
        return rgba

    bg_samples = [c for c, q in zip(opaque_corners, quant_corners) if q == bg_q]
    bg_r = sum(c[0] for c in bg_samples) // len(bg_samples)
    bg_g = sum(c[1] for c in bg_samples) // len(bg_samples)
    bg_b = sum(c[2] for c in bg_samples) // len(bg_samples)

    visited = bytearray(n)
    stack = []
    for idx in border_indices:
        r, g, b, a = px[idx]
        if a < 40:
            visited[idx] = 1
            stack.append(idx)
        elif abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b) <= 52:
            visited[idx] = 1
            stack.append(idx)

    if len(stack) < len(border_indices) * 0.35:
        return rgba

    while stack:
        curr = stack.pop()
        cx = curr % w
        cy = curr // w
        if cx > 0:
            nb = curr - 1
            if not visited[nb]:
                r, g, b, a = px[nb]
                if a < 40 or abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b) <= 52:
                    visited[nb] = 1
                    stack.append(nb)
        if cx + 1 < w:
            nb = curr + 1
            if not visited[nb]:
                r, g, b, a = px[nb]
                if a < 40 or abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b) <= 52:
                    visited[nb] = 1
                    stack.append(nb)
        if cy > 0:
            nb = curr - w
            if not visited[nb]:
                r, g, b, a = px[nb]
                if a < 40 or abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b) <= 52:
                    visited[nb] = 1
                    stack.append(nb)
        if cy + 1 < h:
            nb = curr + w
            if not visited[nb]:
                r, g, b, a = px[nb]
                if a < 40 or abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b) <= 52:
                    visited[nb] = 1
                    stack.append(nb)

    if sum(visited) < n * 0.04:
        return rgba

    new_px = [(0, 0, 0, 0) if visited[i] else px[i] for i in range(n)]
    out = Image.new("RGBA", (w, h))
    out.putdata(new_px)
    return out


def extract_animation_frames(raw_bytes, is_video=False, max_frames=24):
    frames = []
    durations = []

    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            for frame in ImageSequence.Iterator(im):
                fr = remove_solid_bg_if_opaque(frame.convert("RGBA"))
                frames.append(fr)
                dur = frame.info.get("duration", 60)
                if not dur or dur < 15:
                    dur = 60
                durations.append(int(dur))
                if len(frames) >= 120:
                    break
        except Exception:
            frames = []

    if not frames and iio is not None:
        try:
            meta = {}
            try:
                meta = iio.immeta(raw_bytes, plugin="pyav")
            except Exception:
                meta = {}
            fps = float(meta.get("fps") or 25.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            step_ms = max(16, int(round(1000.0 / fps)))

            for arr in iio.imiter(raw_bytes, plugin="pyav"):
                fr = remove_solid_bg_if_opaque(Image.fromarray(arr).convert("RGBA"))
                frames.append(fr)
                durations.append(step_ms)
                if len(frames) >= 120:
                    break
        except Exception:
            frames = []

    if not frames:
        raise ValueError("Не удалось извлечь кадры анимации.")

    if len(frames) > max_frames:
        total_dur_ms = sum(durations)
        step = len(frames) / float(max_frames)
        sampled = []
        for i in range(max_frames):
            idx = min(len(frames) - 1, int((i + 0.5) * step))
            sampled.append(frames[idx])
        frames = sampled
        per_frame_ms = max(20.0, total_dur_ms / float(len(frames)))
        durations = [int(round(per_frame_ms))] * len(frames)

    total_ms = max(180, min(3000, sum(durations)))
    total_frames = max(12, min(180, int(round(total_ms * 60.0 / 1000.0))))
    return frames, total_frames


def extract_clean_palette(im_rgba, max_colors=15, include_extra_images=None):
    all_imgs = [im_rgba] + (include_extra_images or [])
    sample_pixels = []
    dark_rgbs = []
    white_rgbs = []
    vivid_rgbs = []

    for img in all_imgs:
        w, h = img.size
        px = list(img.getdata())
        visited_outer = bytearray(w * h)
        for y in range(h):
            row = y * w
            for x in range(w):
                idx = row + x
                if px[idx][3] < 40:
                    visited_outer[idx] = 1
                elif x == 0 or y == 0 or x == w - 1 or y == h - 1:
                    if px[idx][3] < 190:
                        visited_outer[idx] = 1

        step = max(1, (w * h) // 14000)
        for idx in range(0, w * h, step):
            r, g, b, a = px[idx]
            if a < 175:
                continue
            x = idx % w
            y = idx // w
            near_trans = False
            if x > 0 and px[idx - 1][3] < 40:
                near_trans = True
            elif x + 1 < w and px[idx + 1][3] < 40:
                near_trans = True
            elif y > 0 and px[idx - w][3] < 40:
                near_trans = True
            elif y + 1 < h and px[idx + w][3] < 40:
                near_trans = True
            if near_trans and a < 235:
                continue

            lum = 0.299 * r + 0.587 * g + 0.114 * b
            mx = max(r, g, b)
            mn = min(r, g, b)
            sat = (mx - mn) / float(mx) if mx > 0 else 0.0

            if lum < 92:
                dark_rgbs.append((r, g, b))
            elif lum >= 220 and sat < 0.16:
                white_rgbs.append((r, g, b))
            else:
                sample_pixels.append((r, g, b))
                if sat > 0.42 and mx > 90:
                    vivid_rgbs.append((r, g, b))

    palette = []

    if dark_rgbs:
        dr = sum(c[0] for c in dark_rgbs) // len(dark_rgbs)
        dg = sum(c[1] for c in dark_rgbs) // len(dark_rgbs)
        db = sum(c[2] for c in dark_rgbs) // len(dark_rgbs)
        c_val = max(16, min(42, int(0.299 * dr + 0.587 * dg + 0.114 * db)))
        palette.append((c_val, c_val, min(255, c_val + 2)))

    if white_rgbs:
        palette.append((255, 255, 255))

    if vivid_rgbs:
        q_v = Image.new("RGB", (len(vivid_rgbs), 1))
        q_v.putdata(vivid_rgbs)
        q_v = q_v.quantize(colors=min(6, max(1, len(vivid_rgbs))), method=Image.Quantize.MEDIANCUT)
        vp = q_v.getpalette() or []
        for idx_c, _ in sorted(q_v.getcolors() or [], key=lambda x: -x[0]):
            c = (vp[idx_c * 3], vp[idx_c * 3 + 1], vp[idx_c * 3 + 2])
            if all((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2 > 420 for p in palette):
                palette.append(c)

    if sample_pixels:
        q_im = Image.new("RGB", (len(sample_pixels), 1))
        q_im.putdata(sample_pixels)
        q_colors = min(56, max(4, max_colors * 4))
        q_im = q_im.quantize(colors=q_colors, method=Image.Quantize.MEDIANCUT)
        raw_pal = q_im.getpalette() or []
        counts = sorted(q_im.getcolors() or [], key=lambda x: -x[0])

        for idx_c, _ in counts:
            if len(palette) >= max_colors:
                break
            c = (raw_pal[idx_c * 3], raw_pal[idx_c * 3 + 1], raw_pal[idx_c * 3 + 2])
            if all((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2 > 360 for p in palette):
                palette.append(c)

    if not palette:
        palette = [(30, 30, 32)]
    return palette[:max_colors]


def build_shared_palette(frames, max_colors=15):
    return extract_clean_palette(frames[0], max_colors=max_colors, include_extra_images=frames[1:])


def clean_outer_fringe_colors(grid, palette, passes=2):
    h = len(grid)
    w = len(grid[0]) if h else 0
    if w < 3 or h < 3:
        return grid

    is_light_or_muted = []
    for r, g, b in palette:
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx) if mx > 0 else 0.0
        is_light_or_muted.append(lum > 185 and sat < 0.35)

    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        changed = False
        for y in range(h):
            row = grid[y]
            for x in range(w):
                c = row[x]
                if c < 0 or not is_light_or_muted[c]:
                    continue

                touches_bg = False
                same_cnt = 0
                other_counts = {}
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
                        else:
                            other_counts[nc] = other_counts.get(nc, 0) + 1

                if touches_bg and same_cnt <= 3 and other_counts:
                    best_other, best_cnt = max(other_counts.items(), key=lambda item: item[1])
                    if best_cnt >= 2 and not is_light_or_muted[best_other]:
                        new_grid[y][x] = best_other
                        changed = True
        grid = new_grid
        if not changed:
            break
    return grid


def clean_grid_majority(grid, passes=2, protected_indices=None):
    h = len(grid)
    w = len(grid[0]) if h else 0
    if w < 3 or h < 3:
        return grid
    protected = protected_indices or set()

    for _ in range(passes):
        new_grid = [row[:] for row in grid]
        changed = False
        for y in range(1, h - 1):
            row_m = grid[y - 1]
            row_0 = grid[y]
            row_p = grid[y + 1]
            for x in range(1, w - 1):
                c = row_0[x]
                if c < 0 or c in protected:
                    continue
                nbs = (
                    row_m[x - 1], row_m[x], row_m[x + 1],
                    row_0[x - 1],           row_0[x + 1],
                    row_p[x - 1], row_p[x], row_p[x + 1],
                )
                same = 0
                counts = {}
                for idx_n, nb in enumerate(nbs):
                    if nb < 0:
                        continue
                    wt = 2 if idx_n in (1, 3, 4, 6) else 1
                    if nb == c:
                        same += wt
                    else:
                        counts[nb] = counts.get(nb, 0) + wt
                if same <= 2 and counts:
                    best_c, best_w = max(counts.items(), key=lambda item: item[1])
                    if best_w >= 6:
                        new_grid[y][x] = best_c
                        changed = True
        grid = new_grid
        if not changed:
            break
    return grid


def thicken_dark_lines_in_grid(grid, dark_indices):
    if not dark_indices:
        return grid
    h = len(grid)
    w = len(grid[0]) if h else 0
    if w < 3 or h < 3:
        return grid

    new_grid = [row[:] for row in grid]
    for y in range(1, h - 1):
        row_m = grid[y - 1]
        row_0 = grid[y]
        row_p = grid[y + 1]
        for x in range(1, w - 1):
            c = row_0[x]
            if c < 0 or c in dark_indices:
                continue
            dark_nb = None
            dark_nbs = 0
            for nb in (row_m[x], row_p[x], row_0[x - 1], row_0[x + 1]):
                if nb in dark_indices:
                    dark_nb = nb
                    dark_nbs += 1
            if dark_nb is not None and dark_nbs >= 1:
                if row_m[x - 1] >= 0 and row_m[x + 1] >= 0 and row_p[x - 1] >= 0 and row_p[x + 1] >= 0:
                    has_line_continuity = (
                        (row_m[x] in dark_indices and (row_m[x - 1] in dark_indices or row_m[x + 1] in dark_indices)) or
                        (row_p[x] in dark_indices and (row_p[x - 1] in dark_indices or row_p[x + 1] in dark_indices)) or
                        (row_0[x - 1] in dark_indices and (row_m[x - 1] in dark_indices or row_p[x - 1] in dark_indices)) or
                        (row_0[x + 1] in dark_indices and (row_m[x + 1] in dark_indices or row_p[x + 1] in dark_indices))
                    )
                    if has_line_continuity:
                        new_grid[y][x] = dark_nb
    return new_grid


def dilate_mask_4(mask, allowed_mask):
    h = len(mask)
    w = len(mask[0]) if h else 0
    out = [row[:] for row in mask]
    for y in range(h):
        row = mask[y]
        arow = allowed_mask[y]
        for x in range(w):
            if row[x]:
                if x > 0 and arow[x - 1]:
                    out[y][x - 1] = 1
                if x + 1 < w and arow[x + 1]:
                    out[y][x + 1] = 1
                if y > 0 and allowed_mask[y - 1][x]:
                    out[y - 1][x] = 1
                if y + 1 < h and allowed_mask[y + 1][x]:
                    out[y + 1][x] = 1
    return out


def extract_loops_from_mask(mask, min_area=3):
    h = len(mask)
    w = len(mask[0]) if h else 0
    visited = [[False] * w for _ in range(h)]
    loops = []

    for sy in range(h):
        mrow = mask[sy]
        vrow = visited[sy]
        for sx in range(w):
            if not mrow[sx] or vrow[sx]:
                continue
            comp = []
            stack = [(sx, sy)]
            vrow[sx] = True
            while stack:
                cx, cy = stack.pop()
                comp.append((cx, cy))
                if cx > 0 and mask[cy][cx - 1] and not visited[cy][cx - 1]:
                    visited[cy][cx - 1] = True
                    stack.append((cx - 1, cy))
                if cx + 1 < w and mask[cy][cx + 1] and not visited[cy][cx + 1]:
                    visited[cy][cx + 1] = True
                    stack.append((cx + 1, cy))
                if cy > 0 and mask[cy - 1][cx] and not visited[cy - 1][cx]:
                    visited[cy - 1][cx] = True
                    stack.append((cx, cy - 1))
                if cy + 1 < h and mask[cy + 1][cx] and not visited[cy + 1][cx]:
                    visited[cy + 1][cx] = True
                    stack.append((cx, cy + 1))

            if len(comp) < min_area:
                continue

            next_map = {}
            for x, y in comp:
                if y == 0 or not mask[y - 1][x]:
                    next_map.setdefault((x, y), []).append((x + 1, y))
                if x + 1 == w or not mask[y][x + 1]:
                    next_map.setdefault((x + 1, y), []).append((x + 1, y + 1))
                if y + 1 == h or not mask[y + 1][x]:
                    next_map.setdefault((x + 1, y + 1), []).append((x, y + 1))
                if x == 0 or not mask[y][x - 1]:
                    next_map.setdefault((x, y + 1), []).append((x, y))

            used_edges = set()
            for start_pt, targets in next_map.items():
                for tgt in targets:
                    if (start_pt, tgt) in used_edges:
                        continue
                    poly = [start_pt]
                    curr = tgt
                    prev = start_pt
                    used_edges.add((prev, curr))
                    steps = 0
                    max_steps = len(comp) * 4 + 16
                    while curr != start_pt and steps < max_steps:
                        poly.append(curr)
                        steps += 1
                        nxts = next_map.get(curr, [])
                        if not nxts:
                            break
                        chosen = None
                        if len(nxts) == 1:
                            chosen = nxts[0]
                        else:
                            vx = curr[0] - prev[0]
                            vy = curr[1] - prev[1]
                            best_score = -99
                            for cand in nxts:
                                if (curr, cand) in used_edges:
                                    continue
                                ux = cand[0] - curr[0]
                                uy = cand[1] - curr[1]
                                cross = vx * uy - vy * ux
                                dot = vx * ux + vy * uy
                                score = 2 if cross > 0 else (1 if dot > 0 else 0)
                                if score > best_score:
                                    best_score = score
                                    chosen = cand
                        if chosen is None:
                            break
                        used_edges.add((curr, chosen))
                        prev = curr
                        curr = chosen
                    if len(poly) >= 3:
                        loops.append(poly)
    return loops


def smooth_diagonal_stairs(poly, iterations=12):
    pts = list(poly)
    n = len(pts)
    if n < 5:
        return pts

    sharp = set()
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1x = p_curr[0] - p_prev[0]
        v1y = p_curr[1] - p_prev[1]
        v2x = p_next[0] - p_curr[0]
        v2y = p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 > 0 and l2 > 0:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a < -0.74:
                sharp.add(i)

    for _ in range(iterations):
        nxt = []
        for i in range(n):
            if i in sharp:
                nxt.append(pts[i])
            else:
                p_prev = pts[(i - 1) % n]
                p_curr = pts[i]
                p_next = pts[(i + 1) % n]
                nx = 0.23 * p_prev[0] + 0.54 * p_curr[0] + 0.23 * p_next[0]
                ny = 0.23 * p_prev[1] + 0.54 * p_curr[1] + 0.23 * p_next[1]
                nxt.append((nx, ny))
        pts = nxt
    return pts


def rdp_simplify(pts, epsilon):
    n = len(pts)
    if n <= 3:
        return pts
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    eps_sq = epsilon * epsilon
    stack = [(0, n - 1)]

    while stack:
        s_idx, e_idx = stack.pop()
        if e_idx <= s_idx + 1:
            continue
        ax, ay = pts[s_idx]
        bx, by = pts[e_idx]
        dx = bx - ax
        dy = by - ay
        len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        far_idx = -1

        for i in range(s_idx + 1, e_idx):
            px, py = pts[i]
            if len_sq == 0.0:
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


def simplify_closed_loop(poly, epsilon):
    n = len(poly)
    if n <= 4:
        return poly
    max_d = -1.0
    split_idx = 0
    x0, y0 = poly[0]
    for i in range(1, n):
        d = (poly[i][0] - x0) ** 2 + (poly[i][1] - y0) ** 2
        if d > max_d:
            max_d = d
            split_idx = i
    if split_idx == 0:
        return poly
    part1 = rdp_simplify(poly[:split_idx + 1], epsilon)
    part2 = rdp_simplify(poly[split_idx:] + [poly[0]], epsilon)
    res = part1[:-1] + part2[:-1]
    return res if len(res) >= 3 else poly


def make_lottie_shape_group(loops, rgb, scale, off_x, off_y, round_digits=1):
    items = []
    for poly in loops:
        verts = []
        for vx, vy in poly:
            fx = vx * scale + off_x
            fy = vy * scale + off_y
            if round_digits == 0:
                verts.append([int(round(fx)), int(round(fy))])
            else:
                verts.append([round(fx, round_digits), round(fy, round_digits)])
        zeros = [[0, 0]] * len(verts)
        items.append({
            "ty": "sh",
            "ks": {
                "a": 0,
                "k": {"i": zeros, "o": zeros, "v": verts, "c": True}
            }
        })
    items.append({
        "ty": "fl",
        "c": {"a": 0, "k": [round(rgb[0] / 255.0, 3), round(rgb[1] / 255.0, 3), round(rgb[2] / 255.0, 3), 1]},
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
    im_rgba,
    grid_size=280,
    max_colors=15,
    epsilon=0.32,
    target_max=512.0,
    fixed_box=None,
    smooth_iters=12,
    passes=2,
    shared_palette=None,
    round_digits=1
):
    bbox = fixed_box if fixed_box is not None else im_rgba.getbbox()
    if bbox:
        im_rgba = im_rgba.crop(bbox)

    cw, ch = im_rgba.size
    if cw == 0 or ch == 0:
        return []

    if cw >= ch:
        gw = grid_size
        gh = max(16, int(round(grid_size * ch / float(cw))))
    else:
        gh = grid_size
        gw = max(16, int(round(grid_size * cw / float(ch))))

    small = im_rgba.resize((gw, gh), Image.Resampling.BILINEAR)
    palette = shared_palette if shared_palette is not None else extract_clean_palette(im_rgba, max_colors=max_colors)

    pixels = list(small.getdata())
    grid = [[-1] * gw for _ in range(gh)]

    for y in range(gh):
        row_offset = y * gw
        grow = grid[y]
        for x in range(gw):
            r, g, b, a = pixels[row_offset + x]
            if a < 175:
                continue
            near_empty = False
            if x > 0 and pixels[row_offset + x - 1][3] < 40:
                near_empty = True
            elif x + 1 < gw and pixels[row_offset + x + 1][3] < 40:
                near_empty = True
            elif y > 0 and pixels[row_offset - gw + x][3] < 40:
                near_empty = True
            elif y + 1 < gh and pixels[row_offset + gw + x][3] < 40:
                near_empty = True
            if near_empty and a < 218:
                continue

            best_i = 0
            best_d = 10**9
            for i, (pr, pg, pb) in enumerate(palette):
                d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            grow[x] = best_i

    grid = clean_outer_fringe_colors(grid, palette, passes=2)

    dark_pal_indices = set()
    white_pal_indices = set()
    for i, (pr, pg, pb) in enumerate(palette):
        lum = 0.299 * pr + 0.587 * pg + 0.114 * pb
        mx = max(pr, pg, pb)
        mn = min(pr, pg, pb)
        sat = (mx - mn) / float(mx) if mx > 0 else 0.0
        if lum < 95:
            dark_pal_indices.add(i)
        elif lum >= 220 and sat < 0.16:
            white_pal_indices.add(i)

    grid = clean_grid_majority(grid, passes=passes, protected_indices=dark_pal_indices)
    grid = thicken_dark_lines_in_grid(grid, dark_pal_indices)

    color_counts = Counter()
    for row in grid:
        for c in row:
            if c >= 0:
                color_counts[c] += 1

    if not color_counts:
        return []

    scale = target_max / float(max(gw, gh))
    off_x = (512.0 - gw * scale) / 2.0
    off_y = (512.0 - gh * scale) / 2.0
    min_area = max(3, int((gw * gh) * 0.00010))

    shapes = []

    if dark_pal_indices:
        dark_rgb = palette[min(dark_pal_indices)]
        all_fg_mask = [[1 if grid[y][x] >= 0 else 0 for x in range(gw)] for y in range(gh)]
        fg_loops = []
        for raw_poly in extract_loops_from_mask(all_fg_mask, min_area=min_area):
            sm_poly = smooth_diagonal_stairs(raw_poly, iterations=smooth_iters)
            sp_poly = simplify_closed_loop(sm_poly, epsilon)
            if len(sp_poly) >= 3:
                fg_loops.append(sp_poly)
        if fg_loops:
            shapes.append(make_lottie_shape_group(fg_loops, dark_rgb, scale, off_x, off_y, round_digits=round_digits))

    non_dark_colors = [c_idx for c_idx, _ in color_counts.most_common() if c_idx not in dark_pal_indices]
    for c_idx in non_dark_colors:
        mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        allowed = [[1 if (grid[y][x] >= 0 and grid[y][x] != c_idx and grid[y][x] not in dark_pal_indices) else 0 for x in range(gw)] for y in range(gh)]
        mask = dilate_mask_4(mask, allowed)
        color_loops = []
        for raw_poly in extract_loops_from_mask(mask, min_area=min_area):
            sm_poly = smooth_diagonal_stairs(raw_poly, iterations=smooth_iters)
            sp_poly = simplify_closed_loop(sm_poly, epsilon)
            if len(sp_poly) >= 3:
                color_loops.append(sp_poly)
        if color_loops:
            shapes.append(make_lottie_shape_group(color_loops, palette[c_idx], scale, off_x, off_y, round_digits=round_digits))

    if len(dark_pal_indices) > 1:
        for c_idx in sorted(dark_pal_indices)[1:]:
            if color_counts[c_idx] < min_area:
                continue
            mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
            color_loops = []
            for raw_poly in extract_loops_from_mask(mask, min_area=min_area):
                sm_poly = smooth_diagonal_stairs(raw_poly, iterations=smooth_iters)
                sp_poly = simplify_closed_loop(sm_poly, epsilon)
                if len(sp_poly) >= 3:
                    color_loops.append(sp_poly)
            if color_loops:
                shapes.append(make_lottie_shape_group(color_loops, palette[c_idx], scale, off_x, off_y, round_digits=round_digits))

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

    shared_pal_15 = build_shared_palette(frames, max_colors=15)
    shared_pal_12 = build_shared_palette(frames, max_colors=12)
    shared_pal_9 = build_shared_palette(frames, max_colors=9)
    shared_pal_7 = build_shared_palette(frames, max_colors=7)

    presets = [
        (min(len(frames), 14), 220, 15, 0.34, 1, shared_pal_15),
        (min(len(frames), 12), 195, 15, 0.38, 1, shared_pal_15),
        (min(len(frames), 10), 170, 12, 0.42, 0, shared_pal_12),
        (min(len(frames), 8),  145, 12, 0.46, 0, shared_pal_12),
        (min(len(frames), 7),  125, 9,  0.52, 0, shared_pal_9),
        (min(len(frames), 6),  105, 9,  0.58, 0, shared_pal_9),
        (min(len(frames), 5),  90,  7,  0.65, 0, shared_pal_7),
    ]

    best_tgs = None
    for max_f, grid_sz, max_c, eps, r_dig, s_pal in presets:
        if len(frames) > max_f:
            step = len(frames) / float(max_f)
            sub_frames = [frames[min(len(frames) - 1, int((i + 0.5) * step))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        ticks_per_frame = max(1, int(round(total_frames / float(n_f))))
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
                max_colors=max_c,
                epsilon=eps,
                target_max=target_max,
                fixed_box=fixed_box,
                smooth_iters=11,
                passes=2,
                shared_palette=s_pal,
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
    if prop.get("a") == 1 and isinstance(val, list):
        out = []
        for kf in val:
            if isinstance(kf, dict):
                if "s" in kf:
                    out.append(kf["s"])
                if "e" in kf:
                    out.append(kf["e"])
        return out
    return [val] if val is not None else []


def _mat_mul(m1, m2):
    return [
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    ]


def _apply_mat(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _layer_local_matrices(ks):
    if not isinstance(ks, dict):
        return [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    p_vals = [v for v in _extract_kf_values(ks.get("p")) if isinstance(v, list) and len(v) >= 2] or [[0.0, 0.0]]
    a_vals = [v for v in _extract_kf_values(ks.get("a")) if isinstance(v, list) and len(v) >= 2] or [[0.0, 0.0]]
    s_vals = [v for v in _extract_kf_values(ks.get("s")) if isinstance(v, list) and len(v) >= 2] or [[100.0, 100.0]]
    r_raw = _extract_kf_values(ks.get("r"))
    r_vals = []
    for rv in r_raw:
        if isinstance(rv, (int, float)):
            r_vals.append(float(rv))
        elif isinstance(rv, list) and rv:
            r_vals.append(float(rv[0]))
    if not r_vals:
        r_vals = [0.0]

    n_states = max(len(p_vals), len(a_vals), len(s_vals), len(r_vals))
    mats = []
    for i in range(n_states):
        px, py = p_vals[min(i, len(p_vals) - 1)][:2]
        ax, ay = a_vals[min(i, len(a_vals) - 1)][:2]
        sx, sy = s_vals[min(i, len(s_vals) - 1)][:2]
        deg = r_vals[min(i, len(r_vals) - 1)]
        rad = math.radians(deg)
        cs = math.cos(rad)
        sn = math.sin(rad)
        sx_f = sx / 100.0
        sy_f = sy / 100.0
        m = [
            cs * sx_f,
            sn * sx_f,
            -sn * sy_f,
            cs * sy_f,
            px - (cs * sx_f * ax - sn * sy_f * ay),
            py - (sn * sx_f * ax + cs * sy_f * ay),
        ]
        mats.append(m)
    return mats


def _collect_shape_local_points(items, out_pts):
    if not isinstance(items, list):
        return
    for it in items:
        if not isinstance(it, dict):
            continue
        ty = it.get("ty")
        if ty == "gr":
            sub_items = it.get("it", [])
            tr_item = next((x for x in sub_items if isinstance(x, dict) and x.get("ty") == "tr"), None)
            sub_pts = []
            _collect_shape_local_points(sub_items, sub_pts)
            if tr_item and sub_pts:
                for m in _layer_local_matrices(tr_item):
                    for x, y in sub_pts:
                        out_pts.append(_apply_mat(m, x, y))
            else:
                out_pts.extend(sub_pts)
        elif ty == "sh":
            for v_obj in _extract_kf_values(it.get("ks")):
                if isinstance(v_obj, dict):
                    verts = v_obj.get("v", [])
                    in_t = v_obj.get("i", [])
                    out_t = v_obj.get("o", [])
                    for idx_v, pt in enumerate(verts):
                        if isinstance(pt, list) and len(pt) >= 2:
                            vx, vy = float(pt[0]), float(pt[1])
                            out_pts.append((vx, vy))
                            if idx_v < len(in_t) and isinstance(in_t[idx_v], list) and len(in_t[idx_v]) >= 2:
                                out_pts.append((vx + float(in_t[idx_v][0]), vy + float(in_t[idx_v][1])))
                            if idx_v < len(out_t) and isinstance(out_t[idx_v], list) and len(out_t[idx_v]) >= 2:
                                out_pts.append((vx + float(out_t[idx_v][0]), vy + float(out_t[idx_v][1])))
        elif ty in ("rc", "el"):
            p_list = [v for v in _extract_kf_values(it.get("p")) if isinstance(v, list) and len(v) >= 2] or [[0.0, 0.0]]
            s_list = [v for v in _extract_kf_values(it.get("s")) if isinstance(v, list) and len(v) >= 2] or [[0.0, 0.0]]
            for px, py in p_list:
                for sx, sy in s_list:
                    hw = float(sx) / 2.0
                    hh = float(sy) / 2.0
                    out_pts.extend([
                        (float(px) - hw, float(py) - hh),
                        (float(px) + hw, float(py) - hh),
                        (float(px) + hw, float(py) + hh),
                        (float(px) - hw, float(py) + hh),
                    ])


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    by_ind = {lyr.get("ind"): lyr for lyr in layers if isinstance(lyr, dict) and "ind" in lyr}
    world_pts = []

    for lyr in layers:
        if not isinstance(lyr, dict) or lyr.get("hd"):
            continue
        local_pts = []
        if lyr.get("ty") == 4:
            _collect_shape_local_points(lyr.get("shapes", []), local_pts)
        elif lyr.get("ty") in (0, 1, 2):
            lw = float(lyr.get("w") or 0)
            lh = float(lyr.get("h") or 0)
            if lw > 0 and lh > 0:
                local_pts.extend([(0.0, 0.0), (lw, 0.0), (lw, lh), (0.0, lh)])
        if not local_pts:
            continue

        chain = []
        curr = lyr
        seen = set()
        while curr and id(curr) not in seen:
            seen.add(id(curr))
            chain.append(curr)
            p_ind = curr.get("parent")
            curr = by_ind.get(p_ind) if p_ind is not None else None
        chain.reverse()

        mats = [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
        for node in chain:
            node_mats = _layer_local_matrices(node.get("ks", {}))
            next_mats = []
            for pm in mats:
                for nm in node_mats:
                    next_mats.append(_mat_mul(pm, nm))
            mats = next_mats[:16]

        for m in mats:
            for x, y in local_pts:
                world_pts.append(_apply_mat(m, x, y))

    if len(world_pts) < 3:
        return None
    xs = [p[0] for p in world_pts]
    ys = [p[1] for p in world_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 4.0 or max_y - min_y < 4.0:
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
        anchor_x = (bx0 + bx1) / 2.0
        anchor_y = (by0 + by1) / 2.0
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
            "s": {"a": 1, "k": [
                {**kf, "s": [round(kf["s"][0] * fit_scale / 100.0, 2), round(kf["s"][1] * fit_scale / 100.0, 2)]}
                for kf in scale_kf
            ]}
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
        frames, total_frames = src_tuple[1], src_tuple[2]
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    raw_bytes = src_tuple[1]
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    im = remove_solid_bg_if_opaque(im)
    frames_count = 30 if effect_id == "none" else 120
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, frames_count)
    target_max = 512.0 if effect_id == "none" else 488.0

    presets = [
        (440, 24, 0.36, 1),
        (360, 18, 0.45, 1),
        (280, 14, 0.58, 1),
        (210, 10, 0.75, 0),
        (160, 8,  0.95, 0),
    ]

    best_tgs = None
    for grid_sz, max_c, eps, r_dig in presets:
        shapes = vectorize_pil_image(
            im,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            round_digits=r_dig
        )
        lottie = {
            "tgs": 1,
            "v": "5.7.4",
            "fr": 60,
            "ip": 0,
            "op": frames_count,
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
                    "nm": "vector_art",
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
                    "op": frames_count,
                    "st": 0,
                    "bm": 0
                }
            ]
        }
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs
