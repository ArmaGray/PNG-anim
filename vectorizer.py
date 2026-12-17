import io
import os
import json
import gzip
import math
import struct
import zipfile
from collections import deque
from PIL import Image, ImageFilter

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

try:
    import cairosvg
    HAS_CAIROSVG = True
except Exception:
    HAS_CAIROSVG = False

from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    head = raw_bytes[:512].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in raw_bytes[:1024]):
        if HAS_CAIROSVG:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        raise RuntimeError("SVG detected, but cairosvg is not installed")
    return raw_bytes


def remove_solid_bg_if_opaque(im):
    im = im.convert("RGBA")
    w, h = im.size
    if w < 4 or h < 4:
        return im
    pixels = list(im.getdata())
    n = len(pixels)
    transparent_cnt = sum(1 for p in pixels if p[3] < 200)
    if transparent_cnt > n * 0.12:
        return im

    corners = [
        pixels[0],
        pixels[w - 1],
        pixels[(h - 1) * w],
        pixels[h * w - 1],
    ]
    opaque_corners = [c for c in corners if c[3] >= 200]
    if len(opaque_corners) < 3:
        return im

    bg = opaque_corners[0]
    for c in opaque_corners[1:]:
        if (c[0] - bg[0]) ** 2 + (c[1] - bg[1]) ** 2 + (c[2] - bg[2]) ** 2 > 900:
            return im

    bg_r = sum(c[0] for c in opaque_corners) // len(opaque_corners)
    bg_g = sum(c[1] for c in opaque_corners) // len(opaque_corners)
    bg_b = sum(c[2] for c in opaque_corners) // len(opaque_corners)

    visited = bytearray(n)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx]:
                visited[idx] = 1
                q.append(idx)
    for y in range(h):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx]:
                visited[idx] = 1
                q.append(idx)

    out = list(pixels)
    while q:
        idx = q.popleft()
        r, g, b, a = out[idx]
        if a < 180:
            out[idx] = (0, 0, 0, 0)
            is_bg = True
        else:
            dist_sq = (r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2
            if dist_sq <= 1150:
                out[idx] = (0, 0, 0, 0)
                is_bg = True
            elif dist_sq <= 2600:
                out[idx] = (0, 0, 0, 0)
                is_bg = False
            else:
                is_bg = False

        if is_bg:
            x = idx % w
            y = idx // w
            if x > 0 and not visited[idx - 1]:
                visited[idx - 1] = 1
                q.append(idx - 1)
            if x + 1 < w and not visited[idx + 1]:
                visited[idx + 1] = 1
                q.append(idx + 1)
            if y > 0 and not visited[idx - w]:
                visited[idx - w] = 1
                q.append(idx - w)
            if y + 1 < h and not visited[idx + w]:
                visited[idx + w] = 1
                q.append(idx + w)

    res = Image.new("RGBA", (w, h))
    res.putdata(out)
    return res


def extract_animation_frames(raw_bytes, is_video=False):
    raw_frames = []
    durations_ms = []

    if not is_video:
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            n_frames = getattr(im, "n_frames", 1)
            if n_frames > 1:
                for i in range(min(n_frames, 120)):
                    im.seek(i)
                    dur = im.info.get("duration", 60)
                    if not dur or dur < 15:
                        dur = 60
                    durations_ms.append(float(dur))
                    raw_frames.append(remove_solid_bg_if_opaque(im.convert("RGBA")))
        except Exception:
            raw_frames = []
            durations_ms = []

    if not raw_frames and HAS_AV:
        try:
            container = av.open(io.BytesIO(raw_bytes))
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 24.0
            if fps <= 1.0 or fps > 120.0:
                fps = 24.0
            step_ms = 1000.0 / fps
            for frame in container.decode(video=0):
                if len(raw_frames) >= 120:
                    break
                pil_f = frame.to_image().convert("RGBA")
                raw_frames.append(remove_solid_bg_if_opaque(pil_f))
                durations_ms.append(step_ms)
        except Exception:
            raw_frames = []
            durations_ms = []

    if not raw_frames and HAS_IMAGEIO:
        try:
            meta = iio.immeta(raw_bytes, plugin="FFMPEG")
            fps = float(meta.get("fps", 24.0) or 24.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 24.0
            step_ms = 1000.0 / fps
            for arr in iio.imiter(raw_bytes, plugin="FFMPEG"):
                if len(raw_frames) >= 120:
                    break
                pil_f = Image.fromarray(arr).convert("RGBA")
                raw_frames.append(remove_solid_bg_if_opaque(pil_f))
                durations_ms.append(step_ms)
        except Exception:
            raw_frames = []
            durations_ms = []

    if not raw_frames:
        return None, 60

    total_ms = sum(durations_ms)
    total_ms = max(180.0, min(3000.0, total_ms))
    total_frames = max(12, min(180, int(round((total_ms / 1000.0) * 60.0))))

    if len(raw_frames) > 28:
        step = len(raw_frames) / 28.0
        raw_frames = [raw_frames[int(round((i + 0.5) * step - 0.5))] for i in range(28)]

    return raw_frames, total_frames


def _rgb_dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return 0.30 * dr * dr + 0.59 * dg * dg + 0.11 * db * db


def _color_sat(c):
    mx = max(c[0], c[1], c[2])
    mn = min(c[0], c[1], c[2])
    return (mx - mn) / float(mx) if mx > 0 else 0.0


def _color_lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def extract_clean_palette(opaque_rgbs, max_colors=15):
    if not opaque_rgbs:
        return [(20, 20, 22)]

    dark_rgbs = [p for p in opaque_rgbs if _color_lum(p) < 105.0]
    white_rgbs = [p for p in opaque_rgbs if _color_lum(p) >= 218.0 and _color_sat(p) < 0.16]
    mid_rgbs = [
        p for p in opaque_rgbs
        if not (_color_lum(p) < 105.0) and not (_color_lum(p) >= 218.0 and _color_sat(p) < 0.16)
    ]

    palette = []
    if dark_rgbs:
        avg_lum = sum(_color_lum(p) for p in dark_rgbs) / float(len(dark_rgbs))
        c_val = max(12, min(42, int(round(avg_lum * 0.45))))
        palette.append((c_val, c_val, c_val + 2))

    if white_rgbs:
        palette.append((255, 255, 255))

    if not mid_rgbs:
        return palette if palette else [(20, 20, 22)]

    n_px = len(mid_rgbs)
    side = max(16, int(math.sqrt(n_px)))
    need = side * side
    sample_pixels = mid_rgbs[:need] if n_px >= need else (mid_rgbs * ((need // n_px) + 1))[:need]

    q_img = Image.new("RGB", (side, side))
    q_img.putdata(sample_pixels)
    quant = q_img.quantize(colors=min(60, max(16, max_colors * 4)), method=Image.Quantize.MEDIANCUT)
    raw_pal = quant.getpalette() or []
    hist = quant.histogram()

    clusters = []
    for idx, count in enumerate(hist):
        if count > 0 and idx * 3 + 2 < len(raw_pal):
            rgb = (raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2])
            if _color_lum(rgb) < 95.0:
                continue
            clusters.append([count, rgb])

    clusters.sort(key=lambda x: x[0], reverse=True)

    accents = [c for c in clusters if _color_sat(c[1]) >= 0.42 and c[0] >= max(2, need // 600)]
    accents.sort(key=lambda x: _color_sat(x[1]) * math.sqrt(x[0]), reverse=True)
    for cnt, rgb in accents:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, existing) > 340.0 for existing in palette):
            palette.append(rgb)

    for cnt, rgb in clusters:
        if len(palette) >= max_colors:
            break
        if all(_rgb_dist_sq(rgb, existing) > 360.0 for existing in palette):
            palette.append(rgb)

    return palette if palette else [(20, 20, 22)]


def build_shared_palette(frames, max_colors=15):
    all_rgbs = []
    step_f = max(1, len(frames) // 10)
    for frm in frames[::step_f]:
        w, h = frm.size
        scale = min(140.0 / max(w, h), 1.0)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        small = frm.resize((nw, nh), Image.Resampling.BILINEAR)
        for r, g, b, a in small.getdata():
            if a >= 175:
                all_rgbs.append((r, g, b))
    return extract_clean_palette(all_rgbs, max_colors=max_colors)


def clean_outer_fringe_colors(grid, gw, gh, dark_indices, white_indices):
    for _ in range(3):
        changes = []
        for y in range(gh):
            row = grid[y]
            for x in range(gw):
                c = row[x]
                if c == -1 or c in dark_indices:
                    continue
                has_empty = False
                neighbor_counts = {}
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= gh:
                        has_empty = True
                        continue
                    nrow = grid[ny]
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if nx < 0 or nx >= gw:
                            has_empty = True
                            continue
                        nc = nrow[nx]
                        if nc == -1:
                            has_empty = True
                        else:
                            neighbor_counts[nc] = neighbor_counts.get(nc, 0) + 1
                if not has_empty:
                    continue
                same_cnt = neighbor_counts.get(c, 0)
                if same_cnt <= 3:
                    best_c = None
                    best_w = 0
                    for nc, cnt in neighbor_counts.items():
                        if nc != c and nc not in dark_indices and cnt > best_w:
                            best_w = cnt
                            best_c = nc
                    if best_c is not None and best_w >= 3:
                        if c in white_indices and best_c not in white_indices:
                            changes.append((x, y, best_c))
                        elif best_w >= same_cnt + 2:
                            changes.append((x, y, best_c))
        if not changes:
            break
        for x, y, nc in changes:
            grid[y][x] = nc


def thicken_dark_lines_in_grid(grid, gw, gh, dark_indices):
    if not dark_indices:
        return
    dark_idx = next(iter(dark_indices))
    to_darken = []
    for y in range(1, gh - 1):
        for x in range(1, gw - 1):
            c = grid[y][x]
            if c == -1 or c in dark_indices:
                continue
            has_empty = False
            dark_n = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nc = grid[y + dy][x + dx]
                    if nc == -1:
                        has_empty = True
                    elif nc in dark_indices:
                        dark_n += 1
            if not has_empty and dark_n >= 3:
                to_darken.append((x, y))
    for x, y in to_darken:
        grid[y][x] = dark_idx


def clean_grid_majority(grid, gw, gh, protected_indices=None, passes=2):
    if protected_indices is None:
        protected_indices = set()
    for _ in range(passes):
        changes = []
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                c = grid[y][x]
                if c == -1 or c in protected_indices:
                    continue
                counts = {}
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nc = grid[y + dy][x + dx]
                        if nc != -1:
                            counts[nc] = counts.get(nc, 0) + 1
                same = counts.get(c, 0)
                if same <= 2:
                    best_c = c
                    best_w = 0
                    for nc, cnt in counts.items():
                        if nc != c and cnt > best_w:
                            best_w = cnt
                            best_c = nc
                    if best_c != c and best_w >= 5:
                        changes.append((x, y, best_c))
        if not changes:
            break
        for x, y, nc in changes:
            grid[y][x] = nc


def dilate_mask_under_neighbors(mask, grid, gw, gh, forbidden_indices):
    out = [row[:] for row in mask]
    for y in range(1, gh - 1):
        mrow = mask[y]
        for x in range(1, gw - 1):
            if mrow[x]:
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    gc = grid[ny][nx]
                    if gc != -1 and gc not in forbidden_indices:
                        out[ny][nx] = 1
    return out


def trace_mask_loops(mask, gw, gh):
    edges = {}
    for y in range(gh):
        row = mask[y]
        for x in range(gw):
            if row[x]:
                if y == 0 or not mask[y - 1][x]:
                    edges.setdefault((x, y), []).append((x + 1, y))
                if x == gw - 1 or not mask[y][x + 1]:
                    edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
                if y == gh - 1 or not mask[y + 1][x]:
                    edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
                if x == 0 or not mask[y][x - 1]:
                    edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        curr = start
        loop = [curr]
        prev_dir = None
        guard = 0
        while guard < 100000:
            guard += 1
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
                    if (dx, dy) == (-prev_dir[1], prev_dir[0]):
                        best_i = idx_n
                        break
                    if (dx, dy) == prev_dir:
                        best_i = idx_n
                nxt = nbrs.pop(best_i)
            if not nbrs:
                del edges[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append(curr)

        if len(loop) >= 3:
            cleaned = []
            m = len(loop)
            for i in range(m):
                p0 = loop[(i - 1) % m]
                p1 = loop[i]
                p2 = loop[(i + 1) % m]
                if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) != 0:
                    cleaned.append(p1)
            if len(cleaned) >= 3:
                loops.append(cleaned)
    return loops


def smooth_diagonal_stairs(pts, iterations=12):
    res = [(float(x), float(y)) for x, y in pts]
    for _ in range(iterations):
        n = len(res)
        if n < 4:
            break
        nxt = []
        for i in range(n):
            p_prev = res[(i - 1) % n]
            p_curr = res[i]
            p_next = res[(i + 1) % n]
            v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            is_sharp = False
            if l1 > 0.01 and l2 > 0.01:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < -0.74:
                    is_sharp = True
            if is_sharp:
                nxt.append(p_curr)
            else:
                nxt.append((
                    0.22 * p_prev[0] + 0.56 * p_curr[0] + 0.22 * p_next[0],
                    0.22 * p_prev[1] + 0.56 * p_curr[1] + 0.22 * p_next[1],
                ))
        res = nxt
    return res


def _rdp_slice(pts, eps_sq):
    n = len(pts)
    if n <= 2:
        return list(pts)
    keep = bytearray(n)
    keep[0] = 1
    keep[n - 1] = 1
    stack = [(0, n - 1)]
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
        idx = s
        for i in range(s + 1, e):
            px, py = pts[i]
            if len_sq == 0.0:
                d = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / len_sq
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                proj_x = ax + t * dx
                proj_y = ay + t * dy
                d = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d > max_d:
                max_d = d
                idx = i
        if max_d > eps_sq:
            keep[idx] = 1
            stack.append((s, idx))
            stack.append((idx, e))
    return [pts[i] for i in range(n) if keep[i]]


def rdp_closed(pts, eps):
    n = len(pts)
    if n <= 4:
        return pts
    max_d = -1.0
    split_i = 0
    ax, ay = pts[0]
    for i in range(1, n):
        d = (pts[i][0] - ax) ** 2 + (pts[i][1] - ay) ** 2
        if d > max_d:
            max_d = d
            split_i = i
    if split_i == 0:
        return pts
    eps_sq = eps * eps
    part1 = _rdp_slice(pts[:split_i + 1], eps_sq)
    part2 = _rdp_slice(pts[split_i:] + [pts[0]], eps_sq)
    merged = part1[:-1] + part2[:-1]
    return merged if len(merged) >= 3 else pts


def mask_to_shape_group(mask, gw, gh, rgb, scale, ox, oy, epsilon=0.30, smooth_iters=12, round_digits=1):
    loops = trace_mask_loops(mask, gw, gh)
    if not loops:
        return None
    items = []
    for lp in loops:
        sm = smooth_diagonal_stairs(lp, iterations=smooth_iters)
        simp = rdp_closed(sm, epsilon)
        if len(simp) < 3:
            continue
        verts = []
        for x, y in simp:
            vx = ox + x * scale
            vy = oy + y * scale
            if round_digits == 0:
                verts.append([int(round(vx)), int(round(vy))])
            else:
                verts.append([round(vx, round_digits), round(vy, round_digits)])
        items.append({
            "ty": "sh",
            "ks": {"a": 0, "k": {"i": [], "o": [], "v": verts, "c": True}}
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


def vectorize_pil_image(
    im,
    grid_size=240,
    max_colors=15,
    epsilon=0.30,
    target_max=512.0,
    fixed_box=None,
    smooth_iters=12,
    passes=2,
    shared_palette=None,
    round_digits=1,
    thicken_lines=True,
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

    resized = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    px = list(resized.getdata())

    if shared_palette is not None:
        palette = shared_palette
    else:
        opaque_rgbs = [(r, g, b) for r, g, b, a in px if a >= 175]
        palette = extract_clean_palette(opaque_rgbs, max_colors=max_colors)

    dark_indices = {i for i, c in enumerate(palette) if _color_lum(c) < 85.0}
    white_indices = {i for i, c in enumerate(palette) if _color_lum(c) >= 218.0 and _color_sat(c) < 0.16}
    pal_len = len(palette)

    grid = [[-1] * gw for _ in range(gh)]
    for y in range(gh):
        row = grid[y]
        off = y * gw
        for x in range(gw):
            r, g, b, a = px[off + x]
            if a < 175:
                continue
            best_i = 0
            best_d = 1e18
            for i in range(pal_len):
                pc = palette[i]
                d = 0.30 * (r - pc[0]) ** 2 + 0.59 * (g - pc[1]) ** 2 + 0.11 * (b - pc[2]) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            row[x] = best_i

    clean_outer_fringe_colors(grid, gw, gh, dark_indices, white_indices)
    if thicken_lines:
        thicken_dark_lines_in_grid(grid, gw, gh, dark_indices)
    clean_grid_majority(grid, gw, gh, protected_indices=dark_indices, passes=passes)

    scale = min(target_max / float(gw), target_max / float(gh))
    ox = (512.0 - gw * scale) * 0.5
    oy = (512.0 - gh * scale) * 0.5

    area_counts = [0] * pal_len
    for y in range(gh):
        for c in grid[y]:
            if c != -1:
                area_counts[c] += 1

    shapes = []

    if dark_indices:
        dark_idx = next(iter(dark_indices))
        fg_mask = [[1 if grid[y][x] != -1 else 0 for x in range(gw)] for y in range(gh)]
        base_grp = mask_to_shape_group(
            fg_mask, gw, gh, palette[dark_idx], scale, ox, oy,
            epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits
        )
        if base_grp:
            shapes.append(base_grp)

    non_dark = [i for i in range(pal_len) if i not in dark_indices and area_counts[i] > 0]
    non_dark.sort(key=lambda i: area_counts[i], reverse=True)

    for c_idx in non_dark:
        c_mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        if len(non_dark) > 1:
            c_mask = dilate_mask_under_neighbors(c_mask, grid, gw, gh, forbidden_indices=dark_indices)
        grp = mask_to_shape_group(
            c_mask, gw, gh, palette[c_idx], scale, ox, oy,
            epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits
        )
        if grp:
            shapes.append(grp)

    if dark_indices:
        dark_idx = next(iter(dark_indices))
        inner_dark = [[0] * gw for _ in range(gh)]
        has_inner = False
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                if grid[y][x] in dark_indices:
                    touches_bg = False
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if grid[y + dy][x + dx] == -1:
                                touches_bg = True
                                break
                        if touches_bg:
                            break
                    if not touches_bg:
                        inner_dark[y][x] = 1
                        has_inner = True
        if has_inner:
            in_grp = mask_to_shape_group(
                inner_dark, gw, gh, palette[dark_idx], scale, ox, oy,
                epsilon=epsilon, smooth_iters=smooth_iters, round_digits=round_digits
            )
            if in_grp:
                shapes.append(in_grp)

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
        (14, 225, 15, 0.30, 1),
        (12, 210, 14, 0.32, 1),
        (10, 195, 13, 0.36, 0),
        (9, 180, 12, 0.40, 0),
        (8, 165, 11, 0.44, 0),
        (7, 150, 10, 0.48, 0),
        (6, 112, 8, 0.56, 0),
        (5, 92, 7, 0.64, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, max_c, eps, r_dig in presets:
        n_src = len(frames)
        if n_src > max_f:
            step = n_src / float(max_f)
            sub_frames = [frames[min(n_src - 1, int(round((i + 0.5) * step - 0.5)))] for i in range(max_f)]
        else:
            sub_frames = frames

        n_f = len(sub_frames)
        shared_pal = build_shared_palette(sub_frames, max_colors=max_c)

        ticks_per_f = max(2, int(round(total_frames / float(n_f))))
        aligned_total = max(12, min(180, ticks_per_f * n_f))
        if aligned_total != total_frames:
            p_kf, s_kf, r_kf, o_kf = build_keyframes(effect_id, aligned_total)
        else:
            p_kf, s_kf, r_kf, o_kf = pos_kf, scale_kf, rot_kf, op_kf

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
                smooth_iters=12,
                passes=2,
                shared_palette=shared_pal,
                round_digits=r_dig,
                thicken_lines=True,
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

            ip_f = idx * ticks_per_f
            op_f = aligned_total if idx == n_f - 1 else (idx + 1) * ticks_per_f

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


def _extract_prop_samples(prop, default_val):
    if not isinstance(prop, dict):
        return [default_val]
    if prop.get("a", 0) == 0:
        k = prop.get("k", default_val)
        return [k if isinstance(k, (list, int, float)) else default_val]
    kfs = prop.get("k", [])
    if not isinstance(kfs, list) or not kfs:
        return [default_val]
    out = []
    for kf in kfs:
        if isinstance(kf, dict):
            if "s" in kf:
                out.append(kf["s"])
            if "e" in kf:
                out.append(kf["e"])
    return out if out else [default_val]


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
    a, b, c, d, tx, ty = m
    return (a * x + c * y + tx, b * x + d * y + ty)


def _build_transform_matrices(ks):
    if not isinstance(ks, dict):
        return [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    anchors = _extract_prop_samples(ks.get("a"), [0.0, 0.0])
    positions = _extract_prop_samples(ks.get("p"), [0.0, 0.0])
    scales = _extract_prop_samples(ks.get("s"), [100.0, 100.0])
    rotations = _extract_prop_samples(ks.get("r"), 0.0)

    n = max(len(anchors), len(positions), len(scales), len(rotations))
    mats = []
    for i in range(n):
        a = anchors[i % len(anchors)]
        p = positions[i % len(positions)]
        s = scales[i % len(scales)]
        r = rotations[i % len(rotations)]

        ax = float(a[0]) if isinstance(a, list) and len(a) > 0 else 0.0
        ay = float(a[1]) if isinstance(a, list) and len(a) > 1 else 0.0
        px = float(p[0]) if isinstance(p, list) and len(p) > 0 else 0.0
        py = float(p[1]) if isinstance(p, list) and len(p) > 1 else 0.0
        sx = (float(s[0]) / 100.0) if isinstance(s, list) and len(s) > 0 else 1.0
        sy = (float(s[1]) / 100.0) if isinstance(s, list) and len(s) > 1 else sx
        rad = math.radians(float(r[0] if isinstance(r, list) else r))

        cos_r = math.cos(rad)
        sin_r = math.sin(rad)
        m_t1 = (1.0, 0.0, 0.0, 1.0, -ax, -ay)
        m_s = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        m_r = (cos_r, sin_r, -sin_r, cos_r, 0.0, 0.0)
        m_t2 = (1.0, 0.0, 0.0, 1.0, px, py)

        m = _mat_mul(m_s, m_t1)
        m = _mat_mul(m_r, m)
        m = _mat_mul(m_t2, m)
        mats.append(m)
    return mats


def _collect_shape_points(items, parent_mats, bounds):
    if not isinstance(items, list):
        return
    tr_item = None
    for it in items:
        if isinstance(it, dict) and it.get("ty") == "tr":
            tr_item = it
            break
    local_mats = _build_transform_matrices(tr_item) if tr_item else [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    comb_mats = []
    for pm in parent_mats:
        for lm in local_mats:
            comb_mats.append(_mat_mul(pm, lm))
    if len(comb_mats) > 16:
        comb_mats = comb_mats[:16]

    for it in items:
        if not isinstance(it, dict):
            continue
        ty = it.get("ty")
        if ty == "gr":
            _collect_shape_points(it.get("it", []), comb_mats, bounds)
        elif ty == "sh":
            ks = it.get("ks", {})
            samples = _extract_prop_samples(ks, {})
            for s in samples:
                if isinstance(s, dict) and isinstance(s.get("v"), list):
                    for pt in s["v"]:
                        if isinstance(pt, list) and len(pt) >= 2:
                            px, py = float(pt[0]), float(pt[1])
                            for m in comb_mats:
                                wx, wy = _mat_apply(m, px, py)
                                if wx < bounds[0]:
                                    bounds[0] = wx
                                if wy < bounds[1]:
                                    bounds[1] = wy
                                if wx > bounds[2]:
                                    bounds[2] = wx
                                if wy > bounds[3]:
                                    bounds[3] = wy
        elif ty in ("rc", "el"):
            p_samples = _extract_prop_samples(it.get("p"), [0.0, 0.0])
            s_samples = _extract_prop_samples(it.get("s"), [0.0, 0.0])
            for p_v in p_samples:
                for s_v in s_samples:
                    cx = float(p_v[0]) if isinstance(p_v, list) and len(p_v) > 0 else 0.0
                    cy = float(p_v[1]) if isinstance(p_v, list) and len(p_v) > 1 else 0.0
                    hw = (float(s_v[0]) * 0.5) if isinstance(s_v, list) and len(s_v) > 0 else 0.0
                    hh = (float(s_v[1]) * 0.5) if isinstance(s_v, list) and len(s_v) > 1 else 0.0
                    for corner_x, corner_y in ((cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)):
                        for m in comb_mats:
                            wx, wy = _mat_apply(m, corner_x, corner_y)
                            if wx < bounds[0]:
                                bounds[0] = wx
                            if wy < bounds[1]:
                                bounds[1] = wy
                            if wx > bounds[2]:
                                bounds[2] = wx
                            if wy > bounds[3]:
                                bounds[3] = wy


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    if not isinstance(layers, list) or not layers:
        return None
    by_ind = {}
    for lyr in layers:
        if isinstance(lyr, dict) and isinstance(lyr.get("ind"), int):
            by_ind[lyr["ind"]] = lyr

    bounds = [1e18, 1e18, -1e18, -1e18]
    for lyr in layers:
        if not isinstance(lyr, dict) or lyr.get("ty") != 4:
            continue
        chain = []
        curr = lyr
        seen = set()
        while curr is not None:
            chain.append(curr)
            p_ind = curr.get("parent")
            if isinstance(p_ind, int) and p_ind in by_ind and p_ind not in seen:
                seen.add(p_ind)
                curr = by_ind[p_ind]
            else:
                curr = None
        chain.reverse()

        mats = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
        for node in chain:
            node_mats = _build_transform_matrices(node.get("ks"))
            next_mats = []
            for pm in mats:
                for nm in node_mats:
                    next_mats.append(_mat_mul(pm, nm))
            mats = next_mats[:16]

        _collect_shape_points(lyr.get("shapes", []), mats, bounds)

    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        return None
    return tuple(bounds)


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

    l_bounds = _collect_lottie_bounds(base_lottie)
    if l_bounds is not None:
        bx0, by0, bx1, by1 = l_bounds
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)
        cx = (bx0 + bx1) * 0.5
        cy = (by0 + by1) * 0.5
        fit_scale = min(fit_box / bw, fit_box / bh) * 100.0
    else:
        cx = orig_w * 0.5
        cy = orig_h * 0.5
        fit_scale = min(fit_box / orig_w, fit_box / orig_h) * 100.0

    orig_layers = json.loads(json.dumps(base_lottie.get("layers", [])))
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
            "a": {"a": 0, "k": [round(cx, 2), round(cy, 2)]},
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
        _, frames, total_frames = src_tuple
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    raw_bytes = src_tuple[1]
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    im = remove_solid_bg_if_opaque(im)

    total_frames = 90 if effect_id != "none" else 60
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    presets = [
        (360, 20, 0.28, 1),
        (290, 16, 0.32, 1),
        (240, 14, 0.38, 0),
        (190, 11, 0.45, 0),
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
            smooth_iters=12,
            passes=2,
            shared_palette=None,
            round_digits=r_dig,
            thicken_lines=True,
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
