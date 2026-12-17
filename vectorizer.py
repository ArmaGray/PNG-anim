import io
import json
import gzip
import math
import zipfile
from collections import deque
from PIL import Image, ImageFilter, ImageSequence
import imageio.v3 as iio
import cairosvg

from effects import build_keyframes


def remove_solid_bg_if_opaque(im):
    im = im.convert("RGBA")
    w, h = im.size
    if w < 4 or h < 4:
        return im
    px = list(im.getdata())
    n = w * h

    transparent_cnt = sum(1 for r, g, b, a in px if a < 30)
    if transparent_cnt > n * 0.25:
        return im

    border_colors = []
    for x in range(w):
        for y in (0, h - 1):
            r, g, b, a = px[y * w + x]
            if a > 200:
                border_colors.append((r, g, b))
    for y in range(h):
        for x in (0, w - 1):
            r, g, b, a = px[y * w + x]
            if a > 200:
                border_colors.append((r, g, b))

    if len(border_colors) < (w + h):
        return im

    buckets = {}
    for c in border_colors:
        key = (c[0] // 10, c[1] // 10, c[2] // 10)
        buckets[key] = buckets.get(key, 0) + 1
    top_key, top_cnt = max(buckets.items(), key=lambda kv: kv[1])
    if top_cnt < len(border_colors) * 0.65:
        return im

    bg_r = top_key[0] * 10 + 5
    bg_g = top_key[1] * 10 + 5
    bg_b = top_key[2] * 10 + 5

    visited = bytearray(n)
    q = deque()

    def is_bg_pixel(idx):
        r, g, b, a = px[idx]
        if a < 30:
            return True
        dr = r - bg_r
        dg = g - bg_g
        db = b - bg_b
        return (dr * dr + dg * dg + db * db) <= 900

    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append(idx)
    for y in range(h):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append(idx)

    while q:
        idx = q.popleft()
        cx = idx % w
        cy = idx // w
        if cx > 0:
            ni = idx - 1
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)
        if cx < w - 1:
            ni = idx + 1
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = idx - w
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)
        if cy < h - 1:
            ni = idx + w
            if not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)

    if sum(visited) < n * 0.05:
        return im

    new_px = []
    for idx, (r, g, b, a) in enumerate(px):
        if visited[idx]:
            new_px.append((0, 0, 0, 0))
        else:
            new_px.append((r, g, b, a))

    out = Image.new("RGBA", (w, h))
    out.putdata(new_px)
    return out


def extract_animation_frames(raw_bytes, is_video=False, max_frames=20):
    frames = []
    durations_ms = []

    if is_video:
        meta = {}
        try:
            meta = iio.immeta(raw_bytes, plugin="pyav")
        except Exception:
            pass
        fps = float(meta.get("fps", 24) or 24)
        if fps <= 1 or fps > 120:
            fps = 24.0
        step_ms = 1000.0 / fps

        raw_imgs = []
        try:
            for idx, frame_arr in enumerate(iio.imiter(raw_bytes, plugin="pyav")):
                if idx >= 120:
                    break
                im = Image.fromarray(frame_arr).convert("RGBA")
                raw_imgs.append(im)
        except Exception:
            arrs = iio.imread(raw_bytes, plugin="pyav")
            for idx, frame_arr in enumerate(arrs[:120]):
                raw_imgs.append(Image.fromarray(frame_arr).convert("RGBA"))

        if not raw_imgs:
            raise ValueError("Не удалось извлечь кадры из видео/анимации.")

        total_ms = len(raw_imgs) * step_ms
        if len(raw_imgs) > max_frames:
            n_src = len(raw_imgs)
            indices = [min(n_src - 1, int((i + 0.5) * n_src / float(max_frames))) for i in range(max_frames)]
            raw_imgs = [raw_imgs[i] for i in indices]

        frames = [remove_solid_bg_if_opaque(im) for im in raw_imgs]
        dur_sec = max(0.25, min(3.0, total_ms / 1000.0))
        total_frames = max(15, min(180, int(round(dur_sec * 60.0))))
        return frames, total_frames

    im = Image.open(io.BytesIO(raw_bytes))
    raw_imgs = []
    for idx, frame in enumerate(ImageSequence.Iterator(im)):
        if idx >= 120:
            break
        raw_dur = frame.info.get("duration", im.info.get("duration", 40))
        if not raw_dur or raw_dur < 16:
            raw_dur = 40
        durations_ms.append(float(raw_dur))
        raw_imgs.append(frame.convert("RGBA"))

    if not raw_imgs:
        raise ValueError("GIF не содержит кадров.")

    total_ms = sum(durations_ms)
    if len(raw_imgs) > max_frames:
        n_src = len(raw_imgs)
        indices = [min(n_src - 1, int((i + 0.5) * n_src / float(max_frames))) for i in range(max_frames)]
        raw_imgs = [raw_imgs[i] for i in indices]

    frames = [remove_solid_bg_if_opaque(frm) for frm in raw_imgs]
    dur_sec = max(0.25, min(3.0, total_ms / 1000.0))
    total_frames = max(15, min(180, int(round(dur_sec * 60.0))))
    return frames, total_frames


def extract_clean_palette(im_rgba, max_colors=15):
    w, h = im_rgba.size
    px = list(im_rgba.getdata())

    dark_rgbs = []
    white_rgbs = []
    color_samples = []

    for r, g, b, a in px:
        if a < 175:
            continue
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx) if mx > 0 else 0.0

        if lum < 98 and sat < 0.48:
            dark_rgbs.append((r, g, b))
        elif lum >= 220 and sat < 0.16:
            white_rgbs.append((r, g, b))
        else:
            color_samples.append((r, g, b))

    palette = []

    if dark_rgbs:
        dr = sum(c[0] for c in dark_rgbs) // len(dark_rgbs)
        dg = sum(c[1] for c in dark_rgbs) // len(dark_rgbs)
        db = sum(c[2] for c in dark_rgbs) // len(dark_rgbs)
        c_val = min(46, max(16, int((dr + dg + db) / 3.0)))
        palette.append((c_val, c_val, min(255, c_val + 2)))

    if white_rgbs:
        wr = sum(c[0] for c in white_rgbs) // len(white_rgbs)
        wg = sum(c[1] for c in white_rgbs) // len(white_rgbs)
        wb = sum(c[2] for c in white_rgbs) // len(white_rgbs)
        if wr > 240 and wg > 240 and wb > 240:
            palette.append((255, 255, 255))
        else:
            palette.append((min(255, wr + 4), min(255, wg + 4), min(255, wb + 4)))

    if color_samples:
        n_samp = len(color_samples)
        side = max(8, min(160, int(math.sqrt(n_samp))))
        samp_im = Image.new("RGB", (side, side))
        step = max(1, n_samp // (side * side))
        trimmed = [color_samples[i * step] for i in range(min(side * side, n_samp // step))]
        while len(trimmed) < side * side:
            trimmed.append(color_samples[-1])
        samp_im.putdata(trimmed[:side * side])

        q_im = samp_im.quantize(colors=min(56, max(8, max_colors * 4)), method=Image.Quantize.MEDIANCUT)
        raw_pal = q_im.getpalette() or []
        hist = q_im.histogram()

        clusters = []
        for idx, count in enumerate(hist):
            if count > 0 and idx * 3 + 2 < len(raw_pal):
                cr, cg, cb = raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2]
                mx = max(cr, cg, cb)
                mn = min(cr, cg, cb)
                sat = (mx - mn) / float(mx) if mx > 0 else 0.0
                score = count * (1.0 + sat * 1.4)
                clusters.append([score, count, cr, cg, cb])

        clusters.sort(key=lambda x: x[0], reverse=True)

        for _, count, cr, cg, cb in clusters:
            if len(palette) >= max_colors:
                break
            too_close = False
            for pr, pg, pb in palette:
                d_sq = (cr - pr) ** 2 + (cg - pg) ** 2 + (cb - pb) ** 2
                if d_sq < 380:
                    too_close = True
                    break
            if not too_close:
                palette.append((cr, cg, cb))

    if not palette:
        palette.append((30, 30, 32))
    return palette


def build_shared_palette(frames, max_colors=15):
    strips = []
    for f in frames[:16]:
        sm = f.resize((96, 96), Image.Resampling.BILINEAR)
        strips.append(sm)
    combo = Image.new("RGBA", (96, 96 * len(strips)))
    for i, s in enumerate(strips):
        combo.paste(s, (0, i * 96))
    return extract_clean_palette(combo, max_colors=max_colors)


def clean_outer_fringe_colors(grid, w, h, palette):
    dark_set = {i for i, (r, g, b) in enumerate(palette) if (0.299 * r + 0.587 * g + 0.114 * b) < 85}
    light_set = {i for i, (r, g, b) in enumerate(palette) if (0.299 * r + 0.587 * g + 0.114 * b) > 210}
    if not light_set:
        return

    for _ in range(3):
        updates = []
        for y in range(1, h - 1):
            row_off = y * w
            for x in range(1, w - 1):
                idx = row_off + x
                c = grid[idx]
                if c not in light_set:
                    continue
                has_bg = False
                same_cnt = 0
                neighbor_counts = {}
                for dy in (-1, 0, 1):
                    r_off = (y + dy) * w
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = grid[r_off + x + dx]
                        if nc == -1:
                            has_bg = True
                        elif nc == c:
                            same_cnt += 1
                        elif nc not in dark_set:
                            neighbor_counts[nc] = neighbor_counts.get(nc, 0) + 1
                if has_bg and same_cnt <= 5 and neighbor_counts:
                    best_c = max(neighbor_counts.items(), key=lambda kv: kv[1])[0]
                    updates.append((idx, best_c))
        if not updates:
            break
        for idx, best_c in updates:
            grid[idx] = best_c


def clean_grid_majority(grid, w, h, protected_indices, passes=2):
    for _ in range(passes):
        updates = []
        for y in range(1, h - 1):
            row_off = y * w
            for x in range(1, w - 1):
                idx = row_off + x
                c = grid[idx]
                if c == -1 or c in protected_indices:
                    continue
                same = 0
                counts = {}
                for dy in (-1, 0, 1):
                    r_off = (y + dy) * w
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = grid[r_off + x + dx]
                        if nc == c:
                            same += 1
                        elif nc != -1:
                            counts[nc] = counts.get(nc, 0) + 1
                if same <= 2 and counts:
                    best_c, best_w = max(counts.items(), key=lambda kv: kv[1])
                    if best_w >= 4:
                        updates.append((idx, best_c))
        if not updates:
            break
        for idx, best_c in updates:
            grid[idx] = best_c


def thicken_dark_lines_in_grid(grid, w, h, dark_indices):
    if not dark_indices:
        return
    dark_idx = next(iter(dark_indices))
    to_dark = []
    for y in range(1, h - 1):
        row_off = y * w
        for x in range(1, w - 1):
            idx = row_off + x
            c = grid[idx]
            if c == -1 or c in dark_indices:
                continue
            has_bg = False
            dark_adj = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nc = grid[(y + dy) * w + (x + dx)]
                if nc == -1:
                    has_bg = True
                elif nc in dark_indices:
                    dark_adj += 1
            if not has_bg and dark_adj >= 1:
                to_dark.append(idx)
    for idx in to_dark:
        grid[idx] = dark_idx


def dilate_mask_4(mask, w, h, allowed_mask):
    out = bytearray(mask)
    for y in range(1, h - 1):
        row_off = y * w
        for x in range(1, w - 1):
            idx = row_off + x
            if mask[idx]:
                for ni in (idx - 1, idx + 1, idx - w, idx + w):
                    if allowed_mask[ni]:
                        out[ni] = 1
    return out


def trace_contours_from_mask(mask, w, h):
    edges = {}
    for y in range(h):
        row_off = y * w
        for x in range(w):
            if mask[row_off + x]:
                if y == 0 or not mask[(y - 1) * w + x]:
                    edges.setdefault((x, y), []).append((x + 1, y))
                if x == w - 1 or not mask[y * w + (x + 1)]:
                    edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
                if y == h - 1 or not mask[(y + 1) * w + x]:
                    edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
                if x == 0 or not mask[y * w + (x - 1)]:
                    edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    for start_pt in list(edges.keys()):
        while edges.get(start_pt):
            curr = edges[start_pt].pop()
            loop = [start_pt]
            prev = start_pt
            guard = 0
            while curr != start_pt and guard < 20000:
                guard += 1
                loop.append(curr)
                nxts = edges.get(curr)
                if not nxts:
                    break
                if len(nxts) == 1:
                    nxt = nxts.pop()
                else:
                    dx_in = curr[0] - prev[0]
                    dy_in = curr[1] - prev[1]
                    best_i = 0
                    best_score = -999
                    for i, cand in enumerate(nxts):
                        dx_o = cand[0] - curr[0]
                        dy_o = cand[1] - curr[1]
                        cross = dx_in * dy_o - dy_in * dx_o
                        dot = dx_in * dx_o + dy_in * dy_o
                        sc = cross * 2 + dot
                        if sc > best_score:
                            best_score = sc
                            best_i = i
                    nxt = nxts.pop(best_i)
                prev = curr
                curr = nxt
            if len(loop) >= 4:
                loops.append(loop)
    return loops


def smooth_diagonal_stairs(pts, iterations=10):
    n = len(pts)
    if n < 6:
        return pts
    cur = [(float(x), float(y)) for x, y in pts]
    for _ in range(iterations):
        nxt = []
        m = len(cur)
        for i in range(m):
            p_prev = cur[(i - 1) % m]
            p_curr = cur[i]
            p_next = cur[(i + 1) % m]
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
            nx = 0.25 * p_prev[0] + 0.50 * p_curr[0] + 0.25 * p_next[0]
            ny = 0.25 * p_prev[1] + 0.50 * p_curr[1] + 0.25 * p_next[1]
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
        x1, y1 = pts[s]
        x2, y2 = pts[e]
        dx = x2 - x1
        dy = y2 - y1
        seg_len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        idx = -1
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
                idx = i
        if max_d_sq > eps_sq and idx != -1:
            keep[idx] = 1
            stack.append((s, idx))
            stack.append((idx, e))
    return [pts[i] for i in range(n) if keep[i]]


def polygon_signed_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def loop_to_lottie_path(pts, scale_x, scale_y, off_x, off_y, round_digits=1):
    verts = []
    for x, y in pts:
        vx = round(x * scale_x + off_x, round_digits)
        vy = round(y * scale_y + off_y, round_digits)
        if round_digits == 0:
            vx = int(vx)
            vy = int(vy)
        verts.append([vx, vy])
    cleaned = []
    for v in verts:
        if not cleaned or cleaned[-1] != v:
            cleaned.append(v)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(cleaned) < 3:
        return None
    zeros = [[0, 0]] * len(cleaned)
    return {"c": True, "v": cleaned, "i": zeros, "o": zeros}


def make_shape_group(paths, rgb, idx):
    r, g, b = rgb
    return {
        "ty": "gr",
        "nm": f"g_{idx}",
        "it": paths + [
            {
                "ty": "fl",
                "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
                "o": {"a": 0, "k": 100},
                "r": 1
            },
            {
                "ty": "tr",
                "p": {"a": 0, "k": [0, 0]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [100, 100]},
                "r": {"a": 0, "k": 0},
                "o": {"a": 0, "k": 100}
            }
        ]
    }


def vectorize_pil_image(
    im_rgba,
    grid_size=260,
    max_colors=15,
    epsilon=0.34,
    target_max=512.0,
    fixed_box=None,
    shared_palette=None,
    smooth_iters=10,
    passes=2,
    round_digits=1,
    thicken_lines=False
):
    im_rgba = remove_solid_bg_if_opaque(im_rgba)
    box = fixed_box if fixed_box is not None else im_rgba.getbbox()
    if not box:
        raise ValueError("Изображение полностью прозрачное.")

    cropped = im_rgba.crop(box)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        raise ValueError("Некорректные размеры изображения.")

    scale_fit = min(target_max / float(cw), target_max / float(ch))
    final_w = cw * scale_fit
    final_h = ch * scale_fit
    off_x = (512.0 - final_w) / 2.0
    off_y = (512.0 - final_h) / 2.0

    g_scale = min(grid_size / float(cw), grid_size / float(ch))
    gw = max(16, int(round(cw * g_scale)))
    gh = max(16, int(round(ch * g_scale)))

    resized = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    palette = shared_palette if shared_palette else extract_clean_palette(resized, max_colors=max_colors)

    px = list(resized.getdata())
    n_px = gw * gh
    grid = [-1] * n_px

    for i, (r, g, b, a) in enumerate(px):
        if a < 175:
            continue
        best_c = 0
        best_d = 999999999
        for ci, (pr, pg, pb) in enumerate(palette):
            d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if d < best_d:
                best_d = d
                best_c = ci
        grid[i] = best_c

    dark_pal_indices = {i for i, (r, g, b) in enumerate(palette) if (0.299 * r + 0.587 * g + 0.114 * b) < 85}
    clean_outer_fringe_colors(grid, gw, gh, palette)
    clean_grid_majority(grid, gw, gh, protected_indices=dark_pal_indices, passes=passes)
    if thicken_lines and dark_pal_indices:
        thicken_dark_lines_in_grid(grid, gw, gh, dark_pal_indices)

    scale_x = final_w / float(gw)
    scale_y = final_h / float(gh)
    min_area = max(3.5, (gw * gh) * 0.00018)

    all_fg_mask = bytearray(1 if c != -1 else 0 for c in grid)
    non_dark_mask = bytearray(1 if (c != -1 and c not in dark_pal_indices) else 0 for c in grid)

    color_counts = {}
    for c in grid:
        if c != -1:
            color_counts[c] = color_counts.get(c, 0) + 1

    sorted_colors = sorted(color_counts.keys(), key=lambda c: color_counts[c], reverse=True)
    non_dark_colors = [c for c in sorted_colors if c not in dark_pal_indices]
    dark_colors = [c for c in sorted_colors if c in dark_pal_indices]

    shapes = []
    grp_idx = 0

    def build_paths_from_mask(mask_arr, eps_val, s_iters):
        loops = trace_contours_from_mask(mask_arr, gw, gh)
        out_paths = []
        for loop in loops:
            if abs(polygon_signed_area(loop)) < min_area:
                continue
            sm = smooth_diagonal_stairs(loop, iterations=s_iters)
            simp = rdp_simplify(sm, eps_val)
            if len(simp) >= 3:
                lp = loop_to_lottie_path(simp, scale_x, scale_y, off_x, off_y, round_digits=round_digits)
                if lp:
                    out_paths.append({"ty": "sh", "ks": {"a": 0, "k": lp}})
        return out_paths

    if dark_colors and sum(all_fg_mask) > 0:
        base_paths = build_paths_from_mask(all_fg_mask, epsilon, smooth_iters)
        if base_paths:
            shapes.append(make_shape_group(base_paths, palette[dark_colors[0]], grp_idx))
            grp_idx += 1

    for c_idx in non_dark_colors:
        c_mask = bytearray(1 if c == c_idx else 0 for c in grid)
        c_mask = dilate_mask_4(c_mask, gw, gh, non_dark_mask)
        c_paths = build_paths_from_mask(c_mask, epsilon, smooth_iters)
        if c_paths:
            shapes.append(make_shape_group(c_paths, palette[c_idx], grp_idx))
            grp_idx += 1

    if dark_colors:
        inner_dark = bytearray(n_px)
        for y in range(1, gh - 1):
            row_off = y * gw
            for x in range(1, gw - 1):
                idx = row_off + x
                if grid[idx] in dark_pal_indices:
                    touches_bg = False
                    for dy in (-1, 0, 1):
                        r_off = (y + dy) * gw
                        for dx in (-1, 0, 1):
                            if grid[r_off + x + dx] == -1:
                                touches_bg = True
                                break
                        if touches_bg:
                            break
                    if not touches_bg:
                        inner_dark[idx] = 1
        if sum(inner_dark) > 0:
            id_paths = build_paths_from_mask(inner_dark, epsilon * 0.9, max(4, smooth_iters - 2))
            if id_paths:
                shapes.append(make_shape_group(id_paths, palette[dark_colors[0]], grp_idx))
                grp_idx += 1
    else:
        for c_idx in dark_colors:
            c_mask = bytearray(1 if c == c_idx else 0 for c in grid)
            c_paths = build_paths_from_mask(c_mask, epsilon, smooth_iters)
            if c_paths:
                shapes.append(make_shape_group(c_paths, palette[c_idx], grp_idx))
                grp_idx += 1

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

    shared_pal_15 = build_shared_palette(frames, max_colors=15)
    shared_pal_11 = build_shared_palette(frames, max_colors=11)
    shared_pal_8 = build_shared_palette(frames, max_colors=8)

    presets = [
        (min(len(frames), 14), 220, shared_pal_15, 0.34, 10, 2, 1),
        (min(len(frames), 12), 195, shared_pal_15, 0.38, 9, 2, 0),
        (min(len(frames), 10), 170, shared_pal_11, 0.42, 8, 2, 0),
        (min(len(frames), 8), 145, shared_pal_11, 0.48, 7, 2, 0),
        (min(len(frames), 7), 122, shared_pal_8, 0.55, 6, 2, 0),
        (min(len(frames), 6), 104, shared_pal_8, 0.62, 5, 2, 0),
        (min(len(frames), 5), 88, shared_pal_8, 0.70, 5, 2, 0),
    ]

    best_tgs = None
    for max_f, grid_sz, pal, eps, s_iters, p_cnt, r_dig in presets:
        n_src = len(frames)
        if n_src > max_f:
            indices = [min(n_src - 1, int((i + 0.5) * n_src / float(max_f))) for i in range(max_f)]
            sub_frames = [frames[i] for i in indices]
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
                shared_palette=pal,
                smooth_iters=s_iters,
                passes=p_cnt,
                round_digits=r_dig,
                thicken_lines=False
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


def _eval_prop_samples(prop, fallback):
    if not isinstance(prop, dict):
        return [fallback]
    a = prop.get("a", 0)
    k = prop.get("k")
    if a == 0 or not isinstance(k, list):
        return [k if k is not None else fallback]
    samples = []
    for kf in k:
        if isinstance(kf, dict):
            if "s" in kf and kf["s"] is not None:
                samples.append(kf["s"])
            if "e" in kf and kf["e"] is not None:
                samples.append(kf["e"])
    return samples if samples else [fallback]


def _transform_pt(pt, mat):
    x, y = pt
    a, b, c, d, tx, ty = mat
    return (a * x + c * y + tx, b * x + d * y + ty)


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


def _ks_to_matrices(ks):
    if not isinstance(ks, dict):
        return [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    p_list = _eval_prop_samples(ks.get("p"), [0.0, 0.0])
    a_list = _eval_prop_samples(ks.get("a"), [0.0, 0.0])
    s_list = _eval_prop_samples(ks.get("s"), [100.0, 100.0])
    r_list = _eval_prop_samples(ks.get("r"), 0.0)

    n = max(len(p_list), len(a_list), len(s_list), len(r_list))
    mats = []
    for i in range(n):
        p = p_list[min(i, len(p_list) - 1)]
        anc = a_list[min(i, len(a_list) - 1)]
        sc = s_list[min(i, len(s_list) - 1)]
        rot = r_list[min(i, len(r_list) - 1)]

        px = float(p[0]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
        py = float(p[1]) if isinstance(p, (list, tuple)) and len(p) >= 2 else 0.0
        ax = float(anc[0]) if isinstance(anc, (list, tuple)) and len(anc) >= 2 else 0.0
        ay = float(anc[1]) if isinstance(anc, (list, tuple)) and len(anc) >= 2 else 0.0
        sx = (float(sc[0]) / 100.0) if isinstance(sc, (list, tuple)) and len(sc) >= 2 else 1.0
        sy = (float(sc[1]) / 100.0) if isinstance(sc, (list, tuple)) and len(sc) >= 2 else 1.0
        ang = math.radians(float(rot[0] if isinstance(rot, (list, tuple)) and rot else (rot or 0.0)))

        cos_a = math.cos(ang)
        sin_a = math.sin(ang)

        m_anc = (1.0, 0.0, 0.0, 1.0, -ax, -ay)
        m_sc = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        m_rot = (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0)
        m_pos = (1.0, 0.0, 0.0, 1.0, px, py)

        m = _mat_mul(m_pos, _mat_mul(m_rot, _mat_mul(m_sc, m_anc)))
        mats.append(m)
    return mats


def _collect_shape_points(items, parent_mats, pts_out):
    if not isinstance(items, list):
        return
    tr_mats = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
    for it in items:
        if isinstance(it, dict) and it.get("ty") == "tr":
            tr_mats = _ks_to_matrices(it)
            break

    cur_mats = []
    for pm in parent_mats:
        for tm in tr_mats:
            cur_mats.append(_mat_mul(pm, tm))

    for it in items:
        if not isinstance(it, dict):
            continue
        ty = it.get("ty")
        if ty == "gr":
            _collect_shape_points(it.get("it", []), cur_mats, pts_out)
        elif ty == "sh":
            for sh_val in _eval_prop_samples(it.get("ks"), None):
                if isinstance(sh_val, dict):
                    verts = sh_val.get("v", [])
                    for v in verts:
                        if isinstance(v, (list, tuple)) and len(v) >= 2:
                            pt = (float(v[0]), float(v[1]))
                            for m in cur_mats:
                                pts_out.append(_transform_pt(pt, m))
        elif ty == "rc":
            p_s = _eval_prop_samples(it.get("p"), [0.0, 0.0])
            s_s = _eval_prop_samples(it.get("s"), [0.0, 0.0])
            for p, s in zip(p_s, s_s):
                if isinstance(p, (list, tuple)) and isinstance(s, (list, tuple)) and len(p) >= 2 and len(s) >= 2:
                    cx, cy = float(p[0]), float(p[1])
                    hw, hh = float(s[0]) / 2.0, float(s[1]) / 2.0
                    for corner in ((cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)):
                        for m in cur_mats:
                            pts_out.append(_transform_pt(corner, m))
        elif ty == "el":
            p_s = _eval_prop_samples(it.get("p"), [0.0, 0.0])
            s_s = _eval_prop_samples(it.get("s"), [0.0, 0.0])
            for p, s in zip(p_s, s_s):
                if isinstance(p, (list, tuple)) and isinstance(s, (list, tuple)) and len(p) >= 2 and len(s) >= 2:
                    cx, cy = float(p[0]), float(p[1])
                    rx, ry = float(s[0]) / 2.0, float(s[1]) / 2.0
                    for corner in ((cx - rx, cy - ry), (cx + rx, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry)):
                        for m in cur_mats:
                            pts_out.append(_transform_pt(corner, m))


def _collect_lottie_bounds(base_lottie):
    layers = base_lottie.get("layers", [])
    by_ind = {}
    for lyr in layers:
        if isinstance(lyr, dict) and isinstance(lyr.get("ind"), int):
            by_ind[lyr["ind"]] = lyr

    def layer_chain_mats(lyr, seen=None):
        if seen is None:
            seen = set()
        ind = lyr.get("ind")
        if ind in seen:
            return [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)]
        if ind is not None:
            seen.add(ind)
        own = _ks_to_matrices(lyr.get("ks", {}))
        p_ind = lyr.get("parent")
        if isinstance(p_ind, int) and p_ind in by_ind:
            p_mats = layer_chain_mats(by_ind[p_ind], seen)
            res = []
            for pm in p_mats:
                for om in own:
                    res.append(_mat_mul(pm, om))
            return res
        return own

    pts = []
    for lyr in layers:
        if not isinstance(lyr, dict):
            continue
        if lyr.get("ty") == 4:
            mats = layer_chain_mats(lyr)
            _collect_shape_points(lyr.get("shapes", []), mats, pts)

    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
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
        anchor_x = (bx0 + bx1) / 2.0
        anchor_y = (by0 + by1) / 2.0
        fit_scale = min(fit_box / bw, fit_box / bh) * 100.0
    else:
        anchor_x = orig_w / 2.0
        anchor_y = orig_h / 2.0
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


def generate_tgs(src_kind, payload, effect_id):
    if src_kind == "lottie":
        return wrap_lottie_with_effect(payload, effect_id)

    if src_kind == "gif_frames":
        frames, total_frames = payload
        return build_animated_gif_tgs(frames, total_frames, effect_id)

    total_frames = 120 if effect_id != "none" else 60
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames)
    target_max = 512.0 if effect_id == "none" else 488.0

    presets = [
        (460, 26, 0.34, 1),
        (380, 20, 0.42, 1),
        (300, 15, 0.52, 0),
        (220, 11, 0.65, 0),
        (160, 8, 0.80, 0),
    ]
    best_tgs = None
    for grid_sz, max_c, eps, r_dig in presets:
        shapes = vectorize_pil_image(
            payload,
            grid_size=grid_sz,
            max_colors=max_c,
            epsilon=eps,
            target_max=target_max,
            smooth_iters=10,
            passes=2,
            round_digits=r_dig,
            thicken_lines=False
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
                    "nm": "vector_layer",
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
        gz = gzip.compress(json.dumps(lottie, separators=(",", ":")).encode("utf-8"), compresslevel=9)
        best_tgs = gz
        if len(gz) <= 62 * 1024:
            break
    return best_tgs


def load_image_from_bytes(raw_bytes, is_svg=False):
    if is_svg:
        png_bytes = cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    else:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    return remove_solid_bg_if_opaque(im)
