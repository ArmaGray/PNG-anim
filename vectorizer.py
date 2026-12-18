import io
import os
import json
import gzip
import math
import zipfile
import shutil
import subprocess
import tempfile
import copy
from PIL import Image, ImageFilter
from effects import apply_effect_to_lottie

try:
    import cairosvg
    HAS_CAIROSVG = True
except Exception:
    HAS_CAIROSVG = False


def rasterize_svg_if_needed(raw_bytes):
    if HAS_CAIROSVG:
        try:
            return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
        except Exception:
            pass
    return raw_bytes


def _is_video_bytes(raw_bytes):
    if len(raw_bytes) < 16:
        return False
    if raw_bytes[4:8] == b"ftyp":
        return True
    if raw_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return True
    return False


def _remove_solid_bg_floodfill(im):
    im = im.convert("RGBA")
    w, h = im.size
    if w < 4 or h < 4:
        return im
    px = list(im.getdata())
    transparent_cnt = sum(1 for p in px if p[3] < 40)
    if transparent_cnt > len(px) * 0.18:
        return im

    corners = [px[0], px[w - 1], px[(h - 1) * w], px[h * w - 1]]
    opaque_corners = [c for c in corners if c[3] >= 200]
    if len(opaque_corners) < 2:
        return im

    bg_r = sum(c[0] for c in opaque_corners) // len(opaque_corners)
    bg_g = sum(c[1] for c in opaque_corners) // len(opaque_corners)
    bg_b = sum(c[2] for c in opaque_corners) // len(opaque_corners)

    if max(abs(c[0] - bg_r) + abs(c[1] - bg_g) + abs(c[2] - bg_b) for c in opaque_corners) > 45:
        return im

    visited = bytearray(w * h)
    stack = []
    for x in range(w):
        stack.append(x)
        stack.append((h - 1) * w + x)
    for y in range(1, h - 1):
        stack.append(y * w)
        stack.append(y * w + (w - 1))

    new_px = list(px)
    while stack:
        idx = stack.pop()
        if visited[idx]:
            continue
        visited[idx] = 1
        r, g, b, a = px[idx]
        if a < 40:
            new_px[idx] = (0, 0, 0, 0)
            is_bg = True
        else:
            dist = abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b)
            if dist <= 48:
                new_px[idx] = (0, 0, 0, 0)
                is_bg = True
            else:
                is_bg = False
        if is_bg:
            x = idx % w
            y = idx // w
            if x > 0 and not visited[idx - 1]:
                stack.append(idx - 1)
            if x + 1 < w and not visited[idx + 1]:
                stack.append(idx + 1)
            if y > 0 and not visited[idx - w]:
                stack.append(idx - w)
            if y + 1 < h and not visited[idx + w]:
                stack.append(idx + w)

    out = Image.new("RGBA", (w, h))
    out.putdata(new_px)
    return out


def extract_animation_frames(raw_bytes, is_video=False):
    frames = []
    durations_ms = []

    if is_video or _is_video_bytes(raw_bytes):
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            tmp_dir = tempfile.mkdtemp(prefix="vid_frames_")
            try:
                in_path = os.path.join(tmp_dir, "input_vid")
                with open(in_path, "wb") as f:
                    f.write(raw_bytes)
                out_pattern = os.path.join(tmp_dir, "frame_%04d.png")
                fps_out = 20
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", in_path, "-vf", f"fps={fps_out}", "-frames:v", "120", out_pattern],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=25
                )
                files = sorted(fn for fn in os.listdir(tmp_dir) if fn.startswith("frame_") and fn.endswith(".png"))
                step_ms = 1000.0 / fps_out
                for fn in files:
                    with Image.open(os.path.join(tmp_dir, fn)) as im:
                        fr = _remove_solid_bg_floodfill(im.convert("RGBA"))
                        frames.append(fr)
                        durations_ms.append(step_ms)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    if not frames:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                n_frames = getattr(im, "n_frames", 1)
                for idx in range(min(n_frames, 120)):
                    im.seek(idx)
                    dur = im.info.get("duration", 50)
                    if not dur or dur < 15:
                        dur = 50
                    fr = _remove_solid_bg_floodfill(im.convert("RGBA"))
                    frames.append(fr)
                    durations_ms.append(float(dur))
        except Exception:
            pass

    if not frames:
        raise ValueError("Не удалось извлечь кадры анимации")

    total_ms = sum(durations_ms)
    total_ms = max(240.0, min(total_ms, 3000.0))
    total_frames = max(12, min(180, int(round(total_ms * 60.0 / 1000.0))))
    return frames, total_frames


def _rgb_metrics(rgb):
    r, g, b = rgb
    mx = max(r, g, b)
    mn = min(r, g, b)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = (mx - mn) / float(mx) if mx > 0 else 0.0
    return lum, sat


def _dist_sq(c1, c2):
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return dr * dr + dg * dg + db * db


def extract_clean_palette(images_list, max_colors=15):
    strips = []
    for im in images_list:
        small = im.resize((72, 72), Image.Resampling.BILINEAR)
        strips.append(small)

    canvas = Image.new("RGBA", (72 * len(strips), 72), (0, 0, 0, 0))
    for i, s in enumerate(strips):
        canvas.paste(s, (i * 72, 0))

    px = list(canvas.getdata())
    opaque_rgb = []
    dark_pixels = []
    white_pixels = []
    vivid_pixels = []

    for r, g, b, a in px:
        if a < 175:
            continue
        lum, sat = _rgb_metrics((r, g, b))
        if lum < 115:
            dark_pixels.append((r, g, b))
        elif lum >= 224 and sat <= 0.14:
            white_pixels.append((r, g, b))
        else:
            opaque_rgb.append((r, g, b))
            if sat >= 0.42:
                vivid_pixels.append((r, g, b))

    palette = []
    has_dark_outline = len(dark_pixels) >= max(6, int(len(px) * 0.0012))

    if dark_pixels:
        dark_pixels.sort(key=lambda c: c[0] + c[1] + c[2])
        sample_d = dark_pixels[:max(1, len(dark_pixels) // 3)]
        dr = sum(c[0] for c in sample_d) // len(sample_d)
        dg = sum(c[1] for c in sample_d) // len(sample_d)
        db = sum(c[2] for c in sample_d) // len(sample_d)
        if max(dr, dg, db) - min(dr, dg, db) <= 18 and max(dr, dg, db) < 65:
            avg_d = (dr + dg + db) // 3
            palette.append((avg_d, avg_d, avg_d))
        else:
            palette.append((dr, dg, db))

    if white_pixels:
        palette.append((255, 255, 255))

    if vivid_pixels:
        v_img = Image.new("RGB", (len(vivid_pixels), 1))
        v_img.putdata(vivid_pixels)
        vq = v_img.quantize(colors=min(12, max(2, len(vivid_pixels))), method=Image.Quantize.MEDIANCUT)
        vp = vq.getpalette() or []
        v_counts = sorted(vq.getcolors() or [], reverse=True)
        for _, idx in v_counts:
            c = (vp[idx * 3], vp[idx * 3 + 1], vp[idx * 3 + 2])
            if all(_dist_sq(c, ex) > 450 for ex in palette):
                palette.append(c)
            if len(palette) >= max_colors - 3:
                break

    if opaque_rgb:
        m_img = Image.new("RGB", (len(opaque_rgb), 1))
        m_img.putdata(opaque_rgb)
        mq = m_img.quantize(colors=min(48, max(4, len(opaque_rgb))), method=Image.Quantize.MEDIANCUT)
        mp = mq.getpalette() or []
        m_counts = sorted(mq.getcolors() or [], reverse=True)
        for _, idx in m_counts:
            c = (mp[idx * 3], mp[idx * 3 + 1], mp[idx * 3 + 2])
            if all(_dist_sq(c, ex) > 420 for ex in palette):
                palette.append(c)
            if len(palette) >= max_colors:
                break

    if not palette:
        palette = [(0, 0, 0), (255, 255, 255)]

    return palette[:max_colors], has_dark_outline


def _clean_outer_fringe(grid, palette, has_dark_outline):
    h = len(grid)
    w = len(grid[0]) if h else 0
    if w < 3 or h < 3:
        return grid

    lums = [_rgb_metrics(c)[0] for c in palette]
    for _ in range(2):
        nxt = [row[:] for row in grid]
        for y in range(1, h - 1):
            row = grid[y]
            for x in range(1, w - 1):
                c = row[x]
                if c < 0:
                    continue
                if has_dark_outline and lums[c] < 115:
                    continue
                nbs = (
                    grid[y - 1][x], grid[y + 1][x],
                    grid[y][x - 1], grid[y][x + 1],
                    grid[y - 1][x - 1], grid[y - 1][x + 1],
                    grid[y + 1][x - 1], grid[y + 1][x + 1],
                )
                trans_cnt = sum(1 for v in nbs if v < 0)
                if trans_cnt < 2:
                    continue
                same_cnt = sum(1 for v in nbs if v == c)
                if same_cnt <= 2:
                    cand = {}
                    for v in nbs:
                        if v >= 0 and v != c:
                            cand[v] = cand.get(v, 0) + 1
                    if cand:
                        best_c, best_n = max(cand.items(), key=lambda kv: kv[1])
                        if best_n >= 2:
                            nxt[y][x] = best_c
        grid = nxt
    return grid


def _clean_grid_noise(grid, palette, has_dark_outline):
    h = len(grid)
    w = len(grid[0]) if h else 0
    if w < 3 or h < 3:
        return grid
    lums = [_rgb_metrics(c)[0] for c in palette]
    nxt = [row[:] for row in grid]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = grid[y][x]
            if c < 0:
                continue
            if has_dark_outline and lums[c] < 115:
                continue
            nbs = (grid[y - 1][x], grid[y + 1][x], grid[y][x - 1], grid[y][x + 1])
            same = sum(1 for v in nbs if v == c)
            if same == 0:
                cand = {}
                for v in nbs:
                    if v >= 0:
                        cand[v] = cand.get(v, 0) + 1
                if cand:
                    best_c, best_n = max(cand.items(), key=lambda kv: kv[1])
                    if best_n >= 2:
                        nxt[y][x] = best_c
    return nxt


def _dilate_mask_4_if_large(mask, min_area=45):
    h = len(mask)
    w = len(mask[0]) if h else 0
    area = sum(sum(row) for row in mask)
    if area < min_area:
        return mask
    out = [row[:] for row in mask]
    for y in range(1, h - 1):
        row = mask[y]
        for x in range(1, w - 1):
            if row[x]:
                out[y - 1][x] = 1
                out[y + 1][x] = 1
                out[y][x - 1] = 1
                out[y][x + 1] = 1
    return out


def _trace_mask_contours(mask):
    h = len(mask)
    w = len(mask[0]) if h else 0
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
        while guard < 20000:
            guard += 1
            nxts = edges.get(curr)
            if not nxts:
                break
            if len(nxts) == 1 or prev_dir is None:
                nxt = nxts.pop(0)
            else:
                best_i = 0
                best_score = -999
                for idx_n, cand in enumerate(nxts):
                    dx = cand[0] - curr[0]
                    dy = cand[1] - curr[1]
                    cross = prev_dir[0] * dy - prev_dir[1] * dx
                    dot = prev_dir[0] * dx + prev_dir[1] * dy
                    score = 2 if cross > 0 else (1 if dot > 0 else 0)
                    if score > best_score:
                        best_score = score
                        best_i = idx_n
                nxt = nxts.pop(best_i)
            if not nxts:
                del edges[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append(curr)

        if len(loop) >= 3:
            cleaned = []
            n_l = len(loop)
            for i in range(n_l):
                p0 = loop[(i - 1) % n_l]
                p1 = loop[i]
                p2 = loop[(i + 1) % n_l]
                if (p1[0] - p0[0]) * (p2[1] - p1[1]) != (p1[1] - p0[1]) * (p2[0] - p1[0]):
                    cleaned.append(p1)
            if len(cleaned) >= 3:
                loops.append(cleaned)
    return loops


def _smooth_polygon(pts, iterations=4, sharp_cos=-0.25):
    n = len(pts)
    if n < 4:
        return pts
    cur = [(float(x), float(y)) for x, y in pts]
    for _ in range(iterations):
        m = len(cur)
        nxt = []
        for i in range(m):
            p_prev = cur[(i - 1) % m]
            p_curr = cur[i]
            p_next = cur[(i + 1) % m]
            v1x = p_curr[0] - p_prev[0]
            v1y = p_curr[1] - p_prev[1]
            v2x = p_next[0] - p_curr[0]
            v2y = p_next[1] - p_curr[1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 1e-6 and l2 > 1e-6:
                cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_a < sharp_cos:
                    nxt.append(p_curr)
                    continue
            nxt.append((
                0.25 * p_prev[0] + 0.5 * p_curr[0] + 0.25 * p_next[0],
                0.25 * p_prev[1] + 0.5 * p_curr[1] + 0.25 * p_next[1],
            ))
        cur = nxt
    return cur


def _rdp_closed(pts, epsilon):
    n = len(pts)
    if n < 5 or epsilon <= 0:
        return pts
    split_idx = 0
    max_d = -1.0
    p0 = pts[0]
    for i in range(1, n):
        d = (pts[i][0] - p0[0]) ** 2 + (pts[i][1] - p0[1]) ** 2
        if d > max_d:
            max_d = d
            split_idx = i

    def _simplify_open(seq):
        m = len(seq)
        if m <= 2:
            return seq
        keep = bytearray(m)
        keep[0] = 1
        keep[m - 1] = 1
        stack = [(0, m - 1)]
        eps_sq = epsilon * epsilon
        while stack:
            a, b = stack.pop()
            if b - a <= 1:
                continue
            ax, ay = seq[a]
            bx, by = seq[b]
            dx = bx - ax
            dy = by - ay
            len_sq = dx * dx + dy * dy
            best_i = -1
            best_dsq = -1.0
            for idx in range(a + 1, b):
                px, py = seq[idx]
                if len_sq < 1e-9:
                    dsq = (px - ax) ** 2 + (py - ay) ** 2
                else:
                    t = ((px - ax) * dx + (py - ay) * dy) / len_sq
                    t = max(0.0, min(1.0, t))
                    proj_x = ax + t * dx
                    proj_y = ay + t * dy
                    dsq = (px - proj_x) ** 2 + (py - proj_y) ** 2
                if dsq > best_dsq:
                    best_dsq = dsq
                    best_i = idx
            if best_dsq > eps_sq and best_i != -1:
                keep[best_i] = 1
                stack.append((a, best_i))
                stack.append((best_i, b))
        return [seq[i] for i in range(m) if keep[i]]

    part1 = _simplify_open(pts[:split_idx + 1])
    part2 = _simplify_open(pts[split_idx:] + [pts[0]])
    res = part1[:-1] + part2[:-1]
    return res if len(res) >= 3 else pts


def _fit_bezier_tangents(pts, scale_x, scale_y, off_x, off_y, round_digits=1, sharp_cos=-0.25):
    n = len(pts)
    verts = []
    in_t = []
    out_t = []

    scaled = [(off_x + x * scale_x, off_y + y * scale_y) for x, y in pts]

    for i in range(n):
        p_prev = scaled[(i - 1) % n]
        p_curr = scaled[i]
        p_next = scaled[(i + 1) % n]

        vx = round(p_curr[0], round_digits) if round_digits > 0 else int(round(p_curr[0]))
        vy = round(p_curr[1], round_digits) if round_digits > 0 else int(round(p_curr[1]))
        verts.append([vx, vy])

        v1x = p_curr[0] - p_prev[0]
        v1y = p_curr[1] - p_prev[1]
        v2x = p_next[0] - p_curr[0]
        v2y = p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)

        is_sharp = False
        if l1 > 1e-5 and l2 > 1e-5:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a < sharp_cos:
                is_sharp = True

        if is_sharp or l1 < 1e-5 or l2 < 1e-5:
            in_t.append([0, 0])
            out_t.append([0, 0])
        else:
            tx = (p_next[0] - p_prev[0]) * 0.18
            ty = (p_next[1] - p_prev[1]) * 0.18
            max_in = l1 * 0.35
            max_out = l2 * 0.35
            t_len = math.hypot(tx, ty)
            if t_len > 1e-5:
                s_in = min(1.0, max_in / t_len)
                s_out = min(1.0, max_out / t_len)
                ix, iy = -tx * s_in, -ty * s_in
                ox, oy = tx * s_out, ty * s_out
            else:
                ix = iy = ox = oy = 0.0

            if round_digits > 0:
                in_t.append([round(ix, round_digits), round(iy, round_digits)])
                out_t.append([round(ox, round_digits), round(oy, round_digits)])
            else:
                in_t.append([int(round(ix)), int(round(iy))])
                out_t.append([int(round(ox)), int(round(oy))])

    return {"c": True, "v": verts, "i": in_t, "o": out_t}


def _polygon_signed_area(pts):
    n = len(pts)
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area * 0.5


def vectorize_pil_image(
    im,
    target_max=512.0,
    grid_size=240,
    max_colors=15,
    epsilon=0.45,
    round_digits=1,
    shared_palette=None,
    shared_has_dark=None,
    fixed_bbox=None
):
    im = _remove_solid_bg_floodfill(im.convert("RGBA"))
    bbox = fixed_bbox if fixed_bbox else im.getbbox()
    if not bbox:
        return []

    cropped = im.crop(bbox)
    cw, ch = cropped.size
    if cw <= 0 or ch <= 0:
        return []

    scale_target = target_max / float(max(cw, ch))
    final_w = cw * scale_target
    final_h = ch * scale_target
    off_x = (512.0 - final_w) * 0.5
    off_y = (512.0 - final_h) * 0.5

    g_scale = grid_size / float(max(cw, ch))
    gw = max(8, int(round(cw * g_scale)))
    gh = max(8, int(round(ch * g_scale)))

    resized = cropped.resize((gw, gh), Image.Resampling.BILINEAR)
    if shared_palette is not None:
        palette = shared_palette
        has_dark_outline = bool(shared_has_dark)
    else:
        palette, has_dark_outline = extract_clean_palette([resized], max_colors=max_colors)

    px = list(resized.getdata())
    rgb_cache = {}
    grid = [[-1] * gw for _ in range(gh)]
    fg_mask = [[0] * gw for _ in range(gh)]

    for y in range(gh):
        row = grid[y]
        fg_row = fg_mask[y]
        base = y * gw
        for x in range(gw):
            r, g, b, a = px[base + x]
            if a < 175:
                continue
            fg_row[x] = 1
            key = (r >> 2, g >> 2, b >> 2)
            idx_c = rgb_cache.get(key)
            if idx_c is None:
                best_i = 0
                best_d = 10**12
                for i_p, pc in enumerate(palette):
                    d = _dist_sq((r, g, b), pc)
                    if d < best_d:
                        best_d = d
                        best_i = i_p
                rgb_cache[key] = best_i
                idx_c = best_i
            row[x] = idx_c

    grid = _clean_outer_fringe(grid, palette, has_dark_outline)
    grid = _clean_grid_noise(grid, palette, has_dark_outline)

    scale_x = final_w / float(gw)
    scale_y = final_h / float(gh)
    min_loop_area = max(1.5, (gw * gh) * 0.00012)

    lums = [_rgb_metrics(c)[0] for c in palette]
    dark_indices = [i for i, l in enumerate(lums) if l < 115] if has_dark_outline else []
    non_dark_indices = [i for i in range(len(palette)) if i not in dark_indices]

    non_dark_indices.sort(
        key=lambda idx_c: sum(1 for y in range(gh) for x in range(gw) if grid[y][x] == idx_c),
        reverse=True
    )

    shapes_layers = []

    def _build_shape_group(mask_to_trace, rgb_color, idx_tag):
        loops = _trace_mask_contours(mask_to_trace)
        if not loops:
            return None
        items = []
        for lp in loops:
            sm = _smooth_polygon(lp, iterations=4, sharp_cos=-0.25)
            simp = _rdp_closed(sm, epsilon)
            if len(simp) < 3:
                continue
            if abs(_polygon_signed_area(simp)) < min_loop_area:
                continue
            bez = _fit_bezier_tangents(simp, scale_x, scale_y, off_x, off_y, round_digits=round_digits, sharp_cos=-0.25)
            items.append({
                "ty": "sh",
                "d": 1,
                "ks": {"a": 0, "k": bez},
                "nm": f"p_{idx_tag}"
            })
        if not items:
            return None
        items.append({
            "ty": "fl",
            "c": {"a": 0, "k": [round(rgb_color[0] / 255.0, 4), round(rgb_color[1] / 255.0, 4), round(rgb_color[2] / 255.0, 4), 1]},
            "o": {"a": 0, "k": 100},
            "r": 1,
            "nm": "fill"
        })
        items.append({
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
            "nm": "tr"
        })
        return {"ty": "gr", "it": items, "nm": f"g_{idx_tag}"}

    # 1. Базовая подложка контура (рисуется самой первой — внизу)
    if dark_indices:
        main_dark_rgb = palette[dark_indices[0]]
        base_grp = _build_shape_group(fg_mask, main_dark_rgb, "base")
        if base_grp:
            shapes_layers.append(base_grp)

    # 2. Цветные и белые заливки поверх подложки (микронахлёст только для крупных областей)
    for c_idx in non_dark_indices:
        c_mask = [[1 if grid[y][x] == c_idx else 0 for x in range(gw)] for y in range(gh)]
        c_mask = _dilate_mask_4_if_large(c_mask, min_area=45)
        grp = _build_shape_group(c_mask, palette[c_idx], f"c_{c_idx}")
        if grp:
            shapes_layers.append(grp)

    # 3. Внутренние тёмные детали поверх цветных заливок (глаза, рот, усы)
    for d_idx in dark_indices:
        d_mask = [[0] * gw for _ in range(gh)]
        has_inner = False
        for y in range(1, gh - 1):
            for x in range(1, gw - 1):
                if grid[y][x] == d_idx:
                    # Проверяем, что это не самый внешний пиксель у прозрачного фона
                    if fg_mask[y - 1][x] and fg_mask[y + 1][x] and fg_mask[y][x - 1] and fg_mask[y][x + 1]:
                        d_mask[y][x] = 1
                        has_inner = True
        if has_inner:
            grp = _build_shape_group(d_mask, palette[d_idx], f"d_{d_idx}")
            if grp:
                shapes_layers.append(grp)

    # В Lottie первый элемент массива shapes рисуется СВЕРХУ, поэтому разворачиваем
    shapes_layers.reverse()
    return shapes_layers


def _pack_lottie_tgs(lottie_dict):
    raw_json = json.dumps(lottie_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=9)


def build_animated_gif_tgs(frames, total_frames, effect_id="none"):
    target_max = 512.0 if effect_id == "none" else 488.0
    cleaned_frames = [_remove_solid_bg_floodfill(f.convert("RGBA")) for f in frames]

    union_box = None
    for f in cleaned_frames:
        b = f.getbbox()
        if b:
            if union_box is None:
                union_box = list(b)
            else:
                union_box[0] = min(union_box[0], b[0])
                union_box[1] = min(union_box[1], b[1])
                union_box[2] = max(union_box[2], b[2])
                union_box[3] = max(union_box[3], b[3])

    if not union_box:
        raise ValueError("Пустые кадры анимации")
    union_box = tuple(union_box)

    presets = [
        (16, 210, 15, 0.42, 1),
        (14, 185, 14, 0.48, 1),
        (12, 165, 13, 0.55, 0),
        (10, 145, 11, 0.62, 0),
        (8, 125, 10, 0.70, 0),
        (7, 108, 9, 0.78, 0),
        (6, 92, 8, 0.85, 0),
    ]

    last_tgs = None
    for max_f, g_size, m_col, eps, r_dig in presets:
        n_src = len(cleaned_frames)
        if n_src <= max_f:
            sampled = cleaned_frames
        else:
            sampled = [cleaned_frames[int((i + 0.5) * n_src / max_f)] for i in range(max_f)]

        n_f = len(sampled)
        ticks_per_frame = max(2, int(round(total_frames / float(n_f))))
        aligned_total = ticks_per_frame * n_f
        if aligned_total > 180:
            ticks_per_frame = max(2, 180 // n_f)
            aligned_total = ticks_per_frame * n_f

        shared_pal, shared_dark = extract_clean_palette(sampled, max_colors=m_col)

        layers = []
        for idx, fr in enumerate(sampled):
            shapes = vectorize_pil_image(
                fr,
                target_max=target_max,
                grid_size=g_size,
                max_colors=m_col,
                epsilon=eps,
                round_digits=r_dig,
                shared_palette=shared_pal,
                shared_has_dark=shared_dark,
                fixed_bbox=union_box
            )
            ip_f = idx * ticks_per_frame
            op_f = (idx + 1) * ticks_per_frame
            layers.append({
                "ddd": 0,
                "ind": idx + 1,
                "ty": 4,
                "nm": f"f_{idx}",
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256, 256, 0]},
                    "a": {"a": 0, "k": [256, 256, 0]},
                    "s": {"a": 0, "k": [100, 100, 100]}
                },
                "ao": 0,
                "shapes": shapes,
                "ip": ip_f,
                "op": op_f,
                "st": ip_f,
                "bm": 0
            })

        lottie = {
            "v": "5.7.4",
            "fr": 60,
            "ip": 0,
            "op": aligned_total,
            "w": 512,
            "h": 512,
            "nm": "tgs_anim",
            "ddd": 0,
            "assets": [],
            "layers": layers
        }

        if effect_id and effect_id != "none":
            lottie = apply_effect_to_lottie(lottie, effect_id)

        tgs_bytes = _pack_lottie_tgs(lottie)
        last_tgs = tgs_bytes
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes

    return last_tgs


def _eval_prop(prop, t):
    if not isinstance(prop, dict):
        return prop
    if prop.get("a", 0) == 0:
        return prop.get("k")
    kfs = prop.get("k")
    if not isinstance(kfs, list) or not kfs:
        return prop.get("k")
    val = kfs[0].get("s", [0, 0, 0])
    for kf in kfs:
        if t >= kf.get("t", 0):
            if "s" in kf:
                val = kf["s"]
    return val


def _sample_bezier_bounds(bez, mat_fn, bounds):
    verts = bez.get("v") or []
    in_t = bez.get("i") or []
    out_t = bez.get("o") or []
    n = len(verts)
    if n == 0:
        return
    for i in range(n):
        p0 = verts[i]
        p3 = verts[(i + 1) % n]
        o0 = out_t[i] if i < len(out_t) else [0, 0]
        i1 = in_t[(i + 1) % n] if (i + 1) % n < len(in_t) else [0, 0]
        p1 = [p0[0] + o0[0], p0[1] + o0[1]]
        p2 = [p3[0] + i1[0], p3[1] + i1[1]]
        for step in range(5):
            u = step / 4.0
            uu = 1.0 - u
            x = (uu**3) * p0[0] + 3 * (uu**2) * u * p1[0] + 3 * uu * (u**2) * p2[0] + (u**3) * p3[0]
            y = (uu**3) * p0[1] + 3 * (uu**2) * u * p1[1] + 3 * uu * (u**2) * p2[1] + (u**3) * p3[1]
            wx, wy = mat_fn(x, y)
            bounds[0] = min(bounds[0], wx)
            bounds[1] = min(bounds[1], wy)
            bounds[2] = max(bounds[2], wx)
            bounds[3] = max(bounds[3], wy)


def _collect_lottie_bounds(lottie_data):
    layers = lottie_data.get("layers") or []
    if not layers:
        return None
    by_ind = {lyr.get("ind"): lyr for lyr in layers if "ind" in lyr}
    ip = int(lottie_data.get("ip", 0))
    op = int(lottie_data.get("op", 60))
    sample_times = sorted(set([ip, op, (ip + op) // 2] + [ip + int((op - ip) * k / 8.0) for k in range(9)]))

    bounds = [10**9, 10**9, -10**9, -10**9]
    found = False

    def _layer_transform(lyr, t, visited=None):
        if visited is None:
            visited = set()
        ind = lyr.get("ind")
        if ind is not None:
            if ind in visited:
                return lambda x, y: (x, y)
            visited.add(ind)

        ks = lyr.get("ks") or {}
        p = _eval_prop(ks.get("p"), t) or [0, 0]
        a = _eval_prop(ks.get("a"), t) or [0, 0]
        s = _eval_prop(ks.get("s"), t) or [100, 100]
        r = _eval_prop(ks.get("r"), t) or 0
        if isinstance(r, list):
            r = r[0] if r else 0

        rad = math.radians(float(r))
        cos_r = math.cos(rad)
        sin_r = math.sin(rad)
        sx = float(s[0]) / 100.0
        sy = float(s[1]) / 100.0
        ax, ay = float(a[0]), float(a[1])
        px, py = float(p[0]), float(p[1])

        parent_fn = None
        p_ind = lyr.get("parent")
        if p_ind is not None and p_ind in by_ind:
            parent_fn = _layer_transform(by_ind[p_ind], t, visited)

        def _fn(x, y):
            dx = (x - ax) * sx
            dy = (y - ay) * sy
            rx = dx * cos_r - dy * sin_r + px
            ry = dx * sin_r + dy * cos_r + py
            if parent_fn:
                return parent_fn(rx, ry)
            return rx, ry

        return _fn

    def _walk_items(items, mat_fn, t):
        nonlocal found
        tr_item = next((it for it in items if it.get("ty") == "tr"), None)
        cur_fn = mat_fn
        if tr_item:
            tp = _eval_prop(tr_item.get("p"), t) or [0, 0]
            ta = _eval_prop(tr_item.get("a"), t) or [0, 0]
            ts = _eval_prop(tr_item.get("s"), t) or [100, 100]
            tr_deg = _eval_prop(tr_item.get("r"), t) or 0
            if isinstance(tr_deg, list):
                tr_deg = tr_deg[0] if tr_deg else 0
            rad = math.radians(float(tr_deg))
            cr, sr = math.cos(rad), math.sin(rad)
            tsx, tsy = float(ts[0]) / 100.0, float(ts[1]) / 100.0
            tax, tay = float(ta[0]), float(ta[1])
            tpx, tpy = float(tp[0]), float(tp[1])

            def _sub_fn(x, y, prev=mat_fn):
                dx = (x - tax) * tsx
                dy = (y - tay) * tsy
                rx = dx * cr - dy * sr + tpx
                ry = dx * sr + dy * cr + tpy
                return prev(rx, ry)

            cur_fn = _sub_fn

        for it in items:
            ty = it.get("ty")
            if ty == "gr":
                _walk_items(it.get("it") or [], cur_fn, t)
            elif ty == "sh":
                ks = it.get("ks") or {}
                if ks.get("a", 0) == 0 and isinstance(ks.get("k"), dict):
                    _sample_bezier_bounds(ks["k"], cur_fn, bounds)
                    found = True
                elif isinstance(ks.get("k"), list):
                    for kf in ks["k"]:
                        if isinstance(kf.get("s"), dict):
                            _sample_bezier_bounds(kf["s"], cur_fn, bounds)
                            found = True
            elif ty == "rc":
                sz = _eval_prop(it.get("s"), t) or [0, 0]
                ps = _eval_prop(it.get("p"), t) or [0, 0]
                for sx_s in (-0.5, 0.5):
                    for sy_s in (-0.5, 0.5):
                        wx, wy = cur_fn(ps[0] + sx_s * sz[0], ps[1] + sy_s * sz[1])
                        bounds[0] = min(bounds[0], wx)
                        bounds[1] = min(bounds[1], wy)
                        bounds[2] = max(bounds[2], wx)
                        bounds[3] = max(bounds[3], wy)
                        found = True
            elif ty == "el":
                sz = _eval_prop(it.get("s"), t) or [0, 0]
                ps = _eval_prop(it.get("p"), t) or [0, 0]
                for sx_s in (-0.5, 0.5):
                    for sy_s in (-0.5, 0.5):
                        wx, wy = cur_fn(ps[0] + sx_s * sz[0], ps[1] + sy_s * sz[1])
                        bounds[0] = min(bounds[0], wx)
                        bounds[1] = min(bounds[1], wy)
                        bounds[2] = max(bounds[2], wx)
                        bounds[3] = max(bounds[3], wy)
                        found = True

    for t in sample_times:
        for lyr in layers:
            if lyr.get("ty") == 4:
                fn = _layer_transform(lyr, t)
                _walk_items(lyr.get("shapes") or [], fn, t)

    if not found or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    return tuple(bounds)


def wrap_lottie_with_effect(raw_lottie, effect_id="none"):
    data = copy.deepcopy(raw_lottie)
    orig_w = float(data.get("w") or 512)
    orig_h = float(data.get("h") or 512)
    target_max = 512.0 if effect_id == "none" else 488.0

    bounds = _collect_lottie_bounds(data)
    if bounds:
        min_x, min_y, max_x, max_y = bounds
        bw = max_x - min_x
        bh = max_y - min_y
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
        scale = (target_max / max(bw, bh)) * 100.0
    else:
        cx = orig_w * 0.5
        cy = orig_h * 0.5
        scale = (target_max / max(orig_w, orig_h)) * 100.0

    ip = int(data.get("ip", 0))
    op = int(data.get("op", 60))
    fr = float(data.get("fr") or 60.0)
    if fr != 60.0 and fr > 0:
        ratio = 60.0 / fr
        ip = int(round(ip * ratio))
        op = int(round(op * ratio))
        for lyr in data.get("layers") or []:
            lyr["ip"] = int(round(lyr.get("ip", 0) * ratio))
            lyr["op"] = int(round(lyr.get("op", op) * ratio))
            lyr["st"] = int(round(lyr.get("st", 0) * ratio))

    if op - ip > 180:
        op = ip + 180

    layers = data.get("layers") or []
    max_ind = max((int(lyr.get("ind", 0)) for lyr in layers), default=0)
    ctrl_ind = max_ind + 1

    for lyr in layers:
        if "parent" not in lyr:
            lyr["parent"] = ctrl_ind

    ctrl_layer = {
        "ddd": 0,
        "ind": ctrl_ind,
        "ty": 3,
        "nm": "fit_controller",
        "sr": 1,
        "ks": {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": 0},
            "p": {"a": 0, "k": [256, 256, 0]},
            "a": {"a": 0, "k": [round(cx, 2), round(cy, 2), 0]},
            "s": {"a": 0, "k": [round(scale, 3), round(scale, 3), 100]}
        },
        "ao": 0,
        "ip": ip,
        "op": op,
        "st": ip,
        "bm": 0
    }
    layers.append(ctrl_layer)

    data["w"] = 512
    data["h"] = 512
    data["fr"] = 60
    data["ip"] = ip
    data["op"] = op
    data["tgs"] = 1
    data["layers"] = layers

    if effect_id and effect_id != "none":
        data = apply_effect_to_lottie(data, effect_id)

    return _pack_lottie_tgs(data)


def generate_tgs(src_tuple, effect_id="none"):
    kind = src_tuple[0]

    if kind == "lottie":
        raw_lottie = src_tuple[1]
        return wrap_lottie_with_effect(raw_lottie, effect_id=effect_id)

    if kind == "gif_frames":
        if len(src_tuple) == 2 and isinstance(src_tuple[1], tuple):
            frames, total_frames = src_tuple[1]
        elif len(src_tuple) >= 3:
            frames, total_frames = src_tuple[1], src_tuple[2]
        else:
            frames = src_tuple[1]
            total_frames = max(12, min(180, len(frames) * 3))
        return build_animated_gif_tgs(frames, total_frames, effect_id=effect_id)

    if kind == "image":
        im = src_tuple[1]
        target_max = 512.0 if effect_id == "none" else 488.0
        presets = [
            (360, 24, 0.35, 1),
            (280, 18, 0.42, 1),
            (220, 14, 0.50, 0),
            (170, 11, 0.60, 0),
        ]
        last_tgs = None
        for g_size, m_col, eps, r_dig in presets:
            shapes = vectorize_pil_image(
                im,
                target_max=target_max,
                grid_size=g_size,
                max_colors=m_col,
                epsilon=eps,
                round_digits=r_dig
            )
            lottie = {
                "v": "5.7.4",
                "fr": 60,
                "ip": 0,
                "op": 60,
                "w": 512,
                "h": 512,
                "nm": "tgs_static",
                "ddd": 0,
                "assets": [],
                "layers": [{
                    "ddd": 0,
                    "ind": 1,
                    "ty": 4,
                    "nm": "main",
                    "sr": 1,
                    "ks": {
                        "o": {"a": 0, "k": 100},
                        "r": {"a": 0, "k": 0},
                        "p": {"a": 0, "k": [256, 256, 0]},
                        "a": {"a": 0, "k": [256, 256, 0]},
                        "s": {"a": 0, "k": [100, 100, 100]}
                    },
                    "ao": 0,
                    "shapes": shapes,
                    "ip": 0,
                    "op": 60,
                    "st": 0,
                    "bm": 0
                }]
            }
            if effect_id and effect_id != "none":
                lottie = apply_effect_to_lottie(lottie, effect_id)
            tgs_bytes = _pack_lottie_tgs(lottie)
            last_tgs = tgs_bytes
            if len(tgs_bytes) <= 62 * 1024:
                return tgs_bytes
        return last_tgs

    raise ValueError(f"Неизвестный тип источника: {kind}")
