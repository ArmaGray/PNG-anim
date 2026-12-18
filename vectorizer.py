import io
import os
import json
import gzip
import math
import shutil
import tempfile
import subprocess
from collections import deque
from PIL import Image, ImageSequence
import imageio.v3 as iio
from effects import build_keyframes


def rasterize_svg_if_needed(raw_bytes):
    try:
        import cairosvg
        return cairosvg.svg2png(bytestring=raw_bytes, output_width=512, output_height=512)
    except Exception:
        return None


def _decode_video_with_ffmpeg(raw_bytes):
    ffmpeg_bin = None
    try:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    if not ffmpeg_bin or not os.path.exists(ffmpeg_bin):
        ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None, 0.0

    tmp_in = None
    tmp_dir = tempfile.mkdtemp(prefix="vdec_")
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as f:
            f.write(raw_bytes)
            tmp_in = f.name

        fps = 30.0
        try:
            probe = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-i", tmp_in],
                capture_output=True, text=True, timeout=10
            )
            for line in (probe.stderr or "").splitlines():
                if "Stream" in line and "Video:" in line and "fps" in line:
                    for part in line.split(","):
                        if "fps" in part:
                            val = float(part.strip().split()[0])
                            if 1.0 <= val <= 120.0:
                                fps = val
                                break
        except Exception:
            pass

        out_pattern = os.path.join(tmp_dir, "f_%04d.png")
        decoded = False
        for vcodec in (["-vcodec", "libvpx-vp9"], ["-vcodec", "libvpx"], []):
            cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"] + vcodec + [
                "-i", tmp_in, "-vf", "scale=256:256:force_original_aspect_ratio=decrease",
                "-pix_fmt", "rgba", out_pattern
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
            files = sorted(fn for fn in os.listdir(tmp_dir) if fn.endswith(".png"))
            if res.returncode == 0 and files:
                decoded = True
                break
            for fn in files:
                try:
                    os.remove(os.path.join(tmp_dir, fn))
                except Exception:
                    pass

        if not decoded:
            return None, 0.0

        frames = []
        for fn in sorted(os.listdir(tmp_dir)):
            if fn.endswith(".png"):
                with Image.open(os.path.join(tmp_dir, fn)) as im:
                    frames.append(im.convert("RGBA").copy())
        return frames, fps
    finally:
        if tmp_in and os.path.exists(tmp_in):
            try:
                os.remove(tmp_in)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def extract_animation_frames(raw_bytes, is_video=False):
    raw_frames = []
    fps = 24.0

    if not is_video:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                if getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) > 1:
                    durations = []
                    for frame in ImageSequence.Iterator(im):
                        durations.append(frame.info.get("duration", 40) or 40)
                        fr = frame.convert("RGBA")
                        if max(fr.size) > 256:
                            fr.thumbnail((256, 256), Image.Resampling.BILINEAR)
                        raw_frames.append(fr.copy())
                    if durations:
                        avg_ms = sum(durations) / len(durations)
                        if avg_ms > 0:
                            fps = max(5.0, min(60.0, 1000.0 / avg_ms))
        except Exception:
            raw_frames = []

    if not raw_frames:
        frames_ff, fps_ff = _decode_video_with_ffmpeg(raw_bytes)
        if frames_ff:
            raw_frames = frames_ff
            fps = fps_ff

    if not raw_frames:
        try:
            arr = iio.imread(io.BytesIO(raw_bytes), plugin="FFMPEG")
            for f_arr in arr:
                fr = Image.fromarray(f_arr).convert("RGBA")
                if max(fr.size) > 256:
                    fr.thumbnail((256, 256), Image.Resampling.BILINEAR)
                raw_frames.append(fr)
        except Exception as e:
            raise RuntimeError(f"Ошибка чтения видео: {e}")

    if not raw_frames:
        raise RuntimeError("Не удалось извлечь кадры из анимации.")

    n_src = len(raw_frames)
    if n_src > 90:
        step = n_src / 90.0
        raw_frames = [raw_frames[int(i * step)] for i in range(90)]
        fps = fps * (90.0 / n_src)
        n_src = len(raw_frames)

    dur_sec = min(3.0, max(0.25, n_src / max(1.0, fps)))
    total_frames = max(15, min(180, int(round(dur_sec * 60.0))))
    return raw_frames, total_frames


def remove_solid_bg_if_opaque(img):
    w, h = img.size
    px = img.load()
    total = w * h
    transparent_cnt = 0
    for y in range(h):
        for x in range(w):
            if px[x, y][3] < 40:
                transparent_cnt += 1
    if transparent_cnt > total * 0.12:
        return img

    border_colors = []
    for x in range(w):
        for y in (0, h - 1):
            if px[x, y][3] >= 40:
                border_colors.append(px[x, y][:3])
    for y in range(h):
        for x in (0, w - 1):
            if px[x, y][3] >= 40:
                border_colors.append(px[x, y][:3])

    if not border_colors:
        return img

    buckets = {}
    for r, g, b in border_colors:
        key = (r >> 4, g >> 4, b >> 4)
        buckets[key] = buckets.get(key, 0) + 1
    dom_key, dom_cnt = max(buckets.items(), key=lambda kv: kv[1])
    if dom_cnt < len(border_colors) * 0.65:
        return img

    bg_samples = [c for c in border_colors if (c[0] >> 4, c[1] >> 4, c[2] >> 4) == dom_key]
    bg_r = sum(c[0] for c in bg_samples) // len(bg_samples)
    bg_g = sum(c[1] for c in bg_samples) // len(bg_samples)
    bg_b = sum(c[2] for c in bg_samples) // len(bg_samples)

    out = img.copy()
    opx = out.load()
    visited = [[False] * w for _ in range(h)]
    q = deque()

    def is_bg(r, g, b, a):
        if a < 40:
            return True
        return (r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2 <= 900

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y][x] and is_bg(*opx[x, y]):
                visited[y][x] = True
                q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y][x] and is_bg(*opx[x, y]):
                visited[y][x] = True
                q.append((x, y))

    while q:
        cx, cy = q.popleft()
        opx[cx, cy] = (0, 0, 0, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx]:
                if is_bg(*opx[nx, ny]):
                    visited[ny][nx] = True
                    q.append((nx, ny))
    return out


def extract_clean_palette(images, max_colors=12):
    samples = []
    for im in images:
        w, h = im.size
        px = im.load()
        step = 1 if w * h <= 45000 else 2
        for y in range(0, h, step):
            for x in range(0, w, step):
                r, g, b, a = px[x, y]
                if a >= 185:
                    samples.append((r, g, b))

    if not samples:
        return [(30, 30, 32)]

    dark_rgbs = [c for c in samples if (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) < 92]
    has_dark = len(dark_rgbs) >= max(8, int(len(samples) * 0.004))

    palette = []
    if has_dark:
        dr = sum(c[0] for c in dark_rgbs) // len(dark_rgbs)
        dg = sum(c[1] for c in dark_rgbs) // len(dark_rgbs)
        db = sum(c[2] for c in dark_rgbs) // len(dark_rgbs)
        lum_d = 0.299 * dr + 0.587 * dg + 0.114 * db
        if lum_d < 55:
            palette.append((24, 24, 26))
        else:
            palette.append((dr, dg, db))

    light_rgbs = [c for c in samples if (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) >= 92]
    if not light_rgbs:
        return palette if palette else [(30, 30, 32)]

    side = int(math.sqrt(len(light_rgbs)))
    if side < 4:
        avg_c = (
            sum(c[0] for c in light_rgbs) // len(light_rgbs),
            sum(c[1] for c in light_rgbs) // len(light_rgbs),
            sum(c[2] for c in light_rgbs) // len(light_rgbs),
        )
        palette.append(avg_c)
        return palette

    strip = Image.new("RGB", (side, side))
    strip.putdata(light_rgbs[: side * side])
    q_im = strip.quantize(colors=min(48, max(12, max_colors * 3)), method=Image.Quantize.MEDIANCUT)
    q_pal = q_im.getpalette() or []
    hist = q_im.histogram()

    clusters = []
    for idx, cnt in enumerate(hist):
        if cnt > 0 and idx * 3 + 2 < len(q_pal):
            c = (q_pal[idx * 3], q_pal[idx * 3 + 1], q_pal[idx * 3 + 2])
            mx, mn = max(c), min(c)
            sat = (mx - mn) / max(1.0, float(mx))
            lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            score = cnt * (1.0 + 1.8 * sat)
            clusters.append((score, cnt, sat, lum, c))

    clusters.sort(key=lambda x: x[0], reverse=True)

    for _, cnt, sat, lum, c in clusters:
        if len(palette) >= max_colors:
            break
        thresh = 320 if sat >= 0.35 else 420
        if all((c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2 > thresh for p in palette):
            if lum > 236 and sat < 0.08:
                c = (252, 252, 252)
            palette.append(c)

    if len(palette) == (1 if has_dark else 0) and clusters:
        palette.append(clusters[0][4])

    return palette


def _simplify_ring_rdp(pts, eps):
    n = len(pts)
    if n <= 4 or eps <= 0:
        return pts
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    eps_sq = eps * eps
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        x0, y0 = pts[i0]
        x1, y1 = pts[i1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len_sq = dx * dx + dy * dy
        max_d_sq = -1.0
        best_i = -1
        for i in range(i0 + 1, i1):
            px, py = pts[i]
            if seg_len_sq == 0:
                d_sq = (px - x0) ** 2 + (py - y0) ** 2
            else:
                t = ((px - x0) * dx + (py - y0) * dy) / seg_len_sq
                t = max(0.0, min(1.0, t))
                proj_x = x0 + t * dx
                proj_y = y0 + t * dy
                d_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if d_sq > max_d_sq:
                max_d_sq = d_sq
                best_i = i
        if max_d_sq > eps_sq and best_i != -1:
            keep[best_i] = True
            stack.append((i0, best_i))
            stack.append((best_i, i1))
    res = [pts[i] for i in range(n) if keep[i]]
    return res if len(res) >= 3 else pts


def _smooth_ring_chaikin(pts, corner_cos=-0.25):
    n = len(pts)
    if n < 4:
        return pts
    out = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        is_sharp = False
        if l1 > 0 and l2 > 0:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a > corner_cos:
                is_sharp = True
        if is_sharp:
            out.append(p_curr)
        else:
            out.append((0.75 * p_curr[0] + 0.25 * p_next[0], 0.75 * p_curr[1] + 0.25 * p_next[1]))
            out.append((0.25 * p_curr[0] + 0.75 * p_next[0], 0.25 * p_curr[1] + 0.75 * p_next[1]))
    return out


def _ring_to_bezier_shape(pts, scale_x, scale_y, eps, round_digits=1):
    pts = _smooth_ring_chaikin(pts, corner_cos=-0.20)
    pts = _simplify_ring_rdp(pts, eps)
    n = len(pts)
    if n < 3:
        return None
    v_list, i_list, o_list = [], [], []
    tension = 0.22
    for idx in range(n):
        p_prev = pts[(idx - 1) % n]
        p_curr = pts[idx]
        p_next = pts[(idx + 1) % n]

        vx = p_curr[0] * scale_x
        vy = p_curr[1] * scale_y

        v1x, v1y = (p_prev[0] - p_curr[0]) * scale_x, (p_prev[1] - p_curr[1]) * scale_y
        v2x, v2y = (p_next[0] - p_curr[0]) * scale_x, (p_next[1] - p_curr[1]) * scale_y
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)

        ix = iy = ox = oy = 0.0
        if l1 > 0.5 and l2 > 0.5:
            cos_a = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cos_a < -0.35:
                tx = (p_next[0] - p_prev[0]) * scale_x
                ty = (p_next[1] - p_prev[1]) * scale_y
                t_len = math.hypot(tx, ty)
                if t_len > 0:
                    ux, uy = tx / t_len, ty / t_len
                    ix = -ux * min(l1 * tension, 18.0)
                    iy = -uy * min(l1 * tension, 18.0)
                    ox = ux * min(l2 * tension, 18.0)
                    oy = uy * min(l2 * tension, 18.0)

        if round_digits == 0:
            v_list.append([int(round(vx)), int(round(vy))])
            i_list.append([int(round(ix)), int(round(iy))])
            o_list.append([int(round(ox)), int(round(oy))])
        else:
            v_list.append([round(vx, round_digits), round(vy, round_digits)])
            i_list.append([round(ix, round_digits), round(iy, round_digits)])
            o_list.append([round(ox, round_digits), round(oy, round_digits)])

    return {
        "ty": "sh",
        "ks": {
            "a": 0,
            "k": {
                "i": i_list,
                "o": o_list,
                "v": v_list,
                "c": True,
            },
        },
    }


def _trace_mask_contours(mask, w, h):
    edges = {}
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            if y == 0 or not mask[y - 1][x]:
                edges.setdefault((x, y), []).append((x + 1, y))
            if x == w - 1 or not mask[y][x + 1]:
                edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
            if y == h - 1 or not mask[y + 1][x]:
                edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
            if x == 0 or not mask[y][x - 1]:
                edges.setdefault((x, y + 1), []).append((x, y))

    loops = []
    while edges:
        start = next(iter(edges))
        curr = start
        ring = [start]
        guard = 0
        while guard < 12000:
            guard += 1
            nxt_list = edges.get(curr)
            if not nxt_list:
                break
            nxt = nxt_list.pop()
            if not nxt_list:
                del edges[curr]
            if nxt == start:
                break
            ring.append(nxt)
            curr = nxt
        if len(ring) >= 3:
            simplified = []
            rn = len(ring)
            for i in range(rn):
                p0 = ring[(i - 1) % rn]
                p1 = ring[i]
                p2 = ring[(i + 1) % rn]
                if (p1[0] - p0[0]) * (p2[1] - p1[1]) != (p1[1] - p0[1]) * (p2[0] - p1[0]):
                    simplified.append(p1)
            if len(simplified) >= 3:
                loops.append(simplified)
    return loops


def _polygon_area(pts):
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _dilate_mask_4(mask, w, h, allowed_mask):
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if mask[y][x]:
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < w and 0 <= ny < h and allowed_mask[ny][nx]:
                        out[ny][nx] = True
    return out


def vectorize_pil_image(img, palette, grid_size=195, eps=0.45, round_digits=1):
    w0, h0 = img.size
    if max(w0, h0) != grid_size:
        if w0 >= h0:
            gw = grid_size
            gh = max(16, int(round(h0 * grid_size / w0)))
        else:
            gh = grid_size
            gw = max(16, int(round(w0 * grid_size / h0)))
        work = img.resize((gw, gh), Image.Resampling.BILINEAR)
    else:
        gw, gh = w0, h0
        work = img

    px = work.load()
    grid = [[-1] * gw for _ in range(gh)]
    fg_mask = [[False] * gw for _ in range(gh)]
    rgb_cache = {}

    for y in range(gh):
        for x in range(gw):
            r, g, b, a = px[x, y]
            if a < 175:
                continue
            fg_mask[y][x] = True
            key = (r >> 2, g >> 2, b >> 2)
            idx = rgb_cache.get(key)
            if idx is None:
                best_d = 10**9
                best_i = 0
                for pi, (pr, pg, pb) in enumerate(palette):
                    d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                    if d < best_d:
                        best_d = d
                        best_i = pi
                idx = best_i
                rgb_cache[key] = idx
            grid[y][x] = idx

    # Clean single-pixel noise while preserving dark outlines
    dark_indices = {
        i for i, c in enumerate(palette)
        if (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) < 95
    }
    cleaned = [row[:] for row in grid]
    for y in range(1, gh - 1):
        for x in range(1, gw - 1):
            c = grid[y][x]
            if c < 0 or c in dark_indices:
                continue
            counts = {}
            same = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nc = grid[y + dy][x + dx]
                    if nc == c:
                        same += 1
                    elif nc >= 0:
                        counts[nc] = counts.get(nc, 0) + 1
            if same <= 1 and counts:
                best_nc, best_cnt = max(counts.items(), key=lambda kv: kv[1])
                if best_cnt >= 5:
                    cleaned[y][x] = best_nc
    grid = cleaned

    scale = 512.0 / max(gw, gh)
    off_x = (512.0 - gw * scale) * 0.5
    off_y = (512.0 - gh * scale) * 0.5

    def to_bezier_list(loops, min_area):
        res = []
        for loop in loops:
            area = abs(_polygon_area(loop))
            if area < min_area:
                continue
            mapped = [(off_x / scale + pt[0], off_y / scale + pt[1]) for pt in loop]
            sh = _ring_to_bezier_shape(mapped, scale, scale, eps, round_digits=round_digits)
            if sh:
                res.append(sh)
        return res

    shapes = []
    non_dark_indices = [i for i in range(len(palette)) if i not in dark_indices]
    has_dark_outline = len(dark_indices) > 0

    # If sticker has a real dark outline, build clean base silhouette in outline color
    # only if the dark outline actually touches the outer boundary of the object.
    if has_dark_outline:
        dark_idx = min(dark_indices)
        border_fg = 0
        border_dark = 0
        for y in range(gh):
            for x in range(gw):
                if not fg_mask[y][x]:
                    continue
                is_edge = (
                    x == 0 or x == gw - 1 or y == 0 or y == gh - 1
                    or not fg_mask[y - 1][x] or not fg_mask[y + 1][x]
                    or not fg_mask[y][x - 1] or not fg_mask[y][x + 1]
                )
                if is_edge:
                    border_fg += 1
                    if grid[y][x] in dark_indices:
                        border_dark += 1

        if border_fg > 0 and (border_dark / border_fg) >= 0.35:
            base_loops = _trace_mask_contours(fg_mask, gw, gh)
            base_shapes = to_bezier_list(base_loops, min_area=6.0)
            if base_shapes:
                r, g, b = palette[dark_idx]
                grp_items = base_shapes + [{
                    "ty": "fl",
                    "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
                    "o": {"a": 0, "k": 100},
                    "r": 1,
                }]
                shapes.append({"ty": "gr", "it": grp_items})

    # Sort non-dark colors from largest area to smallest so smaller details sit cleanly on top
    color_areas = []
    for ci in non_dark_indices:
        cnt = sum(1 for y in range(gh) for x in range(gw) if grid[y][x] == ci)
        if cnt > 0:
            color_areas.append((cnt, ci))
    color_areas.sort(reverse=True)

    non_dark_mask = [[grid[y][x] in non_dark_indices for x in range(gw)] for y in range(gh)]

    for cnt, ci in color_areas:
        cmask = [[grid[y][x] == ci for x in range(gw)] for y in range(gh)]
        if cnt >= 40:
            cmask = _dilate_mask_4(cmask, gw, gh, non_dark_mask)
        loops = _trace_mask_contours(cmask, gw, gh)
        c_shapes = to_bezier_list(loops, min_area=1.5)
        if c_shapes:
            r, g, b = palette[ci]
            grp_items = c_shapes + [{
                "ty": "fl",
                "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
                "o": {"a": 0, "k": 100},
                "r": 1,
            }]
            shapes.append({"ty": "gr", "it": grp_items})

    # Draw inner dark details (eyes, mouth, whiskers) on top
    for di in sorted(dark_indices):
        dmask = [[grid[y][x] == di for x in range(gw)] for y in range(gh)]
        loops = _trace_mask_contours(dmask, gw, gh)
        d_shapes = to_bezier_list(loops, min_area=1.2)
        if d_shapes:
            r, g, b = palette[di]
            grp_items = d_shapes + [{
                "ty": "fl",
                "c": {"a": 0, "k": [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3), 1]},
                "o": {"a": 0, "k": 100},
                "r": 1,
            }]
            shapes.append({"ty": "gr", "it": grp_items})

    return shapes


def _pack_lottie_tgs(lottie_dict):
    raw_json = json.dumps(lottie_dict, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=9)


def _wrap_shapes_with_effect(layers, total_frames, effect_id):
    pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
    ctrl_layer = {
        "ddd": 0,
        "ind": 9999,
        "ty": 3,
        "nm": "anim_ctrl",
        "sr": 1,
        "ks": {
            "o": {"a": 1, "k": op_kf},
            "r": {"a": 1, "k": rot_kf},
            "p": {"a": 1, "k": pos_kf},
            "a": {"a": 0, "k": [256.0, 256.0]},
            "s": {"a": 1, "k": scale_kf},
        },
        "ip": 0,
        "op": total_frames,
        "st": 0,
    }
    for lyr in layers:
        if "parent" not in lyr:
            lyr["parent"] = 9999
    return {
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
        "layers": layers + [ctrl_layer],
    }


def _collect_lottie_bounds(lottie_data):
    w = float(lottie_data.get("w", 512) or 512)
    h = float(lottie_data.get("h", 512) or 512)
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")

    def scan_items(items, ox=0.0, oy=0.0, sx=1.0, sy=1.0):
        nonlocal min_x, min_y, max_x, max_y
        if not isinstance(items, list):
            return
        local_ox, local_oy, local_sx, local_sy = ox, oy, sx, sy
        for it in items:
            if isinstance(it, dict) and it.get("ty") == "tr":
                p = it.get("p", {}).get("k")
                a = it.get("a", {}).get("k")
                s = it.get("s", {}).get("k")
                if isinstance(s, list) and len(s) >= 2 and isinstance(s[0], (int, float)):
                    local_sx *= float(s[0]) / 100.0
                    local_sy *= float(s[1]) / 100.0
                if isinstance(p, list) and len(p) >= 2 and isinstance(p[0], (int, float)):
                    local_ox += float(p[0])
                    local_oy += float(p[1])
                if isinstance(a, list) and len(a) >= 2 and isinstance(a[0], (int, float)):
                    local_ox -= float(a[0]) * local_sx
                    local_oy -= float(a[1]) * local_sy

        for it in items:
            if not isinstance(it, dict):
                continue
            ty = it.get("ty")
            if ty == "gr":
                scan_items(it.get("it", []), local_ox, local_oy, local_sx, local_sy)
            elif ty == "sh":
                k = it.get("ks", {}).get("k")
                v_sets = []
                if isinstance(k, dict) and "v" in k:
                    v_sets.append(k["v"])
                elif isinstance(k, list):
                    for kf in k:
                        if isinstance(kf, dict):
                            for key_name in ("s", "e"):
                                val = kf.get(key_name)
                                if isinstance(val, dict) and "v" in val:
                                    v_sets.append(val["v"])
                                elif isinstance(val, list) and val and isinstance(val[0], dict) and "v" in val[0]:
                                    v_sets.append(val[0]["v"])
                for vs in v_sets:
                    for pt in vs:
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            px = local_ox + float(pt[0]) * local_sx
                            py = local_oy + float(pt[1]) * local_sy
                            min_x = min(min_x, px)
                            max_x = max(max_x, px)
                            min_y = min(min_y, py)
                            max_y = max(max_y, py)
            elif ty in ("rc", "el"):
                p = it.get("p", {}).get("k")
                s = it.get("s", {}).get("k")
                if (
                    isinstance(p, list) and len(p) >= 2 and isinstance(p[0], (int, float))
                    and isinstance(s, list) and len(s) >= 2 and isinstance(s[0], (int, float))
                ):
                    cx = local_ox + float(p[0]) * local_sx
                    cy = local_oy + float(p[1]) * local_sy
                    hw = abs(float(s[0]) * local_sx) * 0.5
                    hh = abs(float(s[1]) * local_sy) * 0.5
                    min_x = min(min_x, cx - hw)
                    max_x = max(max_x, cx + hw)
                    min_y = min(min_y, cy - hh)
                    max_y = max(max_y, cy + hh)

    for lyr in lottie_data.get("layers", []):
        if not isinstance(lyr, dict):
            continue
        ks = lyr.get("ks", {})
        p = ks.get("p", {}).get("k")
        a = ks.get("a", {}).get("k")
        s = ks.get("s", {}).get("k")
        lsx = float(s[0]) / 100.0 if isinstance(s, list) and len(s) >= 2 and isinstance(s[0], (int, float)) else 1.0
        lsy = float(s[1]) / 100.0 if isinstance(s, list) and len(s) >= 2 and isinstance(s[1], (int, float)) else 1.0
        lox = float(p[0]) if isinstance(p, list) and len(p) >= 2 and isinstance(p[0], (int, float)) else 0.0
        loy = float(p[1]) if isinstance(p, list) and len(p) >= 2 and isinstance(p[1], (int, float)) else 0.0
        if isinstance(a, list) and len(a) >= 2 and isinstance(a[0], (int, float)):
            lox -= float(a[0]) * lsx
            loy -= float(a[1]) * lsy
        scan_items(lyr.get("shapes", []), lox, loy, lsx, lsy)

    if min_x < max_x and min_y < max_y and (max_x - min_x) > 4 and (max_y - min_y) > 4:
        return min_x, min_y, max_x, max_y
    return 0.0, 0.0, w, h


def wrap_lottie_with_effect(lottie_data, effect_id="orig"):
    data = json.loads(json.dumps(lottie_data))
    ip = float(data.get("ip", 0) or 0)
    op = float(data.get("op", 120) or 120)
    fr = float(data.get("fr", 60) or 60)
    dur = max(0.25, min(3.0, (op - ip) / max(1.0, fr)))
    total_frames = max(15, min(180, int(round(dur * 60.0))))

    min_x, min_y, max_x, max_y = _collect_lottie_bounds(data)
    bw = max(1.0, max_x - min_x)
    bh = max(1.0, max_y - min_y)
    target_box = 508.0 if effect_id in ("orig", "none") else 486.0
    fit_scale = min(target_box / bw, target_box / bh) * 100.0
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5

    fit_layer = {
        "ddd": 0,
        "ind": 9998,
        "ty": 3,
        "nm": "fit_ctrl",
        "sr": 1,
        "ks": {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": 0},
            "p": {"a": 0, "k": [256.0, 256.0]},
            "a": {"a": 0, "k": [round(cx, 2), round(cy, 2)]},
            "s": {"a": 0, "k": [round(fit_scale, 2), round(fit_scale, 2)]},
        },
        "ip": 0,
        "op": total_frames,
        "st": 0,
    }
    if effect_id not in ("orig", "none"):
        fit_layer["parent"] = 9999

    layers = data.get("layers", [])
    for lyr in layers:
        if isinstance(lyr, dict) and "parent" not in lyr:
            lyr["parent"] = 9998

    data["tgs"] = 1
    data["w"] = 512
    data["h"] = 512
    data["fr"] = 60
    if (op - ip) > 180 or fr != 60:
        scale_t = total_frames / max(1.0, op - ip)
        data["ip"] = 0
        data["op"] = total_frames
        for lyr in layers:
            if isinstance(lyr, dict):
                if "ip" in lyr:
                    lyr["ip"] = round((float(lyr["ip"]) - ip) * scale_t, 2)
                if "op" in lyr:
                    lyr["op"] = round((float(lyr["op"]) - ip) * scale_t, 2)

    all_layers = layers + [fit_layer]
    if effect_id not in ("orig", "none"):
        pos_kf, scale_kf, rot_kf, op_kf = build_keyframes(effect_id, total_frames=total_frames)
        ctrl_layer = {
            "ddd": 0,
            "ind": 9999,
            "ty": 3,
            "nm": "anim_ctrl",
            "sr": 1,
            "ks": {
                "o": {"a": 1, "k": op_kf},
                "r": {"a": 1, "k": rot_kf},
                "p": {"a": 1, "k": pos_kf},
                "a": {"a": 0, "k": [256.0, 256.0]},
                "s": {"a": 1, "k": scale_kf},
            },
            "ip": 0,
            "op": total_frames,
            "st": 0,
        }
        all_layers.append(ctrl_layer)

    data["layers"] = all_layers
    return _pack_lottie_tgs(data)


def build_static_image_tgs(img, effect_id="none"):
    clean_img = remove_solid_bg_if_opaque(img.convert("RGBA"))
    presets = [
        (210, 0.35, 1, 13),
        (185, 0.48, 1, 11),
        (160, 0.62, 0, 9),
        (135, 0.80, 0, 8),
    ]
    last_tgs = b""
    last_info = ""
    for grid_sz, eps, r_dig, max_col in presets:
        pal = extract_clean_palette([clean_img], max_colors=max_col)
        shapes = vectorize_pil_image(clean_img, pal, grid_size=grid_sz, eps=eps, round_digits=r_dig)
        layer = {
            "ddd": 0,
            "ind": 1,
            "ty": 4,
            "nm": "vec",
            "sr": 1,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [256.0, 256.0]},
                "a": {"a": 0, "k": [256.0, 256.0]},
                "s": {"a": 0, "k": [100.0, 100.0]},
            },
            "shapes": shapes,
            "ip": 0,
            "op": 120,
            "st": 0,
        }
        tgs_bytes = _pack_lottie_tgs(_wrap_shapes_with_effect([layer], 120, effect_id))
        last_tgs = tgs_bytes
        last_info = f"сетка {grid_sz}px"
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes, last_info
    return last_tgs, last_info


def build_animated_gif_tgs(frames, total_frames, effect_id="orig"):
    cleaned_frames = [remove_solid_bg_if_opaque(fr.convert("RGBA")) for fr in frames]
    n_src = len(cleaned_frames)

    # Sample palette across multiple frames so temporary elements (hearts, sparkles) are captured
    sample_indices = sorted(set(int(i * (n_src - 1) / min(5, max(1, n_src - 1))) for i in range(min(6, n_src))))
    sample_imgs = [cleaned_frames[i] for i in sample_indices]

    presets = [
        (13, 185, 0.45, 1, 11),
        (11, 165, 0.55, 0, 10),
        (9, 145, 0.68, 0, 9),
        (8, 128, 0.80, 0, 8),
        (7, 112, 0.95, 0, 7),
    ]

    last_tgs = b""
    last_info = ""
    eff = "none" if effect_id == "orig" else effect_id

    for max_f, grid_sz, eps, r_dig, max_col in presets:
        n_f = min(max_f, n_src)
        if n_f <= 1:
            return build_static_image_tgs(cleaned_frames[0], effect_id=eff)

        pal = extract_clean_palette(sample_imgs, max_colors=max_col)
        ticks_per_frame = max(2, int(round(total_frames / n_f)))
        aligned_total = ticks_per_frame * n_f

        layers = []
        for i in range(n_f):
            src_idx = min(n_src - 1, int(((i + 0.5) * n_src) / n_f))
            shapes = vectorize_pil_image(cleaned_frames[src_idx], pal, grid_size=grid_sz, eps=eps, round_digits=r_dig)
            ip_f = i * ticks_per_frame
            op_f = (i + 1) * ticks_per_frame
            layers.append({
                "ddd": 0,
                "ind": i + 1,
                "ty": 4,
                "nm": f"f{i}",
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [256.0, 256.0]},
                    "a": {"a": 0, "k": [256.0, 256.0]},
                    "s": {"a": 0, "k": [100.0, 100.0]},
                },
                "shapes": shapes,
                "ip": ip_f,
                "op": op_f,
                "st": 0,
            })

        tgs_bytes = _pack_lottie_tgs(_wrap_shapes_with_effect(layers, aligned_total, eff))
        last_tgs = tgs_bytes
        last_info = f"{n_f} кадр., сетка {grid_sz}px"
        if len(tgs_bytes) <= 62 * 1024:
            return tgs_bytes, last_info

    return last_tgs, last_info


def generate_tgs(src_tuple, effect_id="none"):
    src_type = src_tuple[0]
    if src_type == "lottie":
        return wrap_lottie_with_effect(src_tuple[1], effect_id=effect_id), "вектор 512×512"
    if src_type == "gif_frames":
        payload = src_tuple[1]
        if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], list):
            frames, total_frames = payload
        else:
            frames = payload
            total_frames = src_tuple[2] if len(src_tuple) > 2 else 60
        return build_animated_gif_tgs(frames, total_frames, effect_id=effect_id)
    if src_type == "image":
        return build_static_image_tgs(src_tuple[1], effect_id=effect_id)
    raise ValueError(f"Неизвестный тип источника: {src_type}")
