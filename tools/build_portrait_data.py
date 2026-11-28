import os, json, math
from collections import deque
from PIL import Image, ImageFilter
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = os.path.join(BASE_DIR, 'tools', 'sticker.webp')
OUT_JS = os.path.join(BASE_DIR, 'portrait-data.js')

COLS = 280
ROWS = 122
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7


def load_centered_sticker(path, width=W, height=H):
    """Load sticker, strip white die-cut border, and center on a black 1024x576 canvas."""
    im = Image.open(path).convert('RGBA')
    arr = np.array(im)
    a = arr[:, :, 3]
    rgb = arr[:, :, :3].astype(int)
    h, w = a.shape

    dist = np.full((h, w), 999, dtype=int)
    q = deque()
    for y in range(h):
        for x in range(w):
            if a[y, x] < 128:
                dist[y, x] = 0
                q.append((y, x))
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        if d > 15:
            continue
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] > d:
                dist[ny, nx] = d
                q.append((ny, nx))

    removed = dist <= 8
    q2 = deque()
    for y in range(h):
        for x in range(w):
            if removed[y, x]:
                q2.append((y, x))
    while q2:
        y, x = q2.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not removed[ny, nx] and dist[ny, nx] <= 12:
                r, g, b = rgb[ny, nx]
                mx, mn = max(r, g, b), min(r, g, b)
                if mn > 185 and (mx - mn) < 38:
                    removed[ny, nx] = True
                    q2.append((ny, nx))

    new_a = a.copy()
    new_a[removed] = 0
    new_a[(~removed) & (dist == 9)] = (new_a[(~removed) & (dist == 9)] * 0.65).astype(np.uint8)

    ys, xs = np.where(new_a > 20)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()) - 3
    clean = Image.fromarray(np.dstack([arr[:, :, :3], new_a]), 'RGBA').crop((x0, y0, x1 + 1, y1 + 1))

    target_h = 556
    scale = target_h / clean.height
    target_w = int(round(clean.width * scale))
    resized = clean.resize((target_w, target_h), Image.Resampling.LANCZOS)

    paste_x = (width - target_w) // 2 - 12
    paste_y = height - target_h
    canvas = Image.new('RGB', (width, height), (0, 0, 0))
    canvas.paste(resized, (paste_x, paste_y), resized)
    alpha_canvas = Image.new('L', (width, height), 0)
    alpha_canvas.paste(resized.split()[3], (paste_x, paste_y))
    return canvas, alpha_canvas


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d


FACE_POLY = [
    (500, 68), (532, 64), (560, 74), (576, 98), (582, 132),
    (580, 168), (568, 198), (548, 216), (522, 224), (498, 218),
    (476, 194), (466, 162), (466, 130), (472, 98), (484, 78)
]

NECK_POLY = [
    (482, 214), (566, 214), (586, 274), (540, 320), (480, 320), (474, 260)
]

HAND_POLY = [
    (258, 294), (290, 288), (318, 306), (336, 338), (350, 378),
    (364, 407), (342, 444), (300, 428), (294, 386), (252, 358), (246, 326)
]

BODY_POLY = [
    (465, 266), (586, 266), (646, 282), (694, 344), (718, 456),
    (732, 576), (294, 576), (318, 452), (354, 388), (388, 304), (422, 286)
]

EYE_L = {'cx': 496.5, 'cy': 131.5, 'rx': 16.0, 'ry': 7.5, 'tilt': -0.05}
EYE_R = {'cx': 560.0, 'cy': 134.5, 'rx': 16.0, 'ry': 7.5, 'tilt': 0.03}
FACE_CENTER = (528.0, 146.0)


def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None


def main():
    rgb_img, alpha_img = load_centered_sticker(IMG_PATH, W, H)
    rgb_arr = np.array(rgb_img, dtype=float)
    alpha_arr = np.array(alpha_img, dtype=float)
    gray_img = rgb_img.convert('L')
    raw_arr = np.array(gray_img, dtype=float)
    sm_arr = np.array(gray_img.filter(ImageFilter.GaussianBlur(radius=1.1)), dtype=float)
    wide_blur = np.array(gray_img.filter(ImageFilter.GaussianBlur(radius=8.0)), dtype=float)
    detail_arr = raw_arr - wide_blur

    RAMP = " .,:;-~=+*!?#%@08&$"
    cells = []
    region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}

    for r in range(ROWS):
        y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
        cy = (r + 0.5) * CH
        for c in range(COLS):
            x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
            cx = (c + 0.5) * CW

            cell_alpha = alpha_arr[y0:y1, x0:x1].mean()
            cell_rgb = rgb_arr[y0:y1, x0:x1].mean(axis=(0, 1))
            val_sm = sm_arr[y0:y1, x0:x1].mean()
            val_raw = raw_arr[y0:y1, x0:x1].mean()
            edge_fade = min(1.0, max(0.0, (cell_alpha - 120.0) / 125.0))
            val_det = detail_arr[y0:y1, x0:x1].mean() * edge_fade

            el = eye_local_coords(cx, cy, EYE_L)
            er = eye_local_coords(cx, cy, EYE_R)

            region = R_HAIR
            extra = {}

            if el is not None:
                region = R_EYE_L
                extra = {'u': round(el[0], 3), 'v': round(el[1], 3)}
            elif er is not None:
                region = R_EYE_R
                extra = {'u': round(er[0], 3), 'v': round(er[1], 3)}
            elif point_in_poly(cx, cy, HAND_POLY):
                region = R_HAND
            elif point_in_poly(cx, cy, FACE_POLY):
                region = R_FACE
            elif point_in_poly(cx, cy, NECK_POLY):
                region = R_BODY
            elif point_in_poly(cx, cy, BODY_POLY):
                R_c, G_c, B_c = cell_rgb
                is_teal_kurti = (B_c - R_c > 10) or (G_c - R_c > 8)
                if cx < 462 and not is_teal_kurti and cx > 335:
                    region = R_HAIR
                else:
                    region = R_BODY
            else:
                region = R_HAIR

            if cell_alpha < 35 and region not in (R_EYE_L, R_EYE_R):
                continue

            base_v = 0.62 * val_raw + 0.38 * val_sm
            if region == R_FACE:
                # Smooth natural portrait shading: avoid clipping nose/under-eye skin to blinding white
                v = (base_v - 14.0) * 1.02 + val_det * 0.55
                v = min(210.0, max(24.0, v))
                threshold = 10.0
            elif region in (R_EYE_L, R_EYE_R):
                # Sculpt clear almond eye: subtle bright sclera corners around a crisp dark iris
                u_n, v_n = extra['u'], extra['v']
                d_iris = math.hypot((u_n + 0.04) / 0.42, (v_n + 0.04) / 0.68)
                if d_iris < 0.85:
                    v = 22.0  # dark crisp pupil/iris
                elif abs(v_n) > 0.78:
                    v = 48.0  # upper/lower lash contour
                else:
                    v = 158.0  # soft sclera white on sides of iris
                threshold = -1.0
            elif region == R_HAND:
                v = (base_v - 26.0) * 1.15 + val_det * 0.90
                v = min(210.0, max(18.0, v))
                threshold = 12.0
            elif region == R_BODY:
                v = (base_v - 16.0) * 1.02 + val_det * 1.15
                v = min(215.0, max(16.0, v))
                threshold = 10.0
            else:
                v = (base_v - 4.0) * 1.08 + max(0.0, val_det) * 1.35
                v = min(185.0, max(0.0, v))
                threshold = 8.0

            if v < threshold:
                continue

            hw = 0.0
            hs = 0
            hz = 0
            if region == R_HAIR:
                d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
                w_dist = min(1.0, d_face / 75.0)
                w_vert = min(1.0, max(0.0, (cy - 22.0) / 240.0))
                hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
                if cy > 300:
                    hw = min(1.0, hw * 1.15)
                if cy < 95 and 440 < cx < 610:
                    hz = 0
                    hs = int((cx - 440) / 22) % 8
                elif cx <= 525:
                    hz = 3 if (cy > 320 and cx > 340) else 1
                    wave_shift = math.sin(cy * 0.015) * 22.0
                    hs = int(((cx + wave_shift) - 320) / 24.0) % 10
                else:
                    hz = 4 if cy > 250 else 2
                    wave_shift = math.sin(cy * 0.016 + 1.2) * 18.0
                    hs = (10 + int(((cx - 560) + wave_shift) / 24.0)) % 16

                outer_c = max(0, c - 2) if cx < FACE_CENTER[0] else min(COLS - 1, c + 2)
                ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
                is_edge = 1 if alpha_arr[y0:y1, ox0:ox1].mean() < 35 and cy > 40 else 0
                extra['edge'] = is_edge

            idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
            lum = int(min(255, 0 if v < 10 else (44 + v * 0.80)))

            if region in (R_EYE_L, R_EYE_R):
                u_int = int(round(extra['u'] * 100))
                v_int = int(round(extra['v'] * 100))
            else:
                u_int = extra.get('edge', 0)
                v_int = 0

            cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
            region_counts[region] += 1

    payload = {
        'cols': COLS,
        'rows': ROWS,
        'srcW': W,
        'srcH': H,
        'ramp': RAMP,
        'faceCenter': [FACE_CENTER[0] / W, FACE_CENTER[1] / H],
        'eyes': {
            'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
            'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
        },
        'cells': cells
    }

    with open(OUT_JS, 'w', encoding='utf-8') as f:
        f.write('// Auto-generated from centered sticker portrait (280x122 grid)\n')
        f.write('window.PORTRAIT_DATA = ')
        json.dump(payload, f, separators=(',', ':'))
        f.write(';\n')

    print('Total cells exported:', len(cells))
    print('Region breakdown:', region_counts)
    print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))


if __name__ == '__main__':
    main()
