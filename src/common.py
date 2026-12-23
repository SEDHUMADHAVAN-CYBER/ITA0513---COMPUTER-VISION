import os
import math
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import cv2
import numpy as np

RNG = random.Random(42)
NP_RNG = np.random.default_rng(42)

# Operating data
FOV_W_MM = 120.0
FOV_H_MM = 90.0
STRIP_W_MM = 90.0
STRIP_H_MM = 60.0
TABLET_DIAM_MM = 8.0
BELT_SPEED_MPS = 0.4
STRIPS_PER_SEC = 4
DECISION_LIMIT_S = 0.6
SMALLEST_DEFECT_MM = 0.4
CRACK_CONTRAST_LEVELS = (8, 12)
PIXEL_PITCH_MM_2MP = FOV_W_MM / 1600.0  # reference

# Colors in BGR (OpenCV) for healthy tablets
COLOR_SPECS = {
    "white": (235, 235, 235),
    "yellow": (60, 220, 235),  # BGR
    "pink": (170, 170, 235),
}
ALL_COLORS = list(COLOR_SPECS.keys())


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def mm_to_px(mm: float, img_w: int = 1600, fov_w_mm: float = FOV_W_MM) -> float:
    return mm * img_w / fov_w_mm


def px_to_mm(px: float, img_w: int = 1600, fov_w_mm: float = FOV_W_MM) -> float:
    return px * fov_w_mm / img_w


def tablet_centers(img_w: int, img_h: int) -> List[Tuple[int, int]]:
    # 2 rows x 5 cols within 90x60mm strip centered in 120x90mm FOV
    strip_w_px = mm_to_px(STRIP_W_MM, img_w)
    strip_h_px = mm_to_px(STRIP_H_MM, img_w)
    x0 = int((img_w - strip_w_px) / 2)
    y0 = int((img_h - strip_h_px) / 2)
    # margins
    mx = strip_w_px * 0.12
    my = strip_h_px * 0.20
    cols = 5
    rows = 2
    xs = np.linspace(x0 + mx, x0 + strip_w_px - mx, cols)
    ys = np.linspace(y0 + my, y0 + strip_h_px - my, rows)
    centers = []
    for y in ys:
        for x in xs:
            centers.append((int(x), int(y)))
    return centers


def draw_strip_base(img_w=1600, img_h=1200, bg=35) -> np.ndarray:
    img = np.full((img_h, img_w, 3), bg, dtype=np.uint8)
    # conveyor/belt texture
    noise = NP_RNG.integers(-8, 9, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # strip area (foil)
    strip_w_px = int(mm_to_px(STRIP_W_MM, img_w))
    strip_h_px = int(mm_to_px(STRIP_H_MM, img_w))
    x0 = int((img_w - strip_w_px) / 2)
    y0 = int((img_h - strip_h_px) / 2)
    cv2.rectangle(img, (x0, y0), (x0 + strip_w_px, y0 + strip_h_px), (165, 165, 160), -1)  # foil
    # foil texture
    foil_noise = NP_RNG.integers(-10, 10, size=(strip_h_px, strip_w_px, 3), dtype=np.int16)
    roi = img[y0:y0+strip_h_px, x0:x0+strip_w_px].astype(np.int16)
    img[y0:y0+strip_h_px, x0:x0+strip_w_px] = np.clip(roi + foil_noise, 0, 255).astype(np.uint8)
    # pockets (slightly darker circles)
    for (cx, cy) in tablet_centers(img_w, img_h):
        r = int(mm_to_px(TABLET_DIAM_MM / 2 + 0.8, img_w))
        cv2.circle(img, (cx, cy), r, (120, 120, 120), -1)
        cv2.circle(img, (cx, cy), r, (90, 90, 90), 2)
    return img


@dataclass
class TabletDefect:
    kind: str  # ok, missing, broken, wrong_color, crack, chip
    color: str


def sample_defects(n=10, defect_prob=0.18, target_color="white") -> List[TabletDefect]:
    defects = []
    for i in range(n):
        if RNG.random() > defect_prob:
            defects.append(TabletDefect("ok", target_color))
            continue
        kind = RNG.choice(["missing", "broken", "wrong_color", "crack", "chip"])
        if kind == "wrong_color":
            other = [c for c in ALL_COLORS if c != target_color]
            defects.append(TabletDefect(kind, RNG.choice(other)))
        else:
            defects.append(TabletDefect(kind, target_color))
    # ensure at least some OK
    if all(d.kind != "ok" for d in defects):
        defects[0] = TabletDefect("ok", target_color)
    return defects


def apply_lighting(img: np.ndarray, level: float = 1.0, glare: bool = False) -> np.ndarray:
    out = np.clip(img.astype(np.float32) * level, 0, 255).astype(np.uint8)
    if glare:
        # specular glare spots
        h, w = out.shape[:2]
        for _ in range(RNG.randint(2, 5)):
            cx = RNG.randint(int(w*0.25), int(w*0.75))
            cy = RNG.randint(int(h*0.25), int(h*0.75))
            radius = RNG.randint(int(w*0.02), int(w*0.06))
            overlay = out.copy()
            cv2.circle(overlay, (cx, cy), radius, (255, 255, 255), -1)
            alpha = RNG.uniform(0.25, 0.6)
            out = cv2.addWeighted(overlay, alpha, out, 1-alpha, 0)
    return out


def render_strip(defects: List[TabletDefect], img_w=1600, img_h=1200, lighting=1.0, glare=False,
                 seed_offset=0) -> Tuple[np.ndarray, Dict]:
    # Use local randomness for reproducibility per image
    rng = random.Random(42 + seed_offset)
    np_rng = np.random.default_rng(42 + seed_offset)
    img = np.full((img_h, img_w, 3), 35, dtype=np.uint8)
    noise = np_rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    strip_w_px = int(mm_to_px(STRIP_W_MM, img_w))
    strip_h_px = int(mm_to_px(STRIP_H_MM, img_w))
    x0 = int((img_w - strip_w_px) / 2)
    y0 = int((img_h - strip_h_px) / 2)
    cv2.rectangle(img, (x0, y0), (x0 + strip_w_px, y0 + strip_h_px), (165, 165, 160), -1)
    foil_noise = np_rng.integers(-10, 10, size=(strip_h_px, strip_w_px, 3), dtype=np.int16)
    roi = img[y0:y0+strip_h_px, x0:x0+strip_w_px].astype(np.int16)
    img[y0:y0+strip_h_px, x0:x0+strip_w_px] = np.clip(roi + foil_noise, 0, 255).astype(np.uint8)
    centers = tablet_centers(img_w, img_h)
    r_pocket = int(mm_to_px(TABLET_DIAM_MM / 2 + 0.8, img_w))
    r_tab = int(mm_to_px(TABLET_DIAM_MM / 2, img_w))
    meta = {"defects": [], "centers": centers, "img_w": img_w, "img_h": img_h}

    for i, (cx, cy) in enumerate(centers):
        cv2.circle(img, (cx, cy), r_pocket, (120, 120, 120), -1)
        cv2.circle(img, (cx, cy), r_pocket, (90, 90, 90), 2)
        d = defects[i]
        meta["defects"].append(d.kind)
        if d.kind == "missing":
            # empty pocket - darker
            cv2.circle(img, (cx, cy), r_tab, (75, 75, 75), -1)
            continue
        color = COLOR_SPECS[d.color]
        # tablet base with slight shading
        cv2.circle(img, (cx, cy), r_tab, color, -1)
        # highlight
        hl = tuple(min(255, int(c*1.08)) for c in color)
        cv2.circle(img, (cx- int(r_tab*0.2), cy-int(r_tab*0.2)), int(r_tab*0.45), hl, -1)
        if d.kind == "broken":
            # remove a chunk
            angle = rng.uniform(0, 2*math.pi)
            dx = int(math.cos(angle) * r_tab * 0.7)
            dy = int(math.sin(angle) * r_tab * 0.7)
            cv2.circle(img, (cx+dx, cy+dy), int(r_tab*0.7), (80, 80, 80), -1)
        elif d.kind == "crack":
            # low-contrast crack line
            x1 = cx - int(r_tab*0.5)
            y1 = cy - int(r_tab*0.2)
            x2 = cx + int(r_tab*0.5)
            y2 = cy + int(r_tab*0.3)
            base = img[cy, cx].astype(np.int16)
            crack_color = tuple(int(max(0, int(base[k]) - 10)) for k in range(3))
            cv2.line(img, (x1, y1), (x2, y2), crack_color, max(1, img_w//800), cv2.LINE_AA)
        elif d.kind == "chip":
            # small chip on edge
            angle = rng.uniform(0, 2*math.pi)
            dx = int(math.cos(angle) * r_tab * 0.85)
            dy = int(math.sin(angle) * r_tab * 0.85)
            chip_r = max(1, int(mm_to_px(0.5, img_w)))  # ~0.5mm chip
            cv2.circle(img, (cx+dx, cy+dy), chip_r, (90, 90, 90), -1)

    # add print smudge / pinhole defects occasionally on foil
    if rng.random() < 0.4:
        sx = x0 + rng.randint(10, strip_w_px-10)
        sy = y0 + rng.randint(5, strip_h_px-5)
        cv2.putText(img, "BATCH", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, img_w/1600*0.6, (90,90,90), 1, cv2.LINE_AA)
    if rng.random() < 0.3:
        # pinhole
        px = x0 + rng.randint(5, strip_w_px-5)
        py = y0 + rng.randint(5, strip_h_px-5)
        cv2.circle(img, (px, py), max(1, int(mm_to_px(0.2, img_w))), (30,30,30), -1)
        meta["pinhole"] = (px, py)

    out = apply_lighting(img, level=lighting, glare=glare)
    return out, meta


def generate_dataset(out_dir: str, n: int = 40, img_w=1600, img_h=1200) -> List[Dict]:
    ensure_dir(out_dir)
    manifest = []
    # mixture of cases
    cases = []
    for i in range(n):
        target = RNG.choice(["white", "white", "yellow", "pink"])  # mostly white
        defects = sample_defects(10, defect_prob=0.22, target_color=target)
        lighting = RNG.choice([0.85, 1.0, 1.15])
        glare = RNG.random() < 0.35
        img, meta = render_strip(defects, img_w=img_w, img_h=img_h, lighting=lighting, glare=glare, seed_offset=i)
        name = f"strip_{i:03d}.png"
        path = os.path.join(out_dir, name)
        cv2.imwrite(path, img)
        rec = {"file": name, "path": path, "target_color": target, "lighting": lighting, "glare": glare,
               "defects": meta["defects"], "has_defect": any(d != "ok" for d in meta["defects"])}
        manifest.append(rec)
    return manifest


def classify_strip_simple(img: np.ndarray, expected_color: str = "white") -> Dict:
    """Rule-based automated inspection (Task 1/2). Returns decision and measurements."""
    h, w = img.shape[:2]
    centers = tablet_centers(w, h)
    r = int(mm_to_px(TABLET_DIAM_MM/2 * 0.75, w))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    results = []
    for (cx, cy) in centers:
        x1, x2 = max(0, cx-r), min(w, cx+r)
        y1, y2 = max(0, cy-r), min(h, cy+r)
        roi_hsv = hsv[y1:y2, x1:x2]
        roi_bgr = img[y1:y2, x1:x2]
        roi_lab = lab[y1:y2, x1:x2]
        # mask circle
        mask = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
        cv2.circle(mask, (r, r), r-1, 255, -1)
        mean_v = float(cv2.mean(roi_hsv[:,:,2], mask=mask)[0])
        mean_s = float(cv2.mean(roi_hsv[:,:,1], mask=mask)[0])
        mean_h = float(cv2.mean(roi_hsv[:,:,0], mask=mask)[0])
        mean_bgr = cv2.mean(roi_bgr, mask=mask)[:3]
        mean_lab = cv2.mean(roi_lab, mask=mask)[:3]
        # presence: pocket empty is dark with low saturation/value pattern
        # broken: low area of bright tablet pixels
        # use value and color distance
        std_v = float(cv2.meanStdDev(roi_hsv[:,:,2], mask=mask)[1][0][0])
        # classify
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        _, dark = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        dark = cv2.bitwise_and(dark, mask)
        dark_ratio = float(np.count_nonzero(dark)) / max(1, int(np.count_nonzero(mask)))
        # local defect cues (chips/cracks)
        blur = cv2.GaussianBlur(gray, (3,3), 0)
        edges = cv2.Canny(blur, 40, 120)
        edges = cv2.bitwise_and(edges, mask)
        edge_ratio = float(np.count_nonzero(edges)) / max(1, int(np.count_nonzero(mask)))
        # bright highlight ratio (glare can confuse)
        _, bright = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
        bright = cv2.bitwise_and(bright, mask)
        bright_ratio = float(np.count_nonzero(bright)) / max(1, int(np.count_nonzero(mask)))
        # very dark small spots (chip/pinhole on tablet)
        _, very_dark = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)
        very_dark = cv2.bitwise_and(very_dark, mask)
        very_dark_ratio = float(np.count_nonzero(very_dark)) / max(1, int(np.count_nonzero(mask)))

        if mean_v < 95 and mean_s < 40:
            status = "missing"
        else:
            color = classify_color_hsv(mean_h, mean_s, mean_v)
            if dark_ratio > 0.28:
                status = "broken"
            elif very_dark_ratio > 0.01 and dark_ratio > 0.04:
                status = "broken"  # chip
            elif dark_ratio > 0.08 and edge_ratio > 0.03:
                status = "broken"  # crack-like
            elif std_v > 18 and edge_ratio > 0.05 and bright_ratio < 0.4:
                status = "broken"
            elif color != expected_color:
                status = "wrong_color"
            else:
                status = "ok"
        results.append({"status": status, "mean_h": mean_h, "mean_s": mean_s, "mean_v": mean_v,
                        "mean_lab": mean_lab, "mean_bgr": mean_bgr})
    overall = "OK" if all(r["status"] == "ok" for r in results) else "DEFECTIVE"
    return {"overall": overall, "tablets": results}


def classify_color_hsv(h, s, v) -> str:
    # OpenCV hue 0-179
    if s < 35 and v > 170:
        return "white"
    if 15 <= h <= 40 and s > 40:
        return "yellow"
    if (h <= 12 or h >= 160) and s > 30:
        return "pink"
    # fallback by hue
    if 15 <= h <= 45:
        return "yellow"
    if h >= 140 or h <= 15:
        return "pink"
    return "white"


def save_csv(rows: List[Dict], path: str) -> None:
    import csv
    ensure_dir(os.path.dirname(path))
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def confusion_from_labels(y_true, y_pred, labels):
    idx = {l:i for i,l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t,p in zip(y_true,y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return m


def accuracy_score(y_true, y_pred):
    if not y_true:
        return 0.0
    return sum(1 for a,b in zip(y_true,y_pred) if a==b)/len(y_true)
