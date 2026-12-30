import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def count_to_iso_code(count_per_ml: float) -> int:
    if count_per_ml <= 0.01:
        return 0
    return max(0, min(28, int(np.ceil(np.log2(count_per_ml))) + 7))


def calibrate_px_per_um(
    gray: np.ndarray, default_um_per_px: float = 2.0
) -> tuple[float, tuple[int, int, int, int] | None]:
    """Finds the 1 cm x 1 cm reference square; falls back to full image if none exists."""
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = gray.shape[0] * gray.shape[1]
    best_box = None
    max_area = 0

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / float(h)
            area = w * h
            if 0.85 <= aspect <= 1.15 and area > 0.05 * img_area and area > max_area:
                max_area = area
                best_box = (x, y, w, h)

    if best_box is None:
        print(
            f"[Warn] No 1 cm x 1 cm reference square detected. "
            f"Using full image with default scale ({default_um_per_px} µm/px)."
        )
        return default_um_per_px, None

    _, _, w, h = best_box
    side_px = (w + h) / 2.0
    um_per_px = 10000.0 / side_px
    return um_per_px, best_box


def watershed_split(thresh: np.ndarray, roi_bgr: np.ndarray) -> list:
    """
    Splits touching/overlapping particles & bubbles using
    Distance Transform + Watershed segmentation.
    Returns a list of individual object contours.
    """
    # 1. Remove tiny 1-2px noise
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    # 2. Sure background (slightly dilated mask)
    sure_bg = cv2.dilate(opening, kernel, iterations=2)

    # 3. Distance Transform: object centers become bright peaks
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return []
    _, sure_fg = cv2.threshold(dist, 0.45 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 4. Unknown border region where touching objects meet
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 5. Marker seeds for watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1          # Background = 1
    markers[unknown == 255] = 0    # Unknown = 0

    # 6. Run Watershed (draws -1 boundaries at narrow necks)
    cv2.watershed(roi_bgr.copy(), markers)

    # 7. Extract one contour per unique object label (>= 2)
    split_contours = []
    for label in np.unique(markers):
        if label <= 1:
            continue
        obj_mask = np.zeros(thresh.shape, dtype=np.uint8)
        obj_mask[markers == label] = 255
        cnts, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            split_contours.append(max(cnts, key=cv2.contourArea))

    return split_contours


def extract_features(gray: np.ndarray, sobel_mag: np.ndarray, cnt) -> dict:
    """Extracts physical edge-glow & morphology features for bubble vs particle separation."""
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)

    kernel = np.ones((3, 3), np.uint8)
    core_mask = cv2.erode(mask, kernel, iterations=1)
    ring_mask = cv2.subtract(mask, core_mask)

    core_vals = gray[core_mask > 0]
    ring_vals = gray[ring_mask > 0]
    grad_vals = sobel_mag[ring_mask > 0]

    core_mean = float(np.mean(core_vals)) if len(core_vals) else float(np.mean(gray[mask > 0]))
    ring_mean = float(np.mean(ring_vals)) if len(ring_vals) else core_mean
    grad_mean = float(np.mean(grad_vals)) if len(grad_vals) else 0.0

    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    circularity = (4 * np.pi * area / (peri * peri)) if peri > 0 else 0.0

    return {
        "core_mean": core_mean,
        "ring_mean": ring_mean,
        "edge_to_core_ratio": ring_mean / (core_mean + 1e-5),
        "grad_mean": grad_mean,
        "circularity": circularity,
        "area_px": area,
    }


def train_quick_rf() -> RandomForestClassifier:
    """Lightweight ML classifier trained on synthetic edge-glow physics priors."""
    np.random.seed(0)
    p_core = np.random.uniform(10, 80, 100)
    p_ring = np.random.uniform(40, 120, 100)
    p_ratio = p_ring / (p_core + 1e-5)
    p_circ = np.random.uniform(0.4, 0.95, 100)

    b_core = np.random.uniform(180, 235, 100)
    b_ring = np.random.uniform(225, 255, 100)
    b_ratio = b_ring / (b_core + 1e-5)
    b_circ = np.random.uniform(0.75, 1.0, 100)

    X = np.vstack([
        np.column_stack([p_core, p_ring, p_ratio, p_circ]),
        np.column_stack([b_core, b_ring, b_ratio, b_circ]),
    ])
    y = np.array([1] * 100 + [0] * 100)

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    return clf


def analyze_image(
    image_path: str,
    output_img: str = "annotated_watershed.png",
    output_csv: str = "particle_report_watershed.csv",
):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    um_per_px, box = calibrate_px_per_um(gray)

    # Sobel edge gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(gx, gy)

    annotated = img.copy()

    if box is not None:
        bx, by, bw, bh = box
        inset = 10
        roi_bgr = img[by + inset : by + bh - inset, bx + inset : bx + bw - inset]
        roi_gray = gray[by + inset : by + bh - inset, bx + inset : bx + bw - inset]
        roi_sobel = sobel_mag[by + inset : by + bh - inset, bx + inset : bx + bw - inset]
        offset_x, offset_y = bx + inset, by + inset
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)
    else:
        roi_bgr = img
        roi_gray = gray
        roi_sobel = sobel_mag
        offset_x, offset_y = 0, 0

    bg_med = np.median(roi_gray)
    diff = cv2.absdiff(roi_gray, np.full_like(roi_gray, int(bg_med)))
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    # Split overlapping objects using Distance Transform + Watershed
    contours = watershed_split(thresh, roi_bgr)
    clf = train_quick_rf()

    records = []

    for cnt in contours:
        if cv2.contourArea(cnt) < 8:
            continue
        feats = extract_features(roi_gray, roi_sobel, cnt)
        X_sample = [[
            feats["core_mean"],
            feats["ring_mean"],
            feats["edge_to_core_ratio"],
            feats["circularity"],
        ]]
        pred = clf.predict(X_sample)[0]
        label = "particle" if pred == 1 else "bubble"

        equiv_diam_px = 2 * np.sqrt(feats["area_px"] / np.pi)
        diam_um = equiv_diam_px * um_per_px

        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        abs_cx, abs_cy = int(cx + offset_x), int(cy + offset_y)

        color = (0, 0, 255) if label == "particle" else (255, 0, 0)
        cv2.circle(annotated, (abs_cx, abs_cy), int(r) + 2, color, 2)

        records.append({
            "x_px": abs_cx,
            "y_px": abs_cy,
            "diameter_um": round(diam_um, 2),
            "class": label,
            "core_intensity": round(feats["core_mean"], 1),
            "edge_ring_intensity": round(feats["ring_mean"], 1),
            "edge_grad_mean": round(feats["grad_mean"], 1),
            "circularity": round(feats["circularity"], 2),
        })

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    cv2.imwrite(output_img, annotated)

    if not df.empty:
        particles = df[df["class"] == "particle"]
        c4 = int((particles["diameter_um"] >= 4).sum())
        c6 = int((particles["diameter_um"] >= 6).sum())
        c14 = int((particles["diameter_um"] >= 14).sum())
    else:
        particles = df
        c4 = c6 = c14 = 0

    scale_to_ml = 10.0
    iso_code = (
        f"{count_to_iso_code(c4 * scale_to_ml)}/"
        f"{count_to_iso_code(c6 * scale_to_ml)}/"
        f"{count_to_iso_code(c14 * scale_to_ml)}"
    )

    print(f"Calibration: {um_per_px:.2f} µm/px")
    print(f"Detected: {len(particles)} solid particles | {len(df) - len(particles)} air bubbles discarded")
    print(f"Counts (>=4µm / >=6µm / >=14µm): {c4} / {c6} / {c14}")
    print(f"Estimated ISO 4406 Code: {iso_code}")
    print(f"Saved {output_img} and {output_csv}")


if __name__ == "__main__":
    analyze_image(
        "sample_fluid.png",
        output_img="annotated_watershed.png",
        output_csv="particle_report_watershed.csv",
    )