import cv2
import matplotlib.pyplot as plt
import numpy as np


def showcase_erosion(image_path: str = "sample_fluid.png", out_path: str = "erosion_showcase.png"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Create binary mask of objects against median fluid background
    bg_med = np.median(gray)
    diff = cv2.absdiff(gray, np.full_like(gray, int(bg_med)))
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

# 1. Find the largest contour (the 1 cm x 1 cm reference box) and crop inside it
    all_cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if all_cnts:
        box_cnt = max(all_cnts, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(box_cnt)
        if bw * bh > 0.05 * (gray.shape[0] * gray.shape[1]):
            inset = 10
            gray = gray[by + inset : by + bh - inset, bx + inset : bx + bw - inset]
            thresh = thresh[by + inset : by + bh - inset, bx + inset : bx + bw - inset]

    # 2. Now find the actual particles/bubbles inside the box
    obj_contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obj_contours = [c for c in obj_contours if cv2.contourArea(c) > 20]    

    # Pick the largest object so it's easy to see in the demo
    cnt = max(obj_contours, key=cv2.contourArea)

    # Full object mask, eroded core mask, and 1-px outer ring maskk
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)

    kernel = np.ones((3, 3), np.uint8)
    core_mask = cv2.erode(mask, kernel, iterations=1)
    ring_mask = cv2.subtract(mask, core_mask)

    # Compute exact brightness stats for the title
    core_mean = float(np.mean(gray[core_mask > 0])) if np.any(core_mask) else 0.0
    ring_mean = float(np.mean(gray[ring_mask > 0])) if np.any(ring_mask) else 0.0

    # Crop tightly around the object with a small pad
    x, y, w, h = cv2.boundingRect(cnt)
    pad = 10
    y1, y2 = max(0, y - pad), min(gray.shape[0], y + h + pad)
    x1, x2 = max(0, x - pad), min(gray.shape[1], x + w + pad)

    # Plot side by side
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    fig.suptitle(
        f"Erosion Feature Extraction  |  core_mean = {core_mean:.1f}  |  ring_mean = {ring_mean:.1f}",
        fontsize=12,
        fontweight="bold",
    )

    panels = [
        (gray[y1:y2, x1:x2], "1. Original Object", "gray"),
        (mask[y1:y2, x1:x2], "2. Full Mask", "gray"),
        (core_mask[y1:y2, x1:x2], "3. Eroded Core", "gray"),
        (ring_mask[y1:y2, x1:x2], "4. Outer Ring (1 px)", "gray"),
    ]

    for ax, (data, title, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path} (core_mean={core_mean:.1f}, ring_mean={ring_mean:.1f})")


if __name__ == "__main__":
    showcase_erosion("sample_fluid.png")