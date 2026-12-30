import cv2
import numpy as np


def generate_sample(output_path="sample_fluid.png"):
  img = np.full((1000, 1000, 3), 210, dtype=np.uint8)

  noise = np.random.normal(0, 3, img.shape).astype(np.int16)
  img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

  cv2.rectangle(img, (250, 250), (750, 750), (30, 30, 30), 4)

  np.random.seed(42)

  for _ in range(35):
    cx, cy = np.random.randint(280, 720), np.random.randint(280, 720)
    r = np.random.randint(3, 12)
    color = int(np.random.randint(10, 45))
    cv2.circle(img, (cx, cy), r, (color, color, color), -1)

  for _ in range(25):
    cx, cy = np.random.randint(280, 720), np.random.randint(280, 720)
    r = np.random.randint(5, 16)
    cv2.circle(img, (cx, cy), r + 1, (140, 140, 140), 1)
    cv2.circle(img, (cx, cy), r, (250, 250, 250), 2)
    cv2.circle(img, (cx, cy), max(1, r - 2), (222, 222, 222), -1)

  cv2.imwrite(output_path, img)
  print(f"Saved {output_path}")


if __name__ == "__main__":
  generate_sample()