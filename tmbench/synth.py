"""Synthetic test videos with a known number of movement cycles."""
import cv2
import numpy as np


def make_video(path, hz=0.7, fps=30, dur=40, size=320, pause=(15, 20), asym=False, two_objects=False, seed=0):
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur((rng.random((size, size)) * 60 + 170).astype(np.uint8), (9, 9), 0)
    tex = cv2.GaussianBlur((rng.random((60, 60)) * 255).astype(np.uint8), (5, 5), 0)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    phase, prev_t = 0.0, 0.0
    for k in range(int(dur * fps)):
        t = k / fps
        moving = not (pause and pause[0] <= t < pause[1])
        if moving:
            phase += hz * (t - prev_t)
        prev_t = t
        ph = phase % 1.0
        if asym:   # quick pull (20% of cycle), slow return
            x = np.sin(np.pi * ph / 0.4) if ph < 0.2 else np.cos(np.pi * (ph - 0.2) / 1.6)
        else:
            x = np.sin(2 * np.pi * ph)
        img = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        cx = int(size / 2 + size * 0.25 * x) - 30
        img[size // 2 - 30:size // 2 + 30, cx:cx + 60] = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
        if two_objects:   # a still second object
            img[20:80, 20:80] = 60
        vw.write(img)
    vw.release()
    return phase  # true number of completed cycles


def make_stitch_pull_video(
    path,
    stitch_times=(3.0, 6.0, 9.0, 12.0, 15.0),
    fps=30,
    dur=18.0,
    width=480,
    height=270,
    loose_cloth=False,
    seed=0,
):
    """Generates a synthetic hoop-ring video where the hoop tips edge-on at each stitch pull.

    Returns the list of ground-truth stitch timestamps (seconds).
    """
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur((rng.random((height, width, 3)) * 55 + 65).astype(np.uint8), (9, 9), 0)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    st_arr = [float(t) for t in stitch_times]
    cx, cy = width // 2, height // 2
    rx = int(width * 0.19)

    for k in range(int(dur * fps)):
        t = k / fps
        # Sharp tilt dip centered at each stitch time (minor/major drops from ~0.92 down to ~0.42)
        dip = 0.0
        for st in st_arr:
            dip = max(dip, float(np.exp(-0.5 * ((t - st) / 0.22) ** 2)))
        tilt = max(0.38, 0.92 - 0.50 * dip)
        ry = max(12, int(round(rx * tilt)))

        frame = bg.copy()
        if loose_cloth:
            # Distracting overhanging white cloth below the hoop (must not break ring ellipse!)
            cv2.rectangle(frame, (cx - rx - 30, cy + 15), (cx + rx + 40, height - 5), (235, 235, 235), -1)

        # White drum interior + distinct beige/tan wooden hoop ring
        cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, (242, 242, 242), -1)
        cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, (115, 165, 205), 6)  # BGR beige/wood
        cv2.ellipse(frame, (cx, cy), (rx + 4, ry + 4), 0, 0, 360, (55, 70, 85), 2)
        vw.write(frame)

    vw.release()
    return st_arr
