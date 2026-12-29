"""
burgundy try-on 💄
see burgundy eyeliner, lash tint and lipstick on your face live, before you commit.

based on the "Burgundy Liner Try-On" beginner computer vision build guide by Hinna.

setup (python 3.10 to 3.12):
    pip install -r requirements.txt
    (stays on mediapipe 0.10.35, see the README for why)

run:
    python burgundy_tryon.py                  # live webcam
    python burgundy_tryon.py --image me.jpg   # try it on a photo
    python burgundy_tryon.py --image me.jpg --out result.png   # save without opening a window

controls (click the video window first):
    l  liner on/off         m  lash tint on/off      w  wing on/off
    p  lipstick on/off      c  cycle shades          d  face mesh dots
    b  before / after split [  softer   ]  bolder    h  hide on-screen text
    s  save a snapshot      q  quit (or close the window)
"""

import argparse
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# keep the model next to this file, so running from another folder doesn't download it again
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
CAMERA_INDEX = 0          # change to 1 if the wrong camera opens
WINDOW = "burgundy try-on"

# shades in BGR (opencv's color order)
SHADES = [
    ("plum burgundy", (54, 14, 74)),   # #4A0E36  dark purple burgundy (default)
    ("blackberry", (46, 13, 58)),      # #3A0D2E  deepest, almost black
    ("mulberry", (72, 24, 92)),        # #5C1848  a little brighter purple
    ("wine red", (54, 26, 109)),       # #6D1A36  the red burgundy, for comparison
    ("classic black", (20, 20, 20)),   # for comparison
]
PINK = (122, 68, 232)                  # #E8447A, for the mesh dots

# mediapipe landmark indices for each eye, ordered inner corner -> outer corner
EYES = [
    {"upper": [133, 173, 157, 158, 159, 160, 161, 246, 33],
     "lower": [133, 155, 154, 153, 145, 144, 163, 7, 33]},
    {"upper": [362, 398, 384, 385, 386, 387, 388, 466, 263],
     "lower": [362, 382, 381, 380, 374, 373, 390, 249, 263]},
]

# mediapipe landmark indices around the lips, in order around each loop
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
              409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
              415, 310, 311, 312, 13, 82, 81, 80, 191]


# ---------- helpers ----------

def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("downloading the face landmarker model (one time only)...")
    # download to a temporary name first, so a cut-off download never leaves a broken model behind
    partial = MODEL_PATH + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        os.replace(partial, MODEL_PATH)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def densify(points, n=40):
    """spread n evenly spaced points along a curve so the lines look smooth"""
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if dist[-1] == 0:
        return np.repeat(points[:1], n, axis=0)
    t = np.linspace(0, dist[-1], n)
    return np.stack([np.interp(t, dist, points[:, 0]), np.interp(t, dist, points[:, 1])], axis=1)


def to_pixels(landmarks, w, h):
    return np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)


def pt(p):
    return tuple(int(round(v)) for v in p)


class Smoother:
    """averages landmarks over frames so the makeup doesn't jitter on camera"""

    def __init__(self, keep=0.5):
        self.keep, self.prev = keep, None

    def update(self, pts):
        self.prev = pts if self.prev is None else self.keep * self.prev + (1 - self.keep) * pts
        return self.prev

    def reset(self):
        self.prev = None


# ---------- the makeup ----------

def paint_eye(pts, eye, liner_mask, lash_mask, s):
    upper = densify(pts[eye["upper"]])
    lower = densify(pts[eye["lower"]])
    inner, outer = upper[0], upper[-1]
    width = np.linalg.norm(outer - inner)
    if width < 2:          # eye too small to draw on (face far away or half off screen)
        return
    center = (upper.mean(axis=0) + lower.mean(axis=0)) / 2
    up = unit(upper[len(upper) // 2] - lower[len(lower) // 2])
    out_dir = unit(outer - inner)

    if s["lashes"]:
        # tint right at the lash roots
        cv2.polylines(lash_mask, [np.int32(upper)], False, 200,
                      max(1, int(width * 0.03)), cv2.LINE_AA)
        # upper lashes fan out and get longer toward the outer corner
        for i in range(4, len(upper) - 1):
            t = i / (len(upper) - 1)
            p = upper[i]
            direction = unit(unit(p - center) + 0.6 * up + 0.35 * t * out_dir)
            end = p + direction * width * (0.10 + 0.12 * t)
            cv2.line(lash_mask, pt(p), pt(end), 255, max(1, int(width * 0.012)), cv2.LINE_AA)
        # a few soft lower lashes
        for i in range(10, len(lower) - 3, 3):
            p = lower[i]
            end = p + unit(p - center) * width * 0.05
            cv2.line(lash_mask, pt(p), pt(end), 140, 1, cv2.LINE_AA)

    if s["liner"]:
        # hug the lash line: nudge each point slightly away from the eye
        lifted = np.array([p + unit(p - center) * width * 0.02 for p in upper])
        n = len(lifted)
        for i in range(n - 1):
            t = i / (n - 1)  # 0 at the inner corner, 1 at the outer corner
            thick = max(1, int(width * (0.025 + 0.05 * t)))
            cv2.line(liner_mask, pt(lifted[i]), pt(lifted[i + 1]), 255, thick, cv2.LINE_AA)
        if s["wing"]:
            tip = lifted[-1] + unit(out_dir + 0.85 * up) * width * 0.30
            base = lifted[int(n * 0.8)] + up * width * 0.03
            cv2.fillConvexPoly(liner_mask, np.int32([lifted[-1], tip, base]), 255, cv2.LINE_AA)


def paint_lips(pts, lip_mask):
    """fill the lip outline, then cut the open mouth back out so teeth stay white"""
    cv2.fillPoly(lip_mask, [np.int32(pts[LIPS_OUTER])], 255, cv2.LINE_AA)
    cv2.fillPoly(lip_mask, [np.int32(pts[LIPS_INNER])], 0, cv2.LINE_AA)


def blend(frame, mask, color, opacity, blur):
    m = cv2.GaussianBlur(mask, (0, 0), blur).astype(np.float32) / 255
    m = np.clip(m * opacity, 0, 1)[..., None]
    return (frame * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)


def apply_makeup(frame, pts, s):
    h, w = frame.shape[:2]
    liner = np.zeros((h, w), np.uint8)
    lashes = np.zeros((h, w), np.uint8)
    for eye in EYES:
        paint_eye(pts, eye, liner, lashes, s)
    eye_w = np.linalg.norm(pts[33] - pts[133])
    color = SHADES[s["shade"]][1]
    out = frame
    if s["lips"]:
        lips = np.zeros((h, w), np.uint8)
        paint_lips(pts, lips)
        out = blend(out, lips, color, 0.45 * s["strength"], max(1.0, eye_w * 0.04))
    if s["lashes"]:
        out = blend(out, lashes, color, 0.55 * s["strength"], max(0.6, eye_w * 0.012))
    if s["liner"]:
        out = blend(out, liner, color, 0.85 * s["strength"], max(0.8, eye_w * 0.02))
    return out


# ---------- display ----------

def draw_mesh(frame, pts):
    for p in pts:
        cv2.circle(frame, pt(p), 1, PINK, -1, cv2.LINE_AA)


def label(frame, text, org, scale=0.6):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def render(frame, pts, s, hud=True):
    out = frame.copy()
    if pts is not None:
        out = apply_makeup(out, pts, s)
        if s["mesh"]:
            draw_mesh(out, pts)
    elif hud:
        label(out, "no face found, get closer to the light", (20, out.shape[0] - 20))
    if s["split"]:
        before = frame.copy()
        if hud:
            label(before, "before", (20, 30), 0.8)
            label(out, "after", (20, 30), 0.8)
        out = np.hstack([before, out])
    if hud and s["hud"]:
        on = lambda k: "on" if s[k] else "off"
        text = (f"{SHADES[s['shade']][0]}  |  liner {on('liner')}  lashes {on('lashes')}  "
                f"wing {on('wing')}  lips {on('lips')}  |  strength {s['strength']:.1f}")
        label(out, text, (20, 60 if s["split"] else 30))
    return out


def handle_key(key, s):
    """returns False when it's time to quit"""
    toggles = {"l": "liner", "m": "lashes", "w": "wing", "p": "lips",
               "d": "mesh", "b": "split", "h": "hud"}
    ch = chr(key) if key < 256 else ""
    if ch == "q" or key == 27:
        return False
    if ch in toggles:
        s[toggles[ch]] = not s[toggles[ch]]
    elif ch == "c":
        s["shade"] = (s["shade"] + 1) % len(SHADES)
    elif ch == "[":
        s["strength"] = max(0.3, s["strength"] - 0.1)
    elif ch == "]":
        s["strength"] = min(1.3, s["strength"] + 0.1)
    return True


def window_closed():
    """true once the window's close button has been clicked"""
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def save(frame, pts, s):
    name = f"tryon_{time.strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(name, render(frame, pts, s, hud=False))  # saves without the text
    print(f"saved {name}")


# ---------- modes ----------

def run_live(s):
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("couldn't open the webcam. try changing CAMERA_INDEX at the top of the file.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    smoother, last_ts = Smoother(), 0

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view, like a selfie cam
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            pts = None
            if result.face_landmarks:
                pts = smoother.update(to_pixels(result.face_landmarks[0], w, h))
            else:
                smoother.reset()

            cv2.imshow(WINDOW, render(frame, pts, s))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                save(frame, pts, s)
            elif not handle_key(key, s) or window_closed():
                break

    cap.release()
    cv2.destroyAllWindows()


def find_face(frame):
    """landmarks for one photo, or None if there's no face in it"""
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    h, w = frame.shape[:2]
    return to_pixels(result.face_landmarks[0], w, h)


def run_image(path, s, out_path=None):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"couldn't read {path}")
    pts = find_face(frame)
    if pts is None:
        raise SystemExit("no face found in that photo. try a brighter, front-facing one.")

    if out_path:  # save straight to a file, no window
        cv2.imwrite(out_path, render(frame, pts, s, hud=False))
        print(f"saved {out_path}")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    while True:
        cv2.imshow(WINDOW, render(frame, pts, s))
        key = cv2.waitKey(30) & 0xFF
        if window_closed():
            break
        if key == 255:
            continue
        if key == ord("s"):
            save(frame, pts, s)
        elif not handle_key(key, s):
            break
    cv2.destroyAllWindows()


def default_settings():
    return {
        "liner": True, "lashes": True, "wing": True, "lips": False, "mesh": False,
        "split": False, "hud": True, "shade": 0, "strength": 1.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="burgundy liner, lash tint and lipstick try-on")
    parser.add_argument("--image", help="path to a photo instead of the webcam")
    parser.add_argument("--out", help="with --image: save the result to this file instead of opening a window")
    parser.add_argument("--lips", action="store_true", help="start with lipstick on")
    args = parser.parse_args()

    settings = default_settings()
    settings["lips"] = args.lips
    ensure_model()
    if args.image:
        run_image(args.image, settings, args.out)
    else:
        run_live(settings)
