"""
Live face recognition view on the webcam.

    python "live view.py"
    python "live view.py" --me Jad

Layout:
    left   - what every model sees: the detectors (face found?) and the recognizers (name + score bar,
             the white tick is the model's cutoff), then the switches and the blink counter
    centre - the camera, mirrored like a selfie camera, with the face box and the decision above it
    below  - the improved system's single decision
    right  - the filters, in groups; click one (or N / P to cycle, 0 for none)

Improvements we added on top of the plain models (each can be switched off to compare):
    F  detector fallback  - if dlib's or FaceNet's own detector misses, they use YuNet's face
    L  liveness check     - a name is only VERIFIED after a blink, so a printed photo fails
    T  smoothing          - scores averaged over recent frames, so names don't flicker
    plus a majority vote of the recognizers and a "FACE COVERED" alert when a face is there
    but almost no detector can see it.

Smoothness: the video runs at the camera's speed. The models run in a background thread on the
newest frame and the screen shows their latest answer (so it never waits for them); dlib runs in
its own process. Faces are searched in a 640 px copy of the frame and MTCNN skips faces under 40 px.

Filters (see filters.py) are drawn on the frame BEFORE any model sees it, so the panel shows whether
each model still finds and recognizes the face with that filter on.

Keys:  click / N / P / 0 filters   F fallback   L liveness   T smoothing   S snapshot   B box   Q / Esc quit
"""
import argparse
import multiprocessing as mp
import queue
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

import facekit as fk
import filters

CPU_GROUP = {"haar", "yunet", "sface"}
GPU_GROUP = {"mtcnn", "facenet"}
# every Snapchat filter + the privacy strengths + "Learned privacy" (when Mohannad's model file exists)
FILTER_LABELS = filters.live_filter_labels((fk.MODELS_DIR / "face_privacy.pt").is_file())
FILTER_ORDER = list(FILTER_LABELS)
SLOW_WHOLE_FRAME = {"cartoon"}
LEARNED_EVERY = 10  # the learned selector re-chooses its filter every N frames (it tries all 10 filters)

FILTER_GROUPS = [
    ("COVER THE FACE", ["sunglasses", "mask", "mask_glasses", "censor", "cap", "beard"]),
    ("STICKERS + WARPS", ["dog", "clown", "bigeyes", "beauty"]),
    ("DESTROY DETAIL", ["blur_light", "blur", "blur_strong", "pixelate_light", "pixelate", "pixelate_strong"]),
    ("WHOLE-FRAME LOOK", ["cartoon", "vintage", "night", "glitch"]),
    ("LEARNED (MOHANNAD)", [filters.LEARNED_FILTER]),
]
SHORT = {"pixelate_light": "Light pixel", "pixelate_strong": "Strong pixel", "pixelate": "Pixelate",
         "mask_glasses": "Mask + shades", "blur": "Blur", "learned": "Learned privacy"}
HINTS = {
    "none": "The clean camera image.",
    "sunglasses": "Covers the eyes. Most models still recognise you.",
    "mask": "Covers the nose and mouth, like a medical mask.",
    "mask_glasses": "Mask and sunglasses together: only the forehead and brows are left.",
    "censor": "A black bar over the eyes.",
    "cap": "Covers the forehead and hair.",
    "beard": "Covers the jaw and chin.",
    "dog": "AR stickers: dog ears, nose and tongue.",
    "clown": "AR stickers: red nose, wig and face paint.",
    "bigeyes": "Warps the face: enlarges the eyes.",
    "beauty": "Smooths the skin like a beauty filter.",
    "blur_light": "Mild blur. The models usually still cope.",
    "blur": "Standard blur, close to the tipping point.",
    "blur_strong": "Heavy blur: the face's detail is gone.",
    "pixelate_light": "Big pixels, but enough of them to keep the face.",
    "pixelate": "10 x 12 blocks: almost nothing is left to recognise.",
    "pixelate_strong": "6 x 8 blocks: even detectors start losing the face.",
    "cartoon": "The whole frame drawn as a cartoon.",
    "vintage": "Old-photo sepia colours.",
    "night": "Dark and noisy, like a low-light camera.",
    "glitch": "Shifted colour channels, like a broken screen.",
    "learned": f"A small network picks a privacy filter for this face (re-chosen every {LEARNED_EVERY} frames).",
}

# ---- canvas layout (pixels). The window is scaled down to fit smaller screens.
M = 16
LEFT_W, RIGHT_W = 372, 336
VID_W, VID_H = 1120, 630
VID_X, VID_Y = M + LEFT_W + M, M
RIGHT_X = VID_X + VID_W + M
CARD_Y, CARD_H = VID_Y + VID_H + 12, 100
CANVAS_W = RIGHT_X + RIGHT_W + M
CANVAS_H = CARD_Y + CARD_H + M


def onoff(v):
    return "ON" if v else "OFF"


def screen_size():
    try:
        if sys.platform == "win32":
            import ctypes
            u = ctypes.windll.user32
            return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        return 1920, 1080


def wrap(text, scale, width):
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if fk.ui_text_width(test, scale) > width and line:
            lines.append(line)
            line = word
        else:
            line = test
    return lines + ([line] if line else [])


class ModelRunner:
    """Runs the models in a background thread, always on the newest frame, so the video never
    waits for them. OpenCV and PyTorch release Python's GIL while they compute."""

    def __init__(self, system, detect_width):
        self.system, self.detect_width = system, detect_width
        self.cond = threading.Condition()
        self.job, self.result, self.count, self.running = None, None, 0, True
        self.gaps = deque(maxlen=20)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame, fallback, generation):
        with self.cond:
            self.job = (frame, fallback, generation)  # an older frame still waiting is simply replaced
            self.cond.notify()

    def latest(self):
        with self.cond:
            return self.count, self.result

    def per_second(self):
        with self.cond:
            return len(self.gaps) / sum(self.gaps) if self.gaps else 0.0

    def _run(self):
        last = time.perf_counter()
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None or not self.running)
                if not self.running:
                    return
                frame, fallback, generation = self.job
                self.job = None
            try:
                r = self.system.analyze_parallel(frame, [CPU_GROUP, GPU_GROUP], detect_width=self.detect_width)
                if fallback:
                    self.system.apply_fallback(frame, r)
            except Exception as e:  # keep the video running even if one frame fails
                print("model error:", e)
                continue
            now = time.perf_counter()
            with self.cond:
                self.result, self.count = (r, generation), self.count + 1
                self.gaps.append(now - last)
                last = now

    def stop(self):
        with self.cond:
            self.running = False
            self.cond.notify()
        self.thread.join(timeout=2)


class FilterPanel:
    """The right-hand filter panel. Drawn once per selection (cached) and pasted on every frame."""

    def __init__(self):
        self.cache_key, self.image, self.rects, self.hint_y = None, None, {}, 0

    def draw(self, current):
        if self.cache_key == current:
            return self.image
        img = np.zeros((CANVAS_H - 2 * M, RIGHT_W, 3), np.uint8)
        img[:] = fk.UI_BG
        h, w = img.shape[:2]
        fk.ui_panel(img, 0, 0, w, h, alpha=1.0)
        x0, pad = 0, 16
        y = 34
        fk.ui_text(img, "FILTERS", (pad, y), 0.5, fk.UI_BLUE, 1, fk.FONT_HEAD)
        fk.ui_text(img, "click  -  N / P cycle  -  0 none", (pad + 92, y), 0.4, fk.UI_MUTED)
        y += 14
        rects = {}

        def chip(name, x1, y1, x2, y2):
            on = name == current
            label = SHORT.get(name, FILTER_LABELS[name])
            fk.ui_round_rect(img, x1, y1, x2, y2, fk.UI_BLUE if on else fk.UI_CHIP, 13)
            if not on:
                fk.ui_round_rect(img, x1, y1, x2, y2, fk.UI_BORDER, 13, 1)
            scale = 0.48
            while fk.ui_text_width(label, scale) > x2 - x1 - 18 and scale > 0.36:
                scale -= 0.02
            tx = x1 + (x2 - x1 - fk.ui_text_width(label, scale)) // 2
            fk.ui_text(img, label, (tx, y1 + 18), scale, fk.UI_BG if on else fk.UI_TEXT, 1)
            rects[name] = (RIGHT_X + x1, M + y1, RIGHT_X + x2, M + y2)

        chip("none", pad, y, w - pad, y + 28)
        y += 28
        col_w = (w - 2 * pad - 8) // 2
        for title, names in FILTER_GROUPS:
            names = [n for n in names if n in FILTER_LABELS]
            if not names:
                continue
            y += 26
            fk.ui_text(img, title, (pad, y), 0.38, fk.UI_MUTED, 1)
            y += 8
            for i, name in enumerate(names):
                col, row = i % 2, i // 2
                if len(names) == 1:
                    x1, x2 = pad, w - pad
                else:
                    x1 = pad + col * (col_w + 8)
                    x2 = x1 + col_w
                chip(name, x1, y + row * 34, x2, y + row * 34 + 28)
            y += ((len(names) + 1) // 2) * 34 - 6
        y += 22
        cv2.line(img, (pad, y), (w - pad, y), fk.UI_BORDER, 1, cv2.LINE_AA)
        self.hint_y = y + 26
        self.cache_key, self.image, self.rects = current, img, rects
        return img


def fit_video(frame):
    """Scale + mirror the camera frame into the video area. Returns (image, scale, x offset, y offset)."""
    h, w = frame.shape[:2]
    s = min(VID_W / w, VID_H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = cv2.resize(cv2.flip(frame, 1), (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return img, s, (VID_W - nw) // 2, (VID_H - nh) // 2


_corners = {}


def outside_corners(w, h, r=18):
    """Pixels of a w x h rectangle that fall outside its rounded corners (cached)."""
    if (w, h) not in _corners:
        m = np.zeros((h, w), np.uint8)
        fk.ui_round_rect(m, 0, 0, w - 1, h - 1, 255, r)
        _corners[(w, h)] = np.nonzero(m == 0)
    return _corners[(w, h)]


_backgrounds = {}


def background(panel_h, vid_rect):
    """Everything that does not change from frame to frame (page colour, empty cards, video border),
    drawn once and copied each frame."""
    key = (panel_h, vid_rect)
    if key not in _backgrounds:
        if len(_backgrounds) > 8:
            _backgrounds.clear()
        view = np.empty((CANVAS_H, CANVAS_W, 3), np.uint8)
        view[:] = fk.UI_BG
        fk.ui_panel(view, M, M, M + LEFT_W, M + panel_h, alpha=1.0)
        fk.ui_panel(view, M, M + panel_h + 12, M + LEFT_W, CARD_Y + CARD_H, alpha=1.0)
        fk.ui_panel(view, VID_X, CARD_Y, VID_X + VID_W, CARD_Y + CARD_H, alpha=1.0)
        x, y, w, h = vid_rect
        fk.ui_round_rect(view, x - 1, y - 1, x + w, y + h, fk.UI_BORDER, 19, 1)
        _backgrounds[key] = view
    return _backgrounds[key]


def draw_face(view, box, text, color, vx, vy, vw, vh):
    """Corner box + decision label, clamped to the video area."""
    x1, y1, x2, y2 = [int(v) for v in box]
    fk.ui_corners(view, (x1, y1, x2, y2), color)
    short = "Conflict" if text.startswith("Conflict") else text.split("  -  ")[0]
    tw = fk.ui_text_width(short, 0.62, 1, fk.FONT_HEAD) + 22
    lx = int(np.clip(x1, vx + 6, vx + vw - tw - 6))
    ly = y1 - 38 if y1 - 38 > vy + 6 else min(y2 + 10, vy + vh - 36)
    fk.ui_round_rect(view, lx, ly, lx + tw, ly + 30, color, 9)
    fk.ui_text(view, short, (lx + 11, ly + 21), 0.62, fk.UI_BG, 1, fk.FONT_HEAD)


def draw_controls(view, y, switches, live_state, use_liveness):
    """Left column, under the model panel: the switches and the blink counter."""
    x, w = M, LEFT_W
    fk.ui_text(view, "SWITCHES", (x + 18, y + 26), 0.4, fk.UI_MUTED, 1)
    yy = y + 52
    for key, label, on in switches:
        fk.ui_round_rect(view, x + 18, yy - 17, x + 42, yy + 7, fk.UI_CHIP, 6)
        fk.ui_text(view, key, (x + 24, yy), 0.48, fk.UI_TEXT, 1, fk.FONT_HEAD)
        fk.ui_text(view, label, (x + 54, yy), 0.5, fk.UI_TEXT if on is not False else fk.UI_MUTED)
        if on is not None:
            fk.ui_pill(view, x + w - 64, yy - 16, onoff(on), on, fk.UI_GREEN)
        yy += 32
    yy += 6
    fk.ui_text(view, "BLINK LIVENESS", (x + 18, yy), 0.4, fk.UI_MUTED, 1)
    yy += 24
    if not use_liveness:
        txt = "off"
    elif live_state["calibrated"]:
        txt = f"{live_state['blinks']} blinks  -  eye ratio {live_state['ear']:.2f}"
    else:
        txt = "learning your eyes..."
    fk.ui_text(view, txt, (x + 18, yy), 0.5, fk.UI_TEXT)
    if use_liveness and live_state["live"]:
        fk.ui_pill(view, x + w - 64, yy - 16, "LIVE", True, fk.UI_GREEN)


def draw_decision(view, text, color, filter_text, speed_text):
    x1, y1, x2, y2 = VID_X, CARD_Y, VID_X + VID_W, CARD_Y + CARD_H
    fk.ui_round_rect(view, x1 + 12, y1 + 14, x1 + 18, y2 - 14, color, 3)
    fk.ui_text(view, "SYSTEM DECISION", (x1 + 34, y1 + 28), 0.42, fk.UI_MUTED, 1)
    scale = 0.95 if fk.ui_text_width(text, 0.95, 1, fk.FONT_HEAD) < VID_W - 80 else 0.7
    fk.ui_text(view, text, (x1 + 34, y1 + 70), scale, color, 1, fk.FONT_HEAD)
    fk.ui_text(view, speed_text, (x2 - 20 - fk.ui_text_width(speed_text, 0.42), y1 + 28), 0.42, fk.UI_MUTED)
    if filter_text:
        label = f"filter: {filter_text}"
        fk.ui_pill(view, x2 - 20 - fk.ui_text_width(label, 0.42) - 18, y1 + 54, label, True, fk.UI_BLUE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=fk.DEFAULT_CAMERA, help="camera index or part of its name (default: BRIO)")
    ap.add_argument("--me", default=None, help="your enrolled name; lines turn green only when it says this name")
    ap.add_argument("--data", default=str(fk.DEFAULT_DATA))
    ap.add_argument("--detect-width", type=int, default=640, help="width faces are searched at (0 = full size)")
    ap.add_argument("--window", type=int, default=8, help="model answers averaged by the smoothing")
    ap.add_argument("--no-dlib", action="store_true", help="skip dlib (hog + its recognizer)")
    ap.add_argument("--filter", default="none", choices=FILTER_ORDER, help="filter to start with")
    ap.add_argument("--robust-facenet", action="store_true", help="use our fine-tuned FaceNet (robust facenet.py)")
    args = ap.parse_args()

    worker = None
    if not args.no_dlib:
        frames_q, out_q = mp.Queue(maxsize=1), mp.Queue(maxsize=2)
        worker = mp.Process(target=fk.dlib_worker, args=(args.data, frames_q, out_q), daemon=True)
        worker.start()
    system = fk.FaceSystem(args.data, detectors=["haar", "yunet", "mtcnn"], recognizers=["sface", "facenet"],
                           robust_facenet=args.robust_facenet)
    system.detectors["mtcnn"].mtcnn.min_face_size = 40  # skip tiny faces: ~25% faster, webcam faces are bigger
    if not system.people:
        print("Nobody is enrolled yet - run enroll.py first.")
    liveness = fk.BlinkLiveness()
    placer = fk.YuNetDetector()  # its own copy: the model thread uses the system's YuNet at the same time
    if worker:
        print("waiting for dlib process ...", out_q.get(timeout=120))

    grabber = fk.FrameGrabber(fk.open_camera(args.camera))
    runner = ModelRunner(system, args.detect_width or None)
    panel = FilterPanel()
    smoother = fk.Smoother(window=args.window)
    smoothing, show_boxes, fallback, use_liveness = True, True, True, True
    snap_dir = fk.RESULTS_DIR / "snapshots"
    raw, fast_smooth, slow_raw, slow_smooth = {}, {}, {}, {}
    seen_count, generation = 0, 0
    times = deque(maxlen=30)
    last_count, last_t, frame_i = 0, time.perf_counter(), 0
    geom, box_s, missing = None, None, 0
    selector, learned_key, learned_at = None, None, -LEARNED_EVERY
    title = "Live recognition"
    if system.robust:  # our fine-tuned weights (robust facenet.py)
        fk.MODEL_LABEL["facenet"] = "FaceNet (fine-tuned)"

    sw, sh = screen_size()
    scale = min(1.0, 0.96 * sw / CANVAS_W, 0.86 * sh / CANVAS_H)
    win = "Counter AI - live face recognition"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    ui = {"filter": args.filter, "changed": False}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        x, y = x / scale, y / scale
        for name, (x1, y1, x2, y2) in panel.rects.items():
            if x1 <= x <= x2 and y1 <= y <= y2 and name != ui["filter"]:
                ui["filter"], ui["changed"] = name, True

    cv2.setMouseCallback(win, on_mouse)
    while True:
        ok, clean, last_count = grabber.read(last_count)
        if not ok:
            print("camera read failed")
            break
        frame_i += 1
        if ui["changed"]:  # new filter: forget everything measured under the old one
            smoother = fk.Smoother(window=args.window)
            generation += 1
            raw, fast_smooth, slow_raw, slow_smooth, ui["changed"] = {}, {}, {}, {}, False
            learned_key, learned_at = None, -LEARNED_EVERY
            print(f"filter: {FILTER_LABELS[ui['filter']]}")

        # 1. find the face on the CLEAN frame (fast, every frame): places the filter and the face box
        k = 640 / clean.shape[1] if clean.shape[1] > 640 else 1.0
        small = cv2.resize(clean, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k != 1.0 else clean
        f = fk.largest(placer.detect(small))
        face = fk.scale_face(f, 1 / k, clean.shape) if f else None
        new = filters.FaceGeom.from_face(face) if face else None

        # 2. the filter: every model sees this frame
        frame, filter_text = clean, ""
        active = ui["filter"]
        if active != "none":
            geom = new.blend(geom, 0.6) if new else None
            if active == filters.LEARNED_FILTER:
                if new is not None:
                    if selector is None:
                        from train_face_privacy import load_selector, select_filter
                        selector = load_selector()
                        to_key = {filters.privacy_label(a): a for a in selector[3]}
                    if learned_key is None or frame_i - learned_at >= LEARNED_EVERY:
                        _, label = select_filter(clean, face, selector)
                        learned_key, learned_at = to_key.get(label, "pixelate"), frame_i
                if learned_key:
                    frame = filters.apply_privacy(learned_key, clean, geom)
                    filter_text = f"Learned privacy -> {filters.privacy_label(learned_key)}"
                else:
                    filter_text = "Learned privacy (waiting for a face)"
            elif active in SLOW_WHOLE_FRAME and clean.shape[1] > 960:
                # whole-frame looks are slow at full size: draw them at 960 px and scale back up
                k2 = 960 / clean.shape[1]
                small2 = cv2.resize(clean, None, fx=k2, fy=k2, interpolation=cv2.INTER_AREA)
                frame = cv2.resize(filters.apply_privacy(active, small2, None), (clean.shape[1], clean.shape[0]))
                filter_text = FILTER_LABELS[active]
            else:
                frame = filters.apply_privacy(active, clean, geom)
                filter_text = FILTER_LABELS[active]

        # 3. hand the newest frame to the models (they skip frames they have no time for)
        runner.submit(frame, fallback, generation)
        if worker:
            try:
                frames_q.put_nowait((frame, fallback, generation))
            except queue.Full:
                pass

        # 4. collect the newest answers
        count, latest = runner.latest()
        if count != seen_count and latest and latest[1] == generation:
            seen_count = count
            raw = latest[0]
            fast_smooth = smoother.update(raw, ["sface", "facenet"])
        if worker:
            try:
                while True:
                    gen, answer = out_q.get_nowait()
                    if gen == generation:  # skip answers computed under the previous filter
                        slow_raw = answer
                        slow_smooth = smoother.update(slow_raw, ["dlib"])
            except queue.Empty:
                pass
        results = {k2: v for k2, v in raw.items() if k2 != "_detections"}
        results.update(slow_raw)
        if smoothing:
            results.update(fast_smooth)
            results.update(slow_smooth)
        live_state = liveness.update(frame, face.box if face else None)

        now = time.perf_counter()
        times.append(now - last_t)
        last_t = now
        fps = len(times) / sum(times)
        if results:
            text, color = fk.verdict(results, live_state if use_liveness else None)
        else:
            text, color = "Starting the models ...", fk.UI_MUTED

        # 5. draw
        vid, s, ox, oy = fit_video(frame)
        vh, vw = vid.shape[:2]
        panel_h = max(fk.model_panel_height(results) if results else 0, 120)
        view = background(panel_h, (VID_X + ox, VID_Y + oy, vw, vh)).copy()
        vid[outside_corners(vw, vh)] = fk.UI_BG  # rounded video corners
        view[VID_Y + oy:VID_Y + oy + vh, VID_X + ox:VID_X + ox + vw] = vid

        target = face.box if face else None
        if target is not None:
            x1, y1, x2, y2 = fk.mirror_box(target, clean.shape[1])
            target = np.array([x1, y1, x2, y2], np.float32) * s + [VID_X + ox, VID_Y + oy] * 2
            box_s = target if box_s is None else box_s + 0.5 * (target - box_s)  # glide instead of jump
            missing = 0
        else:
            missing += 1
            if missing > 6:
                box_s = None
        models_see_face = any(results[d].detected for d in fk.DETECTORS if d in results)
        if show_boxes and box_s is not None and models_see_face:
            draw_face(view, box_s, text, color, VID_X + ox, VID_Y + oy, vw, vh)

        speed = f"video {fps:.0f} fps  -  models {runner.per_second():.0f} / s"
        fk.draw_model_panel(view, results, truth=args.me, title=title, fps=fps, px=M, py=M, pw=LEFT_W,
                            fps_text=f"{fps:.0f} FPS", min_height=panel_h, background=False)
        ctrl_y = M + panel_h + 12
        draw_controls(view, ctrl_y, [("F", "Detector fallback", fallback), ("L", "Blink liveness", use_liveness),
                                     ("T", "Smoothing", smoothing), ("B", "Face box", show_boxes),
                                     ("S", "Snapshot", None), ("Q", "Quit", None)], live_state, use_liveness)
        draw_decision(view, text, color, filter_text, speed)

        view[M:CANVAS_H - M, RIGHT_X:RIGHT_X + RIGHT_W] = panel.draw(active)
        hy = M + panel.hint_y
        fk.ui_text(view, "NOW SHOWING", (RIGHT_X + 16, hy), 0.38, fk.UI_MUTED, 1)
        name = filter_text or FILTER_LABELS[active]
        fk.ui_text(view, name if fk.ui_text_width(name, 0.62, 1, fk.FONT_HEAD) < RIGHT_W - 32 else FILTER_LABELS[active],
                   (RIGHT_X + 16, hy + 28), 0.62, fk.UI_TEXT, 1, fk.FONT_HEAD)
        for i, line in enumerate(wrap(HINTS.get(active, ""), 0.45, RIGHT_W - 32)[:4]):
            fk.ui_text(view, line, (RIGHT_X + 16, hy + 54 + 22 * i), 0.45, fk.UI_MUTED)

        shown = view if scale == 1.0 else cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(win, shown)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("n"), ord("p"), ord("0")):
            i = FILTER_ORDER.index(ui["filter"])
            i = 0 if key == ord("0") else (i + (1 if key == ord("n") else -1)) % len(FILTER_ORDER)
            ui["filter"], ui["changed"] = FILTER_ORDER[i], True
        if key == ord("t"):
            smoothing = not smoothing
        if key == ord("f"):
            fallback = not fallback
        if key == ord("l"):
            use_liveness = not use_liveness
        if key == ord("b"):
            show_boxes = not show_boxes
        if key == ord("s"):
            snap_dir.mkdir(parents=True, exist_ok=True)
            tag = "" if active == "none" else f" {FILTER_LABELS[active]}"
            path = snap_dir / f"snapshot {time.strftime('%Y-%m-%d %H-%M-%S')}{tag}.jpg"
            cv2.imwrite(str(path), view)
            print(f"saved {path}")
    runner.stop()
    grabber.release()
    cv2.destroyAllWindows()
    if worker:
        try:
            frames_q.get_nowait()
        except queue.Empty:
            pass
        frames_q.put(None)
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()


if __name__ == "__main__":
    main()
