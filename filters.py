"""
Snapchat / TikTok-style face filters, drawn with OpenCV from the face's 5 landmarks
(eyes, nose tip, mouth corners from YuNet). No image files needed.

Each filter is applied to the camera frame BEFORE the face models see it, so we can test
whether recognition still works with the filter on.

    import filters
    geom = filters.FaceGeom.from_face(yunet_face)     # or None if no face
    out = filters.apply("sunglasses", frame, geom)
"""
from __future__ import annotations

import math
from functools import partial

import cv2
import numpy as np


# --------------------------------------------------------------------------- face coordinates
class FaceGeom:
    """Face-aligned coordinate system. Unit = distance between the eyes (d).
    Origin = midpoint of the eyes, x to the image right along the eye line, y down the face.
    Typical points: eyes (+-0.5, 0), nose tip (0, 0.75), mouth (0, 1.25), chin (0, 2.0),
    top of forehead (0, -1.3), cheek edge (+-1.0, ...)."""

    def __init__(self, center, d, angle, box, vscale=1.0, lean=0.0):
        self.c = np.asarray(center, dtype=np.float32)
        self.d = float(d)
        self.angle = float(angle)  # degrees, eye line vs horizontal
        a = math.radians(angle)
        self.ux = np.array([math.cos(a), math.sin(a)], np.float32)
        self.uy = np.array([-math.sin(a), math.cos(a)], np.float32)
        self.box = box
        # When the head is turned, the nose and mouth are not straight below the eyes.
        # vscale stretches the lower face so the mouth lands on the real mouth; lean shifts it sideways.
        self.vscale = float(vscale)
        self.lean = float(lean)

    @classmethod
    def from_face(cls, face):
        if face is None or face.landmarks is None:
            return None
        lm = np.asarray(face.landmarks, np.float32)
        e1, e2 = lm[0], lm[1]
        if e1[0] > e2[0]:
            e1, e2 = e2, e1
        v = e2 - e1
        d = float(np.linalg.norm(v))
        if d < 4:
            return None
        g = cls((e1 + e2) / 2, d, math.degrees(math.atan2(v[1], v[0])), face.box)
        mouth = (lm[3] + lm[4]) / 2 - g.c
        mb = float(mouth @ g.uy) / d  # how far down the mouth really is (in eye distances)
        ma = float(mouth @ g.ux) / d  # how far sideways
        if mb > 0.3:
            g.vscale = float(np.clip(mb / 1.25, 0.6, 1.5))
            g.lean = float(np.clip(ma / mb, -0.8, 0.8))
        return g

    def blend(self, other, k=0.5):
        """Exponential smoothing so drawn filters don't jitter."""
        if other is None:
            return self
        da = (self.angle - other.angle + 180) % 360 - 180
        return FaceGeom(other.c + k * (self.c - other.c), other.d + k * (self.d - other.d),
                        other.angle + k * da, self.box, other.vscale + k * (self.vscale - other.vscale),
                        other.lean + k * (self.lean - other.lean))

    def p(self, a, b):
        if b > 0:  # lower face follows the real nose / mouth
            b = b * self.vscale
            a = a + self.lean * b
        q = self.c + (a * self.ux + b * self.uy) * self.d
        return int(round(q[0])), int(round(q[1]))

    def poly(self, pts):
        return np.array([self.p(a, b) for a, b in pts], np.int32)

    def ellipse(self, img, a, b, ra, rb, color, rot=0.0, thick=-1):
        cv2.ellipse(img, self.p(a, b), (max(1, int(ra * self.d)), max(1, int(rb * self.d))),
                    self.angle + rot, 0, 360, color, thick, cv2.LINE_AA)

    def face_rect(self, img_shape, pad=0.0):
        h, w = img_shape[:2]
        pts = self.poly([(-1.2 - pad, -1.4 - pad), (1.2 + pad, -1.4 - pad), (1.2 + pad, 2.2 + pad),
                         (-1.2 - pad, 2.2 + pad)])
        x1, y1 = np.clip(pts.min(0), 0, [w - 1, h - 1])
        x2, y2 = np.clip(pts.max(0), 0, [w - 1, h - 1])
        return int(x1), int(y1), int(x2), int(y2)


def _overlay(img, draw_fn, alpha=1.0):
    layer = img.copy()
    draw_fn(layer)
    if alpha >= 1.0:
        return layer
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


# --------------------------------------------------------------------------- AR filters (need a face)
def sunglasses(img, g):
    def draw(o):
        for s in (-1, 1):
            g.ellipse(o, 0.52 * s, 0.02, 0.43, 0.31, (25, 25, 25))
            g.ellipse(o, 0.52 * s, 0.02, 0.43, 0.31, (60, 60, 60), thick=max(2, int(g.d * 0.05)))
            g.ellipse(o, 0.40 * s, -0.10, 0.12, 0.05, (110, 110, 110), rot=-20)  # glare
            cv2.line(o, g.p(0.95 * s, -0.05), g.p(1.18 * s, -0.08), (40, 40, 40), max(2, int(g.d * 0.07)),
                     cv2.LINE_AA)
        cv2.line(o, g.p(-0.12, -0.04), g.p(0.12, -0.04), (40, 40, 40), max(2, int(g.d * 0.07)), cv2.LINE_AA)
    return _overlay(img, draw)


def face_mask(img, g):
    def draw(o):
        shape = [(-1.0, 0.45), (-0.45, 0.33), (0, 0.40), (0.45, 0.33), (1.0, 0.45), (0.95, 1.25),
                 (0.6, 1.9), (0, 2.1), (-0.6, 1.9), (-0.95, 1.25)]
        cv2.fillPoly(o, [g.poly(shape)], (235, 210, 170), cv2.LINE_AA)
        for b in (0.85, 1.25, 1.65):  # pleats
            cv2.line(o, g.p(-0.85, b), g.p(0.85, b), (205, 180, 140), max(1, int(g.d * 0.03)), cv2.LINE_AA)
        for s in (-1, 1):  # ear loops
            cv2.line(o, g.p(1.0 * s, 0.5), g.p(1.25 * s, 0.2), (240, 240, 240), max(1, int(g.d * 0.04)),
                     cv2.LINE_AA)
            cv2.line(o, g.p(0.95 * s, 1.3), g.p(1.25 * s, 0.9), (240, 240, 240), max(1, int(g.d * 0.04)),
                     cv2.LINE_AA)
    return _overlay(img, draw)


def cap(img, g):
    def draw(o):
        dome = [(-1.15 * math.cos(t), -0.62 - 1.2 * math.sin(t)) for t in np.linspace(0, math.pi, 30)]
        cv2.fillPoly(o, [g.poly(dome)], (45, 45, 200), cv2.LINE_AA)
        g.ellipse(o, 0, -0.6, 1.4, 0.24, (30, 30, 150))
        cv2.line(o, g.p(0, -0.65), g.p(0, -1.8), (30, 30, 160), max(1, int(g.d * 0.04)), cv2.LINE_AA)
        g.ellipse(o, 0, -1.82, 0.09, 0.07, (30, 30, 150))
    return _overlay(img, draw)


def beard(img, g):
    out = img.copy()
    mouth_mask = np.zeros(img.shape[:2], np.uint8)
    g.ellipse(mouth_mask, 0, 1.27, 0.36, 0.12, 255)

    def draw(o):
        jaw = [(-1.02, 0.55), (-0.98, 1.3), (-0.65, 1.95), (0, 2.2), (0.65, 1.95), (0.98, 1.3), (1.02, 0.55),
               (0.6, 0.85), (0.35, 1.05), (-0.35, 1.05), (-0.6, 0.85)]
        cv2.fillPoly(o, [g.poly(jaw)], (25, 45, 70), cv2.LINE_AA)
        stache = [(-0.55, 1.12), (-0.3, 0.98), (0, 1.03), (0.3, 0.98), (0.55, 1.12), (0.3, 1.1), (0, 1.13),
                  (-0.3, 1.1)]
        cv2.fillPoly(o, [g.poly(stache)], (20, 35, 55), cv2.LINE_AA)
    out = _overlay(out, draw, 0.92)
    out[mouth_mask > 0] = img[mouth_mask > 0]
    return out


def dog(img, g):
    def draw(o):
        for s in (-1, 1):
            g.ellipse(o, 0.95 * s, -1.35, 0.45, 0.75, (40, 75, 130), rot=25 * s)
            g.ellipse(o, 0.95 * s, -1.30, 0.25, 0.50, (150, 130, 230), rot=25 * s)
        g.ellipse(o, 0, 0.72, 0.32, 0.22, (20, 20, 20))
        g.ellipse(o, -0.08, 0.66, 0.08, 0.04, (120, 120, 120))
        g.ellipse(o, 0, 1.62, 0.2, 0.32, (150, 110, 245))
        cv2.line(o, g.p(0, 1.4), g.p(0, 1.8), (110, 80, 210), max(1, int(g.d * 0.03)), cv2.LINE_AA)
    return _overlay(img, draw)


def clown(img, g):
    out = _overlay(img, lambda o: [g.ellipse(o, 0.78 * s, 0.95, 0.28, 0.22, (60, 60, 230)) for s in (-1, 1)], 0.45)

    def draw(o):
        g.ellipse(o, 0, 0.72, 0.28, 0.28, (40, 40, 220))
        g.ellipse(o, -0.08, 0.63, 0.08, 0.06, (170, 170, 255))
        for s in (-1, 1):
            cv2.fillPoly(o, [g.poly([(0.5 * s, 0.2), (0.6 * s, 0.42), (0.5 * s, 0.64), (0.4 * s, 0.42)])],
                         (220, 120, 40), cv2.LINE_AA)
    return _overlay(out, draw)


def big_eyes(img, g, strength=0.45):
    out = img.copy()
    h, w = img.shape[:2]
    R = 0.6 * g.d
    for s in (-1, 1):
        cx, cy = g.p(0.5 * s, 0.0)
        x1, y1 = max(0, int(cx - R)), max(0, int(cy - R))
        x2, y2 = min(w, int(cx + R)), min(h, int(cy + R))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        ys, xs = np.mgrid[y1:y2, x1:x2].astype(np.float32)
        dx, dy = xs - cx, ys - cy
        r = np.sqrt(dx * dx + dy * dy) / R
        f = np.where(r < 1, 1 - strength * (1 - r * r), 1).astype(np.float32)
        out[y1:y2, x1:x2] = cv2.remap(img, cx + dx * f, cy + dy * f, cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT)
    return out


def beauty(img, g):
    x1, y1, x2, y2 = g.face_rect(img.shape, 0.1)
    out = img.copy()
    roi = out[y1:y2, x1:x2]
    if roi.size:
        smooth = cv2.bilateralFilter(roi, 15, 60, 15)
        smooth = cv2.convertScaleAbs(smooth, alpha=1.06, beta=12)
        mask = np.zeros(roi.shape[:2], np.float32)
        cv2.ellipse(mask, ((x2 - x1) // 2, (y2 - y1) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 1, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1, (x2 - x1) / 12))[..., None]
        out[y1:y2, x1:x2] = (smooth * mask + roi * (1 - mask)).astype(np.uint8)
    return out


def censor_bar(img, g):
    return _overlay(img, lambda o: cv2.fillPoly(o, [g.poly([(-1.15, -0.32), (1.15, -0.32), (1.15, 0.3),
                                                             (-1.15, 0.3)])], (0, 0, 0), cv2.LINE_AA))


def pixelate(img, g, grid=(10, 12)):
    x1, y1, x2, y2 = g.face_rect(img.shape, 0.1)
    out = img.copy()
    roi = out[y1:y2, x1:x2]
    if roi.size:
        small = cv2.resize(roi, grid, interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return out


def blur_face(img, g, strength=1.0):
    x1, y1, x2, y2 = g.face_rect(img.shape, 0.1)
    out = img.copy()
    roi = out[y1:y2, x1:x2]
    if roi.size:
        sigma = max(2, (x2 - x1) / 18) * strength
        k = min(1.0, 3.0 / sigma)
        if k >= 0.95:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (0, 0), sigma)
        else:  # same look, ~30-100x faster: blur a shrunk copy (sigma ~3) and scale it back up
            small = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigma * k)
            out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    return out


# --------------------------------------------------------------------------- whole-frame filters
def cartoon(img, g=None):
    small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for _ in range(2):
        small = cv2.bilateralFilter(small, 9, 40, 7)
    color = cv2.resize(small, (img.shape[1], img.shape[0]))
    color = (color // 32) * 32 + 16  # posterize
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 7)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)
    return cv2.bitwise_and(color.astype(np.uint8), color.astype(np.uint8), mask=edges)


SEPIA = np.array([[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]], np.float32)


def vintage(img, g=None):
    out = np.clip(cv2.transform(img.astype(np.float32), SEPIA), 0, 255).astype(np.uint8)
    h, w = out.shape[:2]
    k = cv2.getGaussianKernel(w, w / 1.8) @ cv2.getGaussianKernel(h, h / 1.8).T
    vign = (k.T / k.max())[..., None]
    return (out * (0.35 + 0.65 * vign)).astype(np.uint8)


_rng = np.random.default_rng(0)


def night(img, g=None):
    dark = cv2.convertScaleAbs(img, alpha=0.28, beta=0)
    noise = _rng.normal(0, 9, img.shape).astype(np.float32)
    out = np.clip(dark.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(out[..., 1] * 1.25, 0, 255)  # slight green, like a cheap low-light sensor
    return out


def glitch(img, g=None):
    out = img.copy()
    shift = max(4, img.shape[1] // 90)
    out[..., 2] = np.roll(img[..., 2], shift, axis=1)
    out[..., 0] = np.roll(img[..., 0], -shift, axis=1)
    h = img.shape[0]
    for y in _rng.integers(0, h - 12, 6):
        out[y:y + 10] = np.roll(out[y:y + 10], int(_rng.integers(-40, 40)), axis=1)
    return out


# --------------------------------------------------------------------------- registry
# key: (label, function, needs a face, kind)
FILTERS = {
    "none": ("No filter", None, False, ""),
    "sunglasses": ("Sunglasses", sunglasses, True, "covers eyes"),
    "mask": ("Face mask", face_mask, True, "covers nose + mouth"),
    "censor": ("Eye bar", censor_bar, True, "covers eyes"),
    "cap": ("Cap", cap, True, "covers forehead"),
    "beard": ("Beard", beard, True, "covers jaw"),
    "dog": ("Dog", dog, True, "AR stickers"),
    "clown": ("Clown", clown, True, "AR stickers"),
    "bigeyes": ("Big eyes", big_eyes, True, "warps face"),
    "beauty": ("Beauty", beauty, True, "smooths skin"),
    "pixelate": ("Pixelate", pixelate, True, "destroys detail"),
    "blur": ("Blur face", blur_face, True, "destroys detail"),
    "cartoon": ("Cartoon", cartoon, False, "changes texture"),
    "vintage": ("Vintage", vintage, False, "changes colour"),
    "night": ("Night", night, False, "dark + noise"),
    "glitch": ("Glitch", glitch, False, "shifts colours"),
}
ORDER = list(FILTERS)


def apply(name: str, img, geom: FaceGeom | None):
    label, fn, needs_face, _ = FILTERS[name]
    if fn is None or (needs_face and geom is None):
        return img
    return fn(img, geom)


# ---- privacy filters (Mohannad): stronger / weaker versions used by train_face_privacy.py
LEARNED_FILTER = "learned"
PRIVACY_ACTIONS = (
    "sunglasses", "mask", "censor", "pixelate", "blur",
    "pixelate_light", "pixelate_strong", "blur_light", "blur_strong", "mask_glasses",
)
PRIVACY_VARIANTS = {
    "pixelate_light": ("Light pixelation", partial(pixelate, grid=(18, 22))),
    "pixelate_strong": ("Strong pixelation", partial(pixelate, grid=(6, 8))),
    "blur_light": ("Light blur", partial(blur_face, strength=0.55)),
    "blur_strong": ("Strong blur", partial(blur_face, strength=1.7)),
    "mask_glasses": ("Mask + sunglasses", lambda img, geom: sunglasses(face_mask(img, geom), geom)),
}


def privacy_label(name):
    if name in PRIVACY_VARIANTS:
        return PRIVACY_VARIANTS[name][0]
    return FILTERS[name][0]


def apply_privacy(name, img, geom):
    """Like apply(), but also knows the privacy variants."""
    if name in PRIVACY_VARIANTS:
        return PRIVACY_VARIANTS[name][1](img, geom) if geom is not None else img
    return apply(name, img, geom)


# where each strength variant sits in the live filter bar (right after its standard version)
_AFTER = {"pixelate": ["pixelate_light", "pixelate_strong"], "blur": ["blur_light", "blur_strong"],
          "mask": ["mask_glasses"]}


def live_filter_labels(learned_available):
    """Every filter shown in the live view: all Snapchat-style filters, the privacy strengths,
    and "Learned privacy" when its model file exists. Keys -> button labels, in display order."""
    labels = {}
    for name in ORDER:
        labels[name] = privacy_label(name)
        for extra in _AFTER.get(name, []):
            labels[extra] = privacy_label(extra)
    if learned_available:
        labels[LEARNED_FILTER] = "Learned privacy"
    return labels
