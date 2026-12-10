"""
facekit - shared code for the EECE 490 "Counter AI Face Recognition" project.

Four face DETECTORS (does the system see a face at all?):
    haar    - OpenCV Viola-Jones Haar cascade (classic, 2001)
    yunet   - OpenCV YuNet CNN detector (2023)
    hog     - dlib HOG + linear SVM (used by the `face_recognition` library)
    mtcnn   - MTCNN cascaded CNN (used with FaceNet)

Three face RECOGNIZERS (is it the right person?):
    sface   - OpenCV SFace (ArcFace-style, MobileFaceNet backbone), detector = yunet
    dlib    - dlib ResNet-34 used by the popular `face_recognition` library (99.38% LFW), detector = hog
    facenet - FaceNet InceptionResnetV1 trained on VGGFace2 (facenet-pytorch), detector = mtcnn

Every recognizer produces a "match score" where HIGHER = MORE SIMILAR and a model
specific threshold decides "same person" vs "unknown".
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_DATA = ROOT / "data"
RESULTS_DIR = ROOT / "results"

YUNET_PATH = MODELS_DIR / "yunet face detector 2023mar.onnx"
SFACE_PATH = MODELS_DIR / "sface recognizer 2021dec.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
ROBUST_FACENET = MODELS_DIR / "facenet robust.pt"  # made by "robust facenet.py" (our fine-tuned FaceNet)

DETECTORS = ["haar", "yunet", "hog", "mtcnn"]
RECOGNIZERS = ["sface", "dlib", "facenet"]
RECOGNIZER_DETECTOR = {"sface": "yunet", "dlib": "hog", "facenet": "mtcnn"}

# Thresholds on the unified "match score" (higher = more similar).
#   sface  : cosine similarity, OpenCV recommended 0.363
#   dlib   : 1 - euclidean distance, library default distance 0.6  -> 0.40
#   facenet: cosine similarity, ~ euclidean 1.1 on unit vectors -> 0.40 (re-check with "lfw benchmark.py")
THRESHOLDS = {"sface": 0.363, "dlib": 0.40, "facenet": 0.40}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# UI colours (OpenCV uses BGR order) - same palette as the launcher app
UI_BG = (23, 17, 13)          # #0d1117
UI_PANEL = (34, 27, 22)       # #161b22
UI_BORDER = (64, 49, 42)      # #2a3140
UI_CHIP = (48, 34, 28)        # #1c2230
UI_TEXT = (243, 237, 230)     # #e6edf3
UI_MUTED = (158, 148, 139)    # #8b949e
UI_BLUE = (255, 140, 79)      # #4f8cff
UI_GREEN = (94, 197, 34)      # #22c55e
UI_AMBER = (34, 153, 210)     # #d29922
UI_RED = (75, 83, 229)        # #e5534b


def ensure_models() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for path, url in [(YUNET_PATH, YUNET_URL), (SFACE_PATH, SFACE_URL)]:
        if not path.exists() or path.stat().st_size < 10_000:
            print(f"Downloading {path.name} ...")
            urllib.request.urlretrieve(url, path)


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- data classes
@dataclass
class Face:
    box: tuple  # x1, y1, x2, y2 (ints, full image coordinates)
    score: float
    landmarks: np.ndarray | None = None  # 5x2: right eye, left eye, nose, right mouth, left mouth (image coords)
    raw: object = None  # detector specific row (YuNet needs it for alignment)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.box
        return max(0, x2 - x1) * max(0, y2 - y1)


@dataclass
class ModelResult:
    detected: bool = False
    n_faces: int = 0
    det_score: float = float("nan")
    box: tuple | None = None
    identity: str = "no face"
    score: float = float("nan")  # match score vs best gallery identity
    scores: dict = field(default_factory=dict)  # match score vs every gallery identity
    ms: float = 0.0
    via: str = ""  # recognizers: "yunet" when its own detector missed and it used YuNet's face instead


def scale_face(f: Face, k: float, shape) -> Face:
    """Map a face found in a resized image back to the original image (multiply coords by k)."""
    h, w = shape[:2]
    box = clip_box([v * k for v in f.box], w, h)
    lms = f.landmarks * k if f.landmarks is not None else None
    raw = f.raw
    if isinstance(raw, np.ndarray):
        raw = raw.copy()
        n = 14 if raw.shape[0] == 15 else raw.shape[0]  # YuNet row: 4 box + 10 landmark values, then score
        raw[:n] = raw[:n] * k
    return Face(box, f.score, lms, raw)


def largest(faces: list[Face]) -> Face | None:
    return max(faces, key=lambda f: f.area) if faces else None


def clip_box(box, w, h):
    x1, y1, x2, y2 = box
    return (int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2)))


# --------------------------------------------------------------------------- detectors
class HaarDetector:
    name = "haar"

    def __init__(self):
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self.cascade = cv2.CascadeClassifier(path)

    def detect(self, bgr) -> list[Face]:
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        min_side = max(24, int(min(gray.shape) * 0.08))
        rects, _, weights = self.cascade.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side), outputRejectLevels=True)
        faces = []
        for (x, y, w, h), wt in zip(rects, np.ravel(weights) if len(rects) else []):
            faces.append(Face((int(x), int(y), int(x + w), int(y + h)), float(wt)))
        return faces


class YuNetDetector:
    name = "yunet"

    def __init__(self, score_threshold=0.6):
        ensure_models()
        self.det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, bgr) -> list[Face]:
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, rows = self.det.detect(bgr)
        faces = []
        if rows is not None:
            for r in rows:
                x, y, bw, bh = r[:4]
                faces.append(Face(clip_box((x, y, x + bw, y + bh), w, h), float(r[14]),
                                  r[4:14].reshape(5, 2).copy(), r.copy()))
        return faces


class HogDetector:
    name = "hog"

    def __init__(self):
        import dlib
        self.det = dlib.get_frontal_face_detector()

    def detect(self, bgr) -> list[Face]:
        h, w = bgr.shape[:2]
        scale = 640.0 / w if w > 640 else 1.0
        small = cv2.resize(bgr, None, fx=scale, fy=scale) if scale != 1.0 else bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        upsample = 1 if max(small.shape[:2]) < 400 else 0
        dets, scores, _ = self.det.run(rgb, upsample, 0.0)
        faces = []
        for d, s in zip(dets, scores):
            box = (d.left() / scale, d.top() / scale, d.right() / scale, d.bottom() / scale)
            faces.append(Face(clip_box(box, w, h), float(s)))
        return faces


class MTCNNDetector:
    name = "mtcnn"

    def __init__(self, device=None):
        from facenet_pytorch import MTCNN
        self.device = device or get_device()
        self.mtcnn = MTCNN(keep_all=True, device=self.device, thresholds=[0.6, 0.7, 0.7])

    def detect(self, bgr) -> list[Face]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, lms = self.mtcnn.detect(rgb, landmarks=True)
        faces = []
        if boxes is not None:
            for b, p, lm in zip(boxes, probs, lms):
                # MTCNN landmark order: left eye, right eye, nose, mouth left, mouth right (image left/right)
                faces.append(Face(clip_box(b, w, h), float(p), np.asarray(lm, dtype=np.float32), np.asarray(b)))
        return faces


# --------------------------------------------------------------------------- recognizers
class SFaceRecognizer:
    name = "sface"

    def __init__(self):
        ensure_models()
        self.rec = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")

    def embed(self, bgr, face: Face) -> np.ndarray:
        aligned = self.rec.alignCrop(bgr, face.raw)
        f = self.rec.feature(aligned).flatten().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)

    @staticmethod
    def score(a, b) -> float:
        return float(np.dot(a, b))


class DlibRecognizer:
    name = "dlib"

    def __init__(self):
        import face_recognition
        self.fr = face_recognition

    def embed(self, bgr, face: Face) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x1, y1, x2, y2 = face.box
        enc = self.fr.face_encodings(rgb, known_face_locations=[(y1, x2, y2, x1)], num_jitters=1)
        return np.asarray(enc[0], dtype=np.float32)

    @staticmethod
    def score(a, b) -> float:
        return float(1.0 - np.linalg.norm(a - b))


def facenet_crop(x, box, image_size=160, margin=14):
    """Differentiable MTCNN-style crop. x: (1,3,H,W) float in [0,1]. Returns standardized (1,3,160,160)."""
    import torch.nn.functional as F
    H, W = x.shape[-2:]
    x1, y1, x2, y2 = [float(v) for v in box]
    mx = margin * (x2 - x1) / (image_size - margin)
    my = margin * (y2 - y1) / (image_size - margin)
    x1, y1 = int(max(x1 - mx / 2, 0)), int(max(y1 - my / 2, 0))
    x2, y2 = int(min(x2 + mx / 2, W)), int(min(y2 + my / 2, H))
    crop = x[:, :, y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)]
    crop = F.interpolate(crop, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True)
    return (crop * 255.0 - 127.5) / 128.0


def to_tensor(bgr, device):
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)


def to_bgr(x) -> np.ndarray:
    rgb = (x.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class FaceNetRecognizer:
    name = "facenet"

    def __init__(self, device=None, weights=None):
        import torch
        from facenet_pytorch import InceptionResnetV1
        self.torch = torch
        self.device = device or get_device()
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.threshold = None
        if weights:  # our fine-tuned weights (robust facenet.py)
            ck = torch.load(weights, map_location=self.device)
            self.model.load_state_dict(ck["state_dict"])
            self.threshold = ck.get("threshold")
        for p in self.model.parameters():
            p.requires_grad_(False)

    def embed_tensor(self, x, box):
        e = self.model(facenet_crop(x, box))
        return e / e.norm(dim=1, keepdim=True)

    def embed(self, bgr, face: Face) -> np.ndarray:
        with self.torch.no_grad():
            e = self.embed_tensor(to_tensor(bgr, self.device), face.box)
        return e[0].cpu().numpy().astype(np.float32)

    @staticmethod
    def score(a, b) -> float:
        return float(np.dot(a, b))


# --------------------------------------------------------------------------- the whole system
class FaceSystem:
    """Runs every detector + recognizer on a frame and compares against the enrolled gallery."""

    def __init__(self, data_dir=DEFAULT_DATA, detectors=DETECTORS, recognizers=RECOGNIZERS, verbose=True,
                 robust_facenet=False):
        self.data_dir = Path(data_dir)
        self.device = get_device()
        # robust_facenet: use our fine-tuned FaceNet weights (models/facenet robust.pt) instead of the original
        self.robust = bool(robust_facenet) and ROBUST_FACENET.exists()
        if robust_facenet and not self.robust:
            print("No fine-tuned FaceNet weights found - using the original FaceNet.")
        t = time.time()
        makers = {"haar": HaarDetector, "yunet": YuNetDetector, "hog": HogDetector,
                  "mtcnn": lambda: MTCNNDetector(self.device)}
        rmakers = {"sface": SFaceRecognizer, "dlib": DlibRecognizer,
                   "facenet": lambda: FaceNetRecognizer(self.device, ROBUST_FACENET if self.robust else None)}
        self.recognizer_names = list(recognizers)
        needed = set(detectors) | {RECOGNIZER_DETECTOR[r] for r in recognizers}
        self.detector_names = [d for d in DETECTORS if d in needed]
        self.detectors = {d: makers[d]() for d in self.detector_names}
        self.recognizers = {r: rmakers[r]() for r in recognizers}
        fn = self.recognizers.get("facenet")
        if fn is not None and fn.threshold is not None:  # the fine-tuned model has its own validated cutoff
            THRESHOLDS["facenet"] = round(float(fn.threshold), 3)
        self.templates: dict[str, dict[str, np.ndarray]] = {r: {} for r in recognizers}
        self.load_gallery(verbose)
        if verbose:
            print(f"FaceSystem ready in {time.time() - t:.1f}s on {self.device}. "
                  f"Enrolled: {self.people or 'nobody yet'}")

    # ---------------- gallery
    @property
    def people(self) -> list[str]:
        names = set()
        for r in self.templates.values():
            names |= set(r)
        return sorted(names)

    def load_gallery(self, verbose=True):
        root = self.data_dir / "enrolled"
        # the fine-tuned FaceNet gives different embeddings, so it keeps its own cache
        cache_path = self.data_dir / ("gallery cache robust.pkl" if self.robust else "gallery cache.pkl")
        cache = {}
        if cache_path.exists():
            try:
                cache = pickle.loads(cache_path.read_bytes())
            except Exception:
                cache = {}
        new_cache = {}
        per_person = {r: {} for r in self.recognizer_names}
        if root.exists():
            for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                for img_path in sorted(person_dir.iterdir()):
                    if img_path.suffix.lower() not in IMG_EXT:
                        continue
                    key = f"{img_path}|{img_path.stat().st_mtime_ns}"
                    if key in cache and set(cache[key]) >= set(self.recognizer_names):
                        embs = cache[key]
                    else:
                        img = cv2.imread(str(img_path))
                        embs = self.embed_all(img) if img is not None else {}
                    new_cache[key] = embs
                    for r, e in embs.items():
                        if r in per_person and e is not None:
                            per_person[r].setdefault(person_dir.name, []).append(e)
        for r, people in per_person.items():
            for name, embs in people.items():
                m = np.mean(np.stack(embs), axis=0)
                if r != "dlib":
                    m = m / (np.linalg.norm(m) + 1e-9)
                self.templates[r][name] = m.astype(np.float32)
        if root.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(pickle.dumps(new_cache))
        if verbose and root.exists():
            for r in self.recognizer_names:
                counts = {n: len(v) for n, v in per_person[r].items()}
                print(f"  gallery[{r}]: {counts}")

    def embed_all(self, bgr) -> dict:
        """Embedding of the largest face for each recognizer (None if its detector misses)."""
        out = {}
        dets = {d: self.detectors[d].detect(bgr) for d in self.detector_names}
        for r in self.recognizer_names:
            f = largest(dets[RECOGNIZER_DETECTOR[r]])
            out[r] = self.recognizers[r].embed(bgr, f) if f is not None else None
        return out

    # ---------------- inference
    def identify(self, rec_name, emb):
        rec = self.recognizers[rec_name]
        scores = {n: rec.score(emb, t) for n, t in self.templates[rec_name].items()}
        if not scores:
            return "not enrolled", float("nan"), scores
        best = max(scores, key=scores.get)
        s = scores[best]
        return (best if s >= THRESHOLDS[rec_name] else "unknown"), s, scores

    def analyze(self, bgr, detections: dict | None = None, models=None,
                detect_width: int | None = None) -> dict[str, ModelResult]:
        """Returns {model_name: ModelResult} for every detector and recognizer (or only `models`).

        detect_width: find faces in a copy shrunk to this width (much faster on 720p/1080p video);
        recognition still uses the full-resolution frame, so accuracy is kept.
        """
        results = {}
        detections = detections or {}
        rec_names = [r for r in self.recognizer_names if models is None or r in models]
        det_names = [d for d in self.detector_names
                     if models is None or d in models or d in {RECOGNIZER_DETECTOR[r] for r in rec_names}]
        scale, small = 1.0, bgr
        if detect_width and bgr.shape[1] > detect_width:
            scale = detect_width / bgr.shape[1]
            small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for d in det_names:
            t = time.perf_counter()
            if d in detections:
                faces = detections[d]
            else:
                faces = self.detectors[d].detect(small)
                if scale != 1.0:
                    faces = [scale_face(f, 1.0 / scale, bgr.shape) for f in faces]
            detections[d] = faces
            f = largest(faces)
            results[d] = ModelResult(detected=f is not None, n_faces=len(faces),
                                     det_score=f.score if f else float("nan"), box=f.box if f else None,
                                     identity="face" if f else "no face",
                                     ms=(time.perf_counter() - t) * 1000)
        for r in rec_names:
            t = time.perf_counter()
            det = results[RECOGNIZER_DETECTOR[r]]
            res = ModelResult(detected=det.detected, n_faces=det.n_faces, det_score=det.det_score, box=det.box)
            if det.detected:
                emb = self.recognizers[r].embed(bgr, largest(detections[RECOGNIZER_DETECTOR[r]]))
                res.identity, res.score, res.scores = self.identify(r, emb)
            res.ms = det.ms + (time.perf_counter() - t) * 1000
            results[r] = res
        results["_detections"] = detections
        return results


    def analyze_parallel(self, bgr, groups, detect_width: int | None = 640) -> dict[str, ModelResult]:
        """analyze() with each group of models in its own thread, e.g. the CPU models (haar, yunet,
        sface) next to the GPU models (mtcnn, facenet). OpenCV and PyTorch release Python's GIL,
        so the groups really run at the same time."""
        if not hasattr(self, "_pool"):
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=len(groups))
        out, dets = {}, {}
        for r in self._pool.map(lambda g: self.analyze(bgr, models=g, detect_width=detect_width), groups):
            dets.update(r.pop("_detections"))
            out.update(r)
        out["_detections"] = dets
        return out

    def apply_fallback(self, bgr, results: dict, source="yunet") -> dict:
        """IMPROVEMENT 1 - detector fallback.
        A recognizer can only identify a face its own detector found, and the detectors fail in
        different situations (hog misses turned heads, mtcnn misses covered faces...). When a
        recognizer's detector missed but `source` (YuNet, the most robust detector in our tests)
        found a face, the recognizer embeds YuNet's face instead. Marked with res.via = "yunet"."""
        src = largest(results.get("_detections", {}).get(source, []))
        if src is None:
            return results
        for r in self.recognizer_names:
            res = results.get(r)
            if res is None or res.detected or r == "sface":  # sface already uses yunet
                continue
            t = time.perf_counter()
            emb = self.recognizers[r].embed(bgr, src)
            res.detected, res.box, res.via = True, src.box, source
            res.identity, res.score, res.scores = self.identify(r, emb)
            res.ms += (time.perf_counter() - t) * 1000
        return results


class Smoother:
    """Stops the name flickering between "Jad" and "unknown" when a score sits near the cutoff.

    1. Averages each person's match score over the last `window` frames.
    2. Hysteresis: the name only switches ON when the average is `margin` above the cutoff and
       only switches OFF when it is `margin` below it; in between it keeps the previous answer.
    3. Says "no face" only when the face was missing in most of the recent frames.
    """

    def __init__(self, window=8, margin=0.04):
        from collections import deque
        self.window, self.margin = window, margin
        self.hist = {r: deque(maxlen=window) for r in RECOGNIZERS}
        self.label = {r: "no face" for r in RECOGNIZERS}

    def update(self, results: dict, models) -> dict[str, ModelResult]:
        out = {}
        for r in models:
            res = results.get(r)
            if res is None:
                continue
            if res.detected and not res.scores:  # nobody enrolled: nothing to smooth
                out[r] = res
                continue
            hist = self.hist[r]
            hist.append(res.scores if res.detected else None)
            seen = [h for h in hist if h is not None]
            sm = ModelResult(detected=res.detected, n_faces=res.n_faces, det_score=res.det_score,
                             box=res.box, ms=res.ms)
            if len(seen) * 2 < len(hist):
                self.label[r] = "no face"
                sm.identity = "no face"
            else:
                names = {n for h in seen for n in h}
                avg = {n: float(np.mean([h[n] for h in seen if n in h])) for n in names}
                best = max(avg, key=avg.get)
                s, t, prev = avg[best], THRESHOLDS[r], self.label[r]
                if s >= t + self.margin:
                    label = best
                elif s < t - self.margin:
                    label = "unknown"
                else:  # in the uncertain band: keep the previous answer
                    label = prev if prev in (best, "unknown") else "unknown"
                self.label[r] = label
                sm.identity, sm.score, sm.scores = label, s, avg
            out[r] = sm
        return out


class BlinkLiveness:
    """IMPROVEMENT 2 - liveness check against photos.
    A printed photo or a still picture on a phone never blinks. dlib's 68-point landmark model
    finds the eyelids; the Eye Aspect Ratio (EAR, Soukupova & Cech 2016) = eye height / eye width
    drops sharply when the eye closes. A blink = EAR falls below 70% of this person's normal
    open-eye EAR for 1-10 frames and then comes back. The face counts as LIVE for `live_seconds`
    after a blink. Limitation: a VIDEO of the person blinking would still pass."""

    def __init__(self, live_seconds=6.0, close_ratio=0.70, open_ratio=0.85):
        import dlib
        import face_recognition_models
        from collections import deque
        self.predictor = dlib.shape_predictor(face_recognition_models.pose_predictor_model_location())
        self.dlib = dlib
        self.live_seconds, self.close_ratio, self.open_ratio = live_seconds, close_ratio, open_ratio
        self.ears = deque(maxlen=90)  # recent EAR values, used to learn this person's open-eye level
        self.closed_frames = 0
        self.last_blink = -1e9
        self.last_seen = -1e9
        self.ear = float("nan")
        self.blinks = 0

    @staticmethod
    def _eye_ratio(p):
        a = np.linalg.norm(p[1] - p[5])
        b = np.linalg.norm(p[2] - p[4])
        c = np.linalg.norm(p[0] - p[3])
        return (a + b) / (2.0 * c + 1e-6)

    def eye_aspect_ratio(self, bgr, box) -> float:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = box
        shape = self.predictor(gray, self.dlib.rectangle(int(x1), int(y1), int(x2), int(y2)))
        pts = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], dtype=np.float32)
        return float((self._eye_ratio(pts[36:42]) + self._eye_ratio(pts[42:48])) / 2.0)

    def update(self, bgr, box, now=None) -> dict:
        now = time.perf_counter() if now is None else now
        if box is None:
            if now - self.last_seen > 1.5:  # face gone for a while: the next face must blink again
                self.ears.clear()
                self.closed_frames = 0
                self.last_blink = -1e9
            return self.state(now)
        self.last_seen = now
        self.ear = self.eye_aspect_ratio(bgr, box)
        open_level = float(np.percentile(self.ears, 80)) if len(self.ears) >= 10 else None
        if open_level is not None and self.ear < self.close_ratio * open_level:
            self.closed_frames += 1
        else:
            if (open_level is not None and 1 <= self.closed_frames <= 10
                    and self.ear > self.open_ratio * open_level):
                self.last_blink = now
                self.blinks += 1
            self.closed_frames = 0
            self.ears.append(self.ear)  # only open-eye frames teach the open level
        return self.state(now)

    def state(self, now=None) -> dict:
        now = time.perf_counter() if now is None else now
        return {"live": now - self.last_blink <= self.live_seconds, "ear": self.ear, "blinks": self.blinks,
                "calibrated": len(self.ears) >= 10}


def verdict(results: dict, liveness: dict | None = None) -> tuple[str, tuple]:
    """IMPROVEMENT 3 - one decision from all models.
    - Majority vote: a name is accepted when at least half of the recognizers that see a face
      agree on it and none of them names someone else.
    - Covered-face alert: if a face is there but at most 1 of the 4 detectors can see it (like
      the full mask or scarf + respirator tests), it is reported as a covered face to check
      instead of an ordinary "unknown person".
    - Liveness: a recognized name is only VERIFIED after a blink (if a liveness state is given).
    Returns (text, BGR colour)."""
    n_det = sum(1 for d in DETECTORS if d in results and results[d].detected)
    seeing = [results[r] for r in RECOGNIZERS if r in results and results[r].detected]
    names = [r.identity for r in seeing if r.identity not in ("unknown", "no face", "not enrolled")]
    if n_det == 0 and not seeing:
        return "No face", UI_MUTED
    if names:
        best = max(set(names), key=names.count)
        if len(set(names)) == 1 and names.count(best) * 2 >= len(seeing):
            agree = f"{names.count(best)}/{len(seeing)} models"
            if liveness is None:
                return f"{best}  -  {agree} agree", UI_GREEN
            if liveness["live"]:
                return f"{best}  -  verified live ({agree})", UI_GREEN
            return f"{best}?  -  not verified, blink to prove liveness", UI_AMBER
        if len(set(names)) > 1:
            return f"Conflict: models disagree {sorted(set(names))}", UI_RED
    if n_det <= 1:
        return "Face covered / hidden  -  check person", UI_RED
    return "Unknown person", UI_RED


class FrameGrabber:
    """Reads the camera in a background thread so the program never waits for the next frame."""

    def __init__(self, cap):
        import threading
        self.cap, self.frame, self.count, self.ok = cap, None, 0, True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            with self.cond:
                if not ok:
                    self.ok = False
                else:
                    self.frame, self.count = f, self.count + 1
                self.cond.notify_all()

    def read(self, last_count=0, timeout=2.0):
        """Newest frame that is newer than `last_count`: returns (ok, frame, count)."""
        with self.cond:
            self.cond.wait_for(lambda: self.count > last_count or not self.ok, timeout)
            return self.ok and self.frame is not None, self.frame, self.count

    def release(self):
        self.ok = False
        self.thread.join(timeout=2)
        self.cap.release()


def dlib_worker(data_dir, frames, out):
    """Runs dlib (hog + ResNet) in its own process for the live view: dlib holds Python's GIL
    while it computes, so a thread would freeze the other models."""
    import queue
    system = FaceSystem(data_dir, detectors=["hog", "yunet"], recognizers=["dlib"], verbose=False)
    out.put("ready")
    while True:
        item = frames.get()
        if item is None:
            return
        # items are (frame, fallback, generation); generation = the live view's filter counter,
        # sent back so answers computed under an old filter can be thrown away
        item = item if isinstance(item, tuple) else (item,)
        frame, fallback, generation = item + (False, 0)[len(item) - 1:]
        r = system.analyze(frame, models={"hog", "yunet", "dlib"}, detect_width=640)
        if fallback:
            system.apply_fallback(frame, r)
        try:
            out.put_nowait((generation, {k: r[k] for k in ("hog", "dlib")}))
        except queue.Full:
            pass


# --------------------------------------------------------------------------- drawing (HUD)
FONT_BODY = cv2.FONT_HERSHEY_SIMPLEX
FONT_HEAD = cv2.FONT_HERSHEY_DUPLEX
MODEL_LABEL = {"haar": "Haar cascade", "yunet": "YuNet", "hog": "dlib HOG", "mtcnn": "MTCNN",
               "sface": "SFace", "dlib": "dlib ResNet", "facenet": "FaceNet"}


def ui_text(img, s, org, scale=0.5, color=UI_TEXT, thick=1, font=FONT_BODY):
    cv2.putText(img, s, (int(org[0]), int(org[1])), font, scale, color, thick, cv2.LINE_AA)


def ui_text_width(s, scale=0.5, thick=1, font=FONT_BODY):
    return cv2.getTextSize(s, font, scale, thick)[0][0]


def ui_round_rect(img, x1, y1, x2, y2, color, radius=14, thickness=-1):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
        for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        for (cx, cy), a in [((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270), ((x2 - r, y2 - r), 0),
                            ((x1 + r, y2 - r), 90)]:
            cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)


def ui_panel(img, x1, y1, x2, y2, alpha=0.78, radius=16, color=UI_PANEL, border=UI_BORDER):
    """Semi-transparent rounded card."""
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    roi = img[y1:y2, x1:x2]
    overlay = roi.copy()
    ui_round_rect(overlay, 0, 0, x2 - x1 - 1, y2 - y1 - 1, color, radius)
    mask = np.zeros(roi.shape[:2], np.uint8)
    ui_round_rect(mask, 0, 0, x2 - x1 - 1, y2 - y1 - 1, 255, radius)
    blended = cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0)
    roi[mask > 0] = blended[mask > 0]
    if border is not None:
        ui_round_rect(img, x1, y1, x2 - 1, y2 - 1, border, radius, 1)


def ui_pill(img, x, y, label, on=True, color=UI_BLUE):
    """Small rounded tag; returns the x where the next pill can start."""
    w = ui_text_width(label, 0.42) + 18
    fill = color if on else UI_CHIP
    ui_round_rect(img, x, y, x + w, y + 22, fill, 11)
    ui_text(img, label, (x + 9, y + 15), 0.42, UI_BG if on else UI_MUTED, 1)
    return x + w + 6


def ui_corners(img, box, color, thick=3):
    """Corner-bracket face box."""
    x1, y1, x2, y2 = box
    L = max(14, int(min(x2 - x1, y2 - y1) * 0.22))
    for (px, py), (dx, dy) in [((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))]:
        cv2.line(img, (px, py), (px + dx * L, py), color, thick, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, thick, cv2.LINE_AA)


def ui_label_above(img, box, text, color):
    x1, y1, x2, _ = box
    w = ui_text_width(text, 0.6, 1, FONT_HEAD) + 20
    lx = int(np.clip(x1, 4, img.shape[1] - w - 4))
    ly = max(4, y1 - 36)
    ui_round_rect(img, lx, ly, lx + w, ly + 28, color, 8)
    ui_text(img, text, (lx + 10, ly + 20), 0.6, UI_BG, 1, FONT_HEAD)


def mirror_box(box, width):
    """The same box in a left-right flipped image."""
    x1, y1, x2, y2 = box
    return width - 1 - x2, y1, width - 1 - x1, y2


def draw_results(frame, results, truth: str | None = None, title: str = "Live view", show_boxes=True,
                 fps: float | None = None, face_label: tuple | None = None, *, mirror=False):
    """Side panel with every model's state + a corner-bracket box around the face.
    face_label: (text, BGR colour) shown above the face, e.g. the verdict.
    mirror: flip the picture left-right like a mirror (the models still see the unflipped frame)."""
    out = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = out.shape[:2]

    # ---- face box (YuNet's box, else any recognizer's)
    if show_boxes:
        box = None
        for m in ["yunet", "facenet", "sface", "dlib", "mtcnn", "hog", "haar"]:
            if m in results and results[m].box:
                box = results[m].box
                break
        if box:
            if mirror:
                box = mirror_box(box, w)
            color = face_label[1] if face_label else UI_BLUE
            ui_corners(out, box, color)
            if face_label:
                short = face_label[0].split("  -  ")[0]
                ui_label_above(out, box, short, color)

    draw_model_panel(out, results, truth, title, fps)
    return out


def model_panel_height(results) -> int:
    n_det = sum(1 for d in DETECTORS if d in results)
    n_rec = sum(1 for r in RECOGNIZERS if r in results)
    return 74 + 26 + 28 * n_det + 26 + 50 * n_rec + 8


def draw_model_panel(out, results, truth=None, title="Live view", fps=None, px=16, py=16, pw=372,
                     fps_text=None, min_height=0, background=True):
    """The card listing every detector (face found?) and recognizer (name + score bar with the cutoff).
    background=False skips drawing the card itself (when it is already on a cached background)."""
    rows_rec = [r for r in RECOGNIZERS if r in results]
    rows_det = [d for d in DETECTORS if d in results]
    ph = max(min_height, model_panel_height(results))
    if background:
        ui_panel(out, px, py, px + pw, py + ph)
    x = px + 18
    y = py + 30
    ui_text(out, "COUNTER AI  -  FACE LAB", (x, y - 6), 0.42, UI_BLUE, 1, FONT_HEAD)
    ui_text(out, title, (x, y + 22), 0.75 if ui_text_width(title, 0.75, 1, FONT_HEAD) < pw - 130 else 0.6,
            UI_TEXT, 1, FONT_HEAD)
    if fps is not None:
        label = fps_text or f"{fps:4.1f} FPS"
        ui_pill(out, px + pw - 18 - ui_text_width(label, 0.42) - 18, y + 6, label, True,
                UI_GREEN if fps >= 15 else UI_AMBER)
    y += 48

    ui_text(out, "DETECTORS  -  is there a face?", (x, y + 4), 0.4, UI_MUTED, 1)
    y += 22
    for d in rows_det:
        res = results[d]
        cv2.circle(out, (x + 5, y), 5, UI_GREEN if res.detected else UI_RED, -1, cv2.LINE_AA)
        ui_text(out, MODEL_LABEL[d], (x + 18, y + 5), 0.5, UI_TEXT)
        state = f"face  {res.det_score:.2f}" if res.detected else "no face"
        ui_text(out, state, (x + 170, y + 5), 0.48, UI_TEXT if res.detected else UI_RED)
        ms = f"{res.ms:.0f} ms"
        ui_text(out, ms, (px + pw - 18 - ui_text_width(ms, 0.4), y + 5), 0.4, UI_MUTED)
        y += 28

    y += 4
    ui_text(out, "RECOGNIZERS  -  who is it?", (x, y + 4), 0.4, UI_MUTED, 1)
    y += 24
    bar_w = pw - 36 - 52
    for r in rows_rec:
        res = results[r]
        named = res.identity not in ("no face", "unknown", "not enrolled")
        ok = (res.identity == truth) if truth else named
        color = UI_GREEN if ok else (UI_AMBER if named else UI_RED)
        cv2.circle(out, (x + 5, y), 5, color, -1, cv2.LINE_AA)
        ui_text(out, MODEL_LABEL[r], (x + 18, y + 5), 0.5, UI_TEXT)
        if res.via:
            ui_pill(out, x + 18 + ui_text_width(MODEL_LABEL[r], 0.5) + 8, y - 10, f"via {res.via}", True, UI_AMBER)
        ident = res.identity
        ui_text(out, ident, (px + pw - 18 - ui_text_width(ident, 0.55, 1, FONT_HEAD), y + 6), 0.55, color, 1,
                FONT_HEAD)
        # score bar with the model's cutoff marked
        by = y + 16
        cv2.rectangle(out, (x, by), (x + bar_w, by + 6), UI_CHIP, -1)
        if res.detected and not np.isnan(res.score):
            fill = int(np.clip(res.score, 0, 1) * bar_w)
            cv2.rectangle(out, (x, by), (x + fill, by + 6), color, -1)
            ui_text(out, f"{res.score:.2f}", (x + bar_w + 10, by + 7), 0.42, UI_TEXT)
        else:
            ui_text(out, "--", (x + bar_w + 10, by + 7), 0.42, UI_MUTED)
        tx = x + int(THRESHOLDS[r] * bar_w)
        cv2.line(out, (tx, by - 3), (tx, by + 9), UI_TEXT, 2, cv2.LINE_AA)
        y += 50
    return out


def draw_verdict(frame, text, color, pills=(), info=""):
    """Floating card at the bottom with the system's decision.
    pills: [(label, on)] toggle states shown under it; info: small grey text on the right."""
    h, w = frame.shape[:2]
    cw = min(w - 32, 920)
    x1, y2 = (w - cw) // 2, h - 16
    y1 = y2 - 84
    ui_panel(frame, x1, y1, x1 + cw, y2, alpha=0.85)
    ui_round_rect(frame, x1 + 10, y1 + 12, x1 + 16, y2 - 12, color, 3)
    ui_text(frame, "SYSTEM DECISION", (x1 + 30, y1 + 22), 0.4, UI_MUTED, 1)
    scale = 0.85 if ui_text_width(text, 0.85, 1, FONT_HEAD) < cw - 60 else 0.65
    ui_text(frame, text, (x1 + 30, y1 + 50), scale, color, 1, FONT_HEAD)
    px = x1 + 30
    for label, on in pills:
        px = ui_pill(frame, px, y1 + 58, label, on, UI_BLUE)
    if info:
        ui_text(frame, info, (x1 + cw - 18 - ui_text_width(info, 0.42), y1 + 73), 0.42, UI_MUTED)
    return frame


DEFAULT_CAMERA = "BRIO"


CAMERA_BACKEND = {  # Windows: DirectShow capture by index is broken in this OpenCV build
    "darwin": cv2.CAP_AVFOUNDATION,
    "win32": cv2.CAP_MSMF,
}.get(sys.platform, cv2.CAP_ANY)


def list_cameras() -> list[tuple[int, str]]:
    """(OpenCV index, camera name) for the Media Foundation backend."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        return [(c.index, c.name) for c in enumerate_cameras(CAMERA_BACKEND)]
    except Exception:
        return []


def resolve_camera(camera) -> int:
    """Accepts an index ("2") or part of a camera name ("BRIO")."""
    if isinstance(camera, int) or str(camera).isdigit():
        return int(camera)
    cams = list_cameras()
    for i, n in cams:
        if str(camera).lower() in n.lower():
            print(f"Using camera {i}: {n}")
            return i
    if camera == DEFAULT_CAMERA:  # no BRIO on this computer (e.g. a laptop): use its first camera
        if cams:
            print(f"No BRIO found - using camera {cams[0][0]}: {cams[0][1]}  (all cameras: {cams})")
            return cams[0][0]
        print("Could not list cameras - trying camera 0")
        return 0
    raise SystemExit(f"No camera matching '{camera}'. Available: {cams}")


def open_camera(camera=DEFAULT_CAMERA, width=1280, height=720):
    index = resolve_camera(camera)
    cap = cv2.VideoCapture(index, CAMERA_BACKEND)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Cameras on this computer: {list_cameras()}. "
                         f"Pick one with --camera <number or part of its name>.")
    return cap


def resize_max(img, max_w=960):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    s = max_w / w
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def list_images(folder: Path):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT) if folder.exists() else []
