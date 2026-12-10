"""Train and evaluate a filter selector for the local Face Lab recognizers."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn

import facekit as fk
import filters
from lfw_benchmark import PHOTOS_PER_SPLIT, SEED, split_archive

LEGACY_ACTIONS = ("sunglasses", "mask", "censor", "pixelate", "blur")
ACTIONS = filters.PRIVACY_ACTIONS
CHANGE_WEIGHT = 2.0
MISSED_FACE_COST = 0.75
ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "face_privacy.pt"
REPORT = ROOT / "results" / "face_privacy.json"


def features(frame, face):
    """Measure face size, pose, lighting and texture without using identity embeddings."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = face.box
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (48, 48))
    left, right, nose = face.landmarks[:3]
    eye_span = max(float(np.linalg.norm(right - left)), 1.0)
    mid = (left + right) / 2
    return [face.score, (x2 - x1) / width, (y2 - y1) / height,
            (right[1] - left[1]) / eye_span, (nose[0] - mid[0]) / eye_span,
            (nose[1] - mid[1]) / eye_span, crop.mean() / 255, crop.std() / 255,
            np.log1p(cv2.Laplacian(crop, cv2.CV_32F).var())]


def classifier(output_size):
    return nn.Sequential(nn.Linear(9, 24), nn.ReLU(), nn.Linear(24, output_size))


def find_face(detector, frame):
    return fk.largest(detector.detect(frame))


def read_photo(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Could not read {path}")
    return frame


def candidates(frame, face, actions=ACTIONS):
    geom = filters.FaceGeom.from_face(face)
    variants = [filters.apply_privacy(action, frame, geom) for action in actions]
    x1, y1, x2, y2 = face.box
    original = frame[y1:y2, x1:x2].astype(np.float32)
    changes = [np.abs(original - variant[y1:y2, x1:x2]).mean() / 255 for variant in variants]
    return variants, changes


def evaluate(system, frame, identity, detections=None):
    results = system.analyze(frame, detections=detections)
    system.apply_fallback(frame, results)
    names = [results[model].identity for model in fk.RECOGNIZERS]
    matched = [name == identity for name in names]
    assigned = any(name not in ("unknown", "no face", "not enrolled") for name in names)
    detected = any(results[detector].detected for detector in fk.DETECTORS)
    return matched, detected, assigned


def collect(gallery, split, groups):
    system = fk.FaceSystem(gallery, verbose=False)
    full_templates = system.templates
    rows = []
    for evaluation_split in groups:
        system.templates = {model: {name: template for name, template in entries.items()
                                    if name in evaluation_split}
                            for model, entries in full_templates.items()}
        for identity in sorted(evaluation_split):
            if not all(identity in system.templates[model] for model in fk.RECOGNIZERS):
                continue
            for name in split[identity]["probes"]:
                frame = read_photo(gallery / "probes" / identity / name)
                faces = system.detectors["yunet"].detect(frame)
                face = fk.largest(faces)
                if filters.FaceGeom.from_face(face) is None:
                    continue
                clean = evaluate(system, frame, identity, {"yunet": faces})
                if not any(clean[0]):
                    continue
                variants, changes = candidates(frame, face)
                outcomes = [evaluate(system, variant, identity) for variant in variants]
                labels = [(*matches, found, assigned) for matches, found, assigned in outcomes]
                rows.append((identity, features(frame, face), labels, changes,
                             (*clean[0], clean[1], clean[2])))
            print(f"Scored {identity}", flush=True)
    return rows


def arrays(rows):
    return tuple(torch.tensor(np.asarray(values), dtype=torch.float32)
                 for values in zip(*(row[1:] for row in rows)))


def objective(matches, detected, changes):
    return matches.amax(dim=-1) + MISSED_FACE_COST * (1 - detected) + CHANGE_WEIGHT * changes


def privacy_cost(labels, changes, weights):
    miss, distortion = weights
    return labels[..., -1] + miss * (1 - labels[..., -2]) + distortion * changes


def metrics(labels, changes, weights):
    matches, detected, assigned = labels[..., :-2], labels[..., -2], labels[..., -1]
    any_match = matches.amax(dim=-1)
    return {
        "genuine_matches_by_recognizer": dict(zip(fk.RECOGNIZERS, matches.sum(0).int().tolist())),
        "any_genuine_match": int(any_match.sum()),
        "face_detected": int(detected.sum()),
        "face_detected_no_identity": int((detected * (1 - assigned)).sum()),
        "no_face_detected": int((1 - detected).sum()),
        "only_wrong_identity": int((assigned * (1 - any_match)).sum()),
        "mean_face_pixel_change": float(changes.mean()),
        "mean_objective": float(privacy_cost(labels, changes, weights).mean()),
    }


def train(archive, people):
    if (ROOT / ".runtime" / "torch").is_dir():  # Mac setup keeps FaceNet weights here
        os.environ.setdefault("TORCH_HOME", str(ROOT / ".runtime" / "torch"))
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    with TemporaryDirectory(prefix="face-privacy-") as directory:
        gallery = Path(directory) / "gallery"
        split = split_archive(archive, gallery, people, exclude_prior_privacy_runs=True)
        test_count = max(2, people // 4)
        shuffled = np.random.default_rng(SEED).permutation(list(split))
        held_out = set(shuffled[:test_count])
        validation = set(shuffled[test_count:2*test_count])
        training = set(split) - held_out - validation
        rows = collect(gallery, split, (training, validation, held_out))
    train_rows = [row for row in rows if row[0] in training]
    test_rows = [row for row in rows if row[0] in held_out]
    if not train_rows or not test_rows:
        raise ValueError("Both splits need at least one clean recognized probe")
    x, labels, train_change, _ = arrays(train_rows)
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    x = (x - center) / scale
    targets = labels
    outputs = targets.shape[-1]
    model = classifier(len(ACTIONS) * outputs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(120):
        optimizer.zero_grad()
        loss = loss_fn(model(x).reshape_as(targets), targets)
        loss.backward()
        optimizer.step()

    test_x, test_labels, changes, clean = arrays(test_rows)
    with torch.inference_mode():
        val_x, val_labels, val_changes, _ = arrays([row for row in rows if row[0] in validation])
        def predict(inputs):
            return model((inputs - center) / scale).reshape(-1, len(ACTIONS), outputs).sigmoid()
        estimates = predict(val_x)
        def validation_rank(weights):
            choices = privacy_cost(estimates, val_changes, weights).argmin(1)
            stats = metrics(val_labels[torch.arange(len(val_x)), choices],
                            val_changes[torch.arange(len(val_x)), choices], weights)
            return (-stats["face_detected_no_identity"], stats["any_genuine_match"],
                    stats["mean_face_pixel_change"])
        weights = min(((miss, change) for miss in (0.5, 1., 2.) for change in (0., 1., 2.)),
                      key=validation_rank)
        columns = privacy_cost(predict(test_x), changes, weights).argmin(1)
        fixed = privacy_cost(labels, train_change, weights).mean(0).argmin().item()
        outcomes = {action: metrics(test_labels[:, i], changes[:, i], weights)
                    for i, action in enumerate(ACTIONS)}
        indices = torch.arange(len(test_rows))
        outcomes["adaptive"] = metrics(test_labels[indices, columns], changes[indices, columns], weights)
        outcomes["clean"] = metrics(clean, torch.zeros(len(test_rows)), weights)
    CHECKPOINT.parent.mkdir(exist_ok=True)
    staged = CHECKPOINT.with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "center": center, "scale": scale,
                "actions": list(ACTIONS), "outputs": outputs, "cost_weights": weights}, staged)
    staged.replace(CHECKPOINT)
    report = {
        "seed": SEED,
        "thresholds": fk.THRESHOLDS,
        "change_weight": weights[1],
        "missed_face_cost": weights[0],
        "train_identities": sorted(training),
        "validation_identities": sorted(validation),
        "eligible_validation_probes": len(val_x),
        "test_identities": sorted(held_out),
        "eligible_train_probes": len(train_rows),
        "total_train_probes": len(training) * PHOTOS_PER_SPLIT,
        "eligible_test_probes": len(test_rows),
        "total_test_probes": test_count * PHOTOS_PER_SPLIT,
        "best_fixed_on_training": ACTIONS[fixed],
        "final_training_loss": float(loss.detach()),
        "results": outcomes,
        "adaptive_selection_counts": dict(zip(ACTIONS, torch.bincount(
            columns, minlength=len(ACTIONS)).tolist())),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {CHECKPOINT} and {REPORT}")


def load_selector():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    actions = checkpoint.get("actions", LEGACY_ACTIONS)
    outputs = checkpoint.get("outputs", 1)
    model = classifier(len(actions) * outputs).eval()
    model.load_state_dict(checkpoint["weights"])
    return model, checkpoint["center"], checkpoint["scale"], actions, outputs, checkpoint.get("cost_weights")


@torch.inference_mode()
def select_filter(frame, face, selector):
    model, center, scale, actions, outputs, weights = selector
    variants, changes = candidates(frame, face, actions)
    measurements = torch.tensor(features(frame, face), dtype=torch.float32)
    predicted = model((measurements - center) / scale).reshape(len(actions), outputs).sigmoid()
    changes = torch.tensor(changes)
    if outputs == 1:
        costs = predicted[:, 0] + 8.0 * changes
    elif weights is not None:
        costs = privacy_cost(predicted, changes, weights)
    else:
        costs = objective(predicted[:, :-1], predicted[:, -1], changes)
    choice = costs.argmin().item()
    return variants[choice], filters.privacy_label(actions[choice])


def apply(input_path, output_path):
    frame = read_photo(input_path)
    face = find_face(fk.YuNetDetector(), frame)
    if face is None:
        raise ValueError("No face detected. No output was written.")
    if filters.FaceGeom.from_face(face) is None:
        raise ValueError("Face landmarks are too small to place a filter. No output was written.")
    filtered, label = select_filter(frame, face, load_selector())
    if not cv2.imwrite(str(output_path), filtered):
        raise OSError(f"Could not write {output_path}")
    print(f"Applied {label} to the largest detected face")


def live(camera):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    detector = fk.YuNetDetector()
    selector = load_selector()
    capture = fk.open_camera(camera, width=640, height=480)
    window = "Face Privacy | Q or Esc to quit"
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("The camera opened but stopped delivering frames.")
            frame = fk.resize_max(frame, 640)
            face = find_face(detector, frame)
            filtered, label = frame, "Waiting for a clear face"
            if filters.FaceGeom.from_face(face) is not None:
                filtered, label = select_filter(frame, face, selector)
            panels = []
            for panel, title in ((frame, "Original"), (filtered, label)):
                panel = cv2.copyMakeBorder(cv2.flip(panel, 1), 37, 0, 0, 0,
                                           cv2.BORDER_CONSTANT, value=(24, 24, 24))
                cv2.putText(panel, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(panel)
            cv2.imshow(window, np.hstack(panels))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("archive", type=Path)
    training.add_argument("--people", type=int, default=48)
    demo = commands.add_parser("apply")
    demo.add_argument("input", type=Path)
    demo.add_argument("output", type=Path)
    webcam = commands.add_parser("live")
    webcam.add_argument("--camera", default=fk.DEFAULT_CAMERA)
    args = parser.parse_args()
    if args.command == "train":
        if args.people < 6:
            parser.error("--people must be at least 6")
        train(args.archive, args.people)
    elif args.command == "live":
        live(args.camera)
    else:
        if args.input.resolve() == args.output.resolve():
            parser.error("Choose a separate output path to preserve the original")
        apply(args.input, args.output)


if __name__ == "__main__":
    main()
