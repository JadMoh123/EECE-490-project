"""Compare three privacy modes on identical webcam frames."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

import facekit as fk
import filters
import train_face_privacy as privacy


def camera_samples(camera):
    cap = fk.open_camera(camera)
    try:
        for condition in ("Normal light", "Dimmer light", "Move farther away", "Turn head slowly"):
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera stopped")
                preview = cv2.flip(fk.resize_max(frame, 800), 1)
                cv2.putText(preview, condition + " - SPACE to sample, Q to finish", (8, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.imshow("Webcam comparison", preview)
                key = cv2.waitKey(15) & 255
                if key in (27, ord("q")):
                    return
                if key == 32:
                    break
            for i in range(24):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera stopped")
                if i % 3 == 0:
                    yield condition, frame
    finally:
        cap.release()
        cv2.destroyAllWindows()


def saved_samples(folder, name):
    with (folder / "results.csv").open() as source:
        for row in csv.DictReader(source):
            if row["participant"] == name:
                yield row["condition"], privacy.read_photo(folder / row["photo"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--camera", default=fk.DEFAULT_CAMERA)
    args = parser.parse_args()
    if (privacy.ROOT / ".runtime/torch").is_dir():  # Mac setup keeps FaceNet weights here
        os.environ.setdefault("TORCH_HOME", str(privacy.ROOT / ".runtime/torch"))
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    system = fk.FaceSystem(fk.DEFAULT_DATA)
    if args.name not in system.people:
        parser.error("Choose an enrolled participant")
    selector = privacy.load_selector()
    samples = saved_samples(args.captures, args.name) if args.captures else camera_samples(args.camera)
    source = "captures" if args.captures else "live"
    base = privacy.ROOT / "results" / ("webcam_comparison_" + source)
    rows = []
    writer = None
    try:
        for condition, frame in samples:
            face = privacy.find_face(system.detectors["yunet"], frame)
            geom = filters.FaceGeom.from_face(face)
            learned, chosen = privacy.select_filter(frame, face, selector) if geom else (frame, "No placement")
            panels = []
            record = {"condition": condition, "chosen": chosen}
            for label, variant in (("Original", frame), ("Pixelate", filters.apply("pixelate", frame, geom)),
                                   ("Learned", learned)):
                matches, detected, assigned = privacy.evaluate(system, variant, args.name)
                outcome = ("Correct match" if any(matches) else "Wrong name" if assigned else
                           "Detected, unnamed" if detected else "No detection")
                record[label] = outcome
                panel = cv2.resize(variant, (400, round(400 * frame.shape[0] / frame.shape[1])))
                panel = cv2.flip(panel, 1)
                panel = cv2.copyMakeBorder(panel, 62, 0, 0, 0, cv2.BORDER_CONSTANT)
                for y, title in ((23, label + (" / " + chosen if label == "Learned" else "")), (50, outcome)):
                    cv2.putText(panel, title, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .57, (255,255,255), 1, cv2.LINE_AA)
                panels.append(panel)
            view = np.hstack(panels)
            if writer is None:
                writer = cv2.VideoWriter(str(base.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                                         2, (view.shape[1], view.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError("Could not create demo video")
            writer.write(view)
            rows.append(record)
    finally:
        if writer:
            writer.release()
    if not rows:
        raise SystemExit("No samples collected")
    switches = sum(a["chosen"] != b["chosen"] for a,b in zip(rows, rows[1:]) if a["condition"] == b["condition"])
    report = {"source": source, "samples": rows, "within_condition_changes": switches,
              "summary": {mode: dict(Counter(r[mode] for r in rows)) for mode in ("Original", "Pixelate", "Learned")}}
    base.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
