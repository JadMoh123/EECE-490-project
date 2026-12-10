"""
Enroll a person into the face recognition gallery using the webcam.

    python enroll.py --name Jad
    python enroll.py --name Omar --camera 2        (index, or part of the name; default is the BRIO)

Look at the camera with NO hat / scarf / glasses (the "clean" reference), press SPACE,
then slowly move your head a little (left, right, up, down) while it captures.
The first --gallery images become the enrolled templates, the next --probes images are
kept apart as clean test images for "digital attacks.py" and "adversarial attack.py".
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2

import facekit as fk


def draw_enroll(frame, faces, name, taken, total, capturing):
    view = cv2.flip(frame, 1)  # mirror, so moving left moves left on screen
    h, w = view.shape[:2]
    one = len(faces) == 1
    for f in faces:
        fk.ui_corners(view, fk.mirror_box(f.box, w), fk.UI_GREEN if one else fk.UI_RED)
    # instruction card
    cw = min(w - 32, 760)
    x1 = (w - cw) // 2
    fk.ui_panel(view, x1, 16, x1 + cw, 112)
    fk.ui_text(view, "ENROLLMENT", (x1 + 22, 40), 0.42, fk.UI_BLUE, 1, fk.FONT_HEAD)
    fk.ui_text(view, name, (x1 + 22, 74), 0.9, fk.UI_TEXT, 1, fk.FONT_HEAD)
    keys = "SPACE start   Q quit"
    fk.ui_pill(view, x1 + cw - (fk.ui_text_width(keys, 0.42) + 18) - 18, 28, keys, False)
    if not capturing:
        step, color = "Remove hat / glasses / scarf, look at the camera, then press SPACE", fk.UI_TEXT
    else:
        step, color = "Capturing - move your head slowly left, right, up and down", fk.UI_GREEN
    if not one:
        step, color = ("No face found - face the camera" if not faces else
                       "More than one face - only one person in view"), fk.UI_AMBER
    fk.ui_text(view, step, (x1 + 22, 98), 0.47, color)
    # progress card
    fk.ui_panel(view, x1, h - 72, x1 + cw, h - 16)
    pct = taken / total
    bx1, bx2, by = x1 + 22, x1 + cw - 110, h - 44
    fk.ui_round_rect(view, bx1, by - 5, bx2, by + 5, fk.UI_CHIP, 5)
    if taken:
        fk.ui_round_rect(view, bx1, by - 5, bx1 + max(10, int((bx2 - bx1) * pct)), by + 5, fk.UI_GREEN, 5)
    fk.ui_text(view, f"{taken} / {total}", (bx2 + 18, by + 7), 0.6, fk.UI_TEXT, 1, fk.FONT_HEAD)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="person name, e.g. Jad (asked for if left out)")
    ap.add_argument("--camera", default=fk.DEFAULT_CAMERA, help="camera index or part of its name (default: BRIO)")
    ap.add_argument("--gallery", type=int, default=15, help="images used as enrolled templates")
    ap.add_argument("--probes", type=int, default=15, help="clean held-out test images")
    ap.add_argument("--interval", type=float, default=0.35, help="seconds between captures")
    ap.add_argument("--data", default=str(fk.DEFAULT_DATA))
    ap.add_argument("--replace", action="store_true", help="delete this person's previous images first")
    args = ap.parse_args()
    while not args.name:  # e.g. run with F5 in Spyder, where there are no command line options
        args.name = input("Name to enroll (e.g. Omar): ").strip()

    data = Path(args.data)
    gdir, pdir = data / "enrolled" / args.name, data / "probes" / args.name
    if args.replace:
        shutil.rmtree(gdir, ignore_errors=True)
        shutil.rmtree(pdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    det = fk.YuNetDetector()
    cap = fk.open_camera(args.camera)
    total = args.gallery + args.probes
    taken, capturing, last = 0, False, 0.0
    start_idx = len(fk.list_images(gdir)) + len(fk.list_images(pdir))
    win = "Enroll - SPACE start, Q quit"
    while taken < total:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed")
            break
        faces = det.detect(frame)
        view = draw_enroll(frame, faces, args.name, taken, total, capturing)
        cv2.imshow(win, fk.resize_max(view, 1280))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            capturing = True
        if capturing and len(faces) == 1 and time.time() - last > args.interval:
            last = time.time()
            target = gdir if taken < args.gallery else pdir
            cv2.imwrite(str(target / f"{args.name} {start_idx + taken:03d}.jpg"), frame)
            taken += 1
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {taken} images: gallery -> {gdir}, probes -> {pdir}")
    if taken:
        print("Building gallery embeddings ...")
        fk.FaceSystem(args.data)


if __name__ == "__main__":
    main()
