"""Present three fixed versions of one BRIO capture and their naming decisions."""
import cv2 as cv
import numpy as np

import facekit as fk
from appearance_preview import render

TITLE = "EECE 490 | Same-frame comparison"
HEADINGS = ("Original", "Embroidered cap", "Rose lip tint")
ROWS = ("SFace", "dlib ResNet", "FaceNet", "Combined vote")
WIDTH = 358


def decisions(system, image):
    result = system.analyze(image, detect_width=640)
    raw = [result[m].identity for m in ("sface", "dlib", "facenet")]
    system.apply_fallback(image, result)
    full = fk.verdict(result, None)[0]
    vote = full.partition("  -  ")[0]
    if full.startswith("Conflict:"):
        vote = "Conflict"
    return [*raw, vote]


def triplet(frame, faces):
    cap, _ = render(frame, faces, 1)
    tint, _ = render(frame, faces, 2)
    return (frame, cap, tint)


def draw(images, labels, status):
    bg, fg, accent = (34, 31, 26), (240, 239, 233), (165, 225, 187)
    height = round(WIDTH * images[0].shape[0] / images[0].shape[1])
    board = np.full((height+207, WIDTH*3, 3), bg, np.uint8)
    def text(value, x, y, color=fg, size=.59, limit=WIDTH-24):
        font = cv.FONT_HERSHEY_SIMPLEX
        length = cv.getTextSize(value,font,size,1)[0][0]
        scale = size * min(1., limit/max(length,1))
        cv.putText(board,value,(x,y),font,scale,color,1,cv.LINE_AA)
    for col,img in enumerate(images):
        x = col*WIDTH
        text(HEADINGS[col],x+12,27,accent,.72)
        board[40:height+40,x:x+WIDTH] = cv.resize(cv.flip(img,1),(WIDTH,height),interpolation=cv.INTER_AREA)
        for i,model in enumerate(ROWS):
            y = height + 67 + 26*i
            text(model,x+12,y,size=.53)
            label = labels[col][i] if labels is not None else "-"
            text(label,x+151,y,accent if i==3 else fg,limit=WIDTH-165)
    text(status,12,height+186,size=.59,limit=3*WIDTH-24)
    return board


def present(cam, system=None):
    detector = system.detectors["yunet"] if system is not None else fk.YuNetDetector()
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                raise RuntimeError("Lost webcam stream before capture.")
            faces = detector.detect(frame)
            images = triplet(frame, faces)
            ready = len(faces)==1 and all(np.any(frame!=im) for im in images[1:])
            status = ("SPACE: capture this frame and compare     Q: quit" if ready else
                      "Face the camera alone so both overlays can be placed.     Q: quit")
            cv.imshow(TITLE,draw(images,None,status))
            key = cv.waitKey(1) & 255
            if key in (27,ord("q")) or cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)<1:
                return
            if key==32 and ready:
                break
        cam.release()
        cv.imshow(TITLE,draw(images,None,"Captured. Running all three model passes..."))
        cv.waitKey(1)
        if system is None:
            system = fk.FaceSystem(verbose=False)
        columns = [decisions(system,image) for image in images]
        cv.imshow(TITLE,draw(images,columns,"Captured frame | Raw recognizer decisions and combined vote     Q: close"))
        print("Comparison displayed for a single captured frame.",flush=True)
        while cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)>=1:
            if cv.waitKey(80) & 255 in (27,ord("q")):
                break
    finally:
        cam.release()
        cv.destroyAllWindows()
