"""Side-by-side, display-only virtual try-on for the EECE 490 launcher."""
import argparse
import webbrowser
from pathlib import Path

import cv2
import numpy as np

import facekit as fk

WINDOW = "EECE 490 - Appearance preview"
STYLES = ("Original", "Embroidered cap", "Rose lip tint")


def draw_cap(canvas, face):
    left, right = sorted(face.landmarks[:2], key=lambda p: p[0])
    across = right - left
    if np.linalg.norm(across) < 3:
        return
    down = np.array([-across[1], across[0]])
    center = (left + right) / 2

    def points(coords):
        return np.asarray([center + x*across + y*down for x,y in coords]).round().astype(np.int32)

    # Rounded cloth crown, curved peak, and a small decorative diamond.
    angle = np.linspace(np.pi, 2*np.pi, 49)
    crown = np.column_stack((1.10*np.cos(angle), -.42 + 1.07*np.sin(angle)))
    cv2.fillPoly(canvas, [points(crown)], (85,65,43), cv2.LINE_AA)
    top = [(x, -.45 - .065*(1-x*x)) for x in np.linspace(-1.10,1.10,32)]
    bottom = [(x, -.42 + .09*(1-x*x)) for x in np.linspace(1.10,-1.10,32)]
    cv2.fillPoly(canvas,[points(top+bottom)],(63,48,31),cv2.LINE_AA)
    emblem = points([(0,-1.03),(.10,-.92),(0,-.81),(-.10,-.92)])
    cv2.polylines(canvas,[emblem],True,(170,192,200),max(1,round(np.linalg.norm(across)*.016)),cv2.LINE_AA)


def draw_tint(canvas, frame, face):
    import face_recognition
    x1,y1,x2,y2 = face.box
    mouths = face_recognition.face_landmarks(
        cv2.cvtColor(frame,cv2.COLOR_BGR2RGB), [(y1,x2,y2,x1)], model="large"
    )
    if not mouths:
        return False
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for key in ("top_lip", "bottom_lip"):
        cv2.fillPoly(mask,[np.asarray(mouths[0][key],np.int32)],255,cv2.LINE_AA)
    opacity = cv2.GaussianBlur(mask,(3,3),0).astype(np.float32)[:,:,None] * (.30/255)
    color = np.array([88,70,166],dtype=np.float32)
    canvas[:] = np.rint(frame*(1-opacity) + color*opacity).astype(np.uint8)
    return True


def render(frame, faces, style):
    preview = frame.copy()
    if len(faces) != 1:
        return preview, "One face needed for try-on"
    face = faces[0]
    if style == 1 and face.landmarks is not None:
        draw_cap(preview,face)
    elif style == 2 and not draw_tint(preview,frame,face):
        return preview, "Mouth landmarks unavailable"
    return preview, STYLES[style]


def compose(frame, faces, style):
    preview,status = render(frame,faces,style)
    width = 480
    height = round(frame.shape[0]*width/frame.shape[1])
    panels = [cv2.flip(cv2.resize(im,(width,height),interpolation=cv2.INTER_AREA),1)
              for im in (frame,preview)]
    canvas = np.full((height+96,width*2,3),(39,33,26),np.uint8)
    canvas[40:40+height] = np.hstack(panels)
    labels = [("Camera input",(14,27)),(f"Appearance preview  /  {status}",(width+14,27)),
              ("0 Original    1 Cap    2 Lip tint    C Compare one frame    R Research notes    Q Quit",(14,height+63)),
              ("YuNet locates faces on the camera input. Styling is applied to the preview only.",(14,height+85))]
    for i,(s,pt) in enumerate(labels):
        cv2.putText(canvas,s,pt,cv2.FONT_HERSHEY_SIMPLEX,.55 if i<3 else .48,
                    (177,228,197) if i==1 else (240,239,233),1,cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default=fk.DEFAULT_CAMERA)
    args = parser.parse_args()
    detector = fk.YuNetDetector()
    cam = fk.open_camera(args.camera, width=640, height=480)
    style = 1
    try:
        while True:
            ok,frame = cam.read()
            if not ok:
                raise SystemExit("Camera stopped returning frames.")
            faces = detector.detect(frame)
            cv2.imshow(WINDOW,compose(frame,faces,style))
            key = cv2.waitKey(1) & 255
            if key in (ord("q"),27) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (ord("0"),ord("1"),ord("2")):
                style = key-ord("0")
            elif key == ord("r"):
                webbrowser.open((Path(__file__).resolve().parent/"Appearance research.html").as_uri())
            elif key == ord("c"):
                from frame_comparison import present
                cv2.destroyWindow(WINDOW)
                present(cam)
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
