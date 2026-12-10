# EECE 490 – Counter AI Face Recognition

Jad Moharam, Omar Tabsh, Mohannad Ghorayeb

A webcam face recognition system that runs several widely used face models side by side.
We use it to test how well each one holds up when a face is partly covered or changed
(hat, scarf, glasses, pose, lighting).

| Role | Models |
|---|---|
| Face **detectors** (is there a face?) | OpenCV Haar cascade, OpenCV YuNet, dlib HOG, MTCNN |
| Face **recognizers** (whose face is it?) | OpenCV SFace, dlib ResNet (the `face_recognition` library), FaceNet (VGGFace2) |

## Setup on a new computer (one time)

1. Install Python 3 from <https://www.python.org/downloads/> if the computer has none
   (tick **Add python.exe to PATH**).
2. Unzip the project somewhere with a short path, for example `Downloads\EECE 490 Counter Face Recognition`.
   Very long folder paths break PyTorch on Windows.
3. Open PowerShell in that folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This creates a `.venv` environment in the folder, installs everything, and checks
that all 7 models load and which cameras it can see. It uses an NVIDIA GPU when the
computer has one; otherwise it installs the CPU version, which still works but is slower.

## Open the app

**Double-click `Start Face Lab.bat`** in the project folder (on a Mac: `Start Face Lab.command`,
which expects a `.venv` made on that Mac). Or from PowerShell:

```powershell
.\.venv\Scripts\python.exe 'start here.py'
```

(or open `start here.py` in Spyder and press F5). From the app you can start the live view,
enroll a person, see who is enrolled, **Export** a person as a zip, and **Import teammate zip**
to add someone enrolled on another laptop. The sections below are the same tools from the command line.

## Enroll people

Only one person in front of the camera, with no hat, glasses or scarf. Press **SPACE**,
then move your head slowly for about 10 seconds.

```powershell
.\.venv\Scripts\python.exe -W ignore enroll.py --name Omar
```

- `--replace` deletes that person's old photos first (to redo an enrollment).
- Use the same spelling of the name every time; each name is a folder in `data\enrolled`.
- 15 photos become the person's profile (`data\enrolled`) and 15 more are kept aside as
  clean test photos (`data\probes`).

## Live view

```powershell
.\.venv\Scripts\python.exe -W ignore 'live view.py'
```

Add `--me Omar` to only show green when it says that name.
Keys: **F** fallback, **L** liveness, **T** smoothing (each on/off), **S** snapshot to
`results\snapshots`, **B** toggle boxes, **Q** quit.

The window has the camera in the centre (mirrored like a selfie camera). The **left panel** shows
each raw model (green dot = face found / recognized, bars = match score with the white tick at the
model's cutoff), then the switches and the blink counter. The **card under the video** is the improved
system's decision, and the **right panel** holds the filters in groups.

The video runs at the camera's speed (about 30 fps): the models run in a background thread on the
newest frame, and the screen shows their latest answer, so it never waits for them. The card under
the video shows both rates, e.g. "video 30 fps - models 23 / s".

### Filters (Snapchat / TikTok style)

The filter panel on the right of the live view: **click one** (or **N** / **P** to
cycle, **0** for none). The filter is drawn on the video *before* any model sees it, so the panel
shows live whether each model still finds and recognizes the face. Filters are drawn from the
face's landmarks (`filters.py`), no downloads needed:

| Type | Filters |
|---|---|
| Cover part of the face | Sunglasses, Face mask, Eye bar, Cap, Beard |
| AR stickers | Dog, Clown |
| Warp / retouch | Big eyes, Beauty |
| Destroy detail | Pixelate, Blur face |
| Whole-frame look | Cartoon, Vintage, Night, Glitch |
| Privacy strengths (Mohannad) | Light / strong pixelation, light / strong blur, Mask + sunglasses |
| Learned (Mohannad) | **Learned privacy**: a small network picks one of the privacy filters for each face (see below) |

The video is shown mirrored, like a selfie camera; the models still see the normal frame.

### Filter test (numbers for the report)

**Run filter test** in the app (or `python "filter test.py"`) applies every filter to every
enrolled person's held-out photos and saves to `results\filter test\`: a CSV with every result,
a summary table (`summary.md`) and a heatmap chart (`chart.png`): for each filter, the % of
photos where each detector still found a face, each recognizer still named the right person,
our improved system named the right person, and any recognizer named the *wrong* person.

### Fine-tuned FaceNet (deep learning)

`robust facenet.py` retrains the last layers of FaceNet (10.5M of 27.9M weights) on the LFW face
dataset, using our filters as training augmentation, so the filters fool it less. It's tested on
761 LFW people the model never saw. **Blur: 56.3% → 70.8%**; 6 of the 8 filters used in training
improved by a statistically real amount; clean accuracy is unchanged; filters it never trained on
didn't improve. Full write-up: **`Robust FaceNet report.md`**.

Use it: tick **Use our fine-tuned FaceNet** in the app, or add `--robust-facenet` to the live view
or filter test. Reproduce: `"robust facenet.py" prepare`, then `train`, then `evaluate`
(downloads LFW, 233 MB, the first time).

### Reliability gate (the machine-learning part)

`reliability gate.py` (or **Train reliability gate** in the app) trains a small classifier that
decides *when to trust* a face match, and compares it head-to-head against the majority-vote rule
on held-out photos. It reuses the enrolled galleries and probe photos, builds **genuine** trials
(person enrolled) and **impostor** trials (person removed from the gallery), and evaluates with
photo-grouped cross-validation so no photo is in both training and test. Results go to
`results\reliability gate\` (features, per-trial predictions, metrics and a chart). The write-up
is **`Reliability Gate report.md`** — our headline result: the learned gate cut the
false-accept rate from 4.4% to 1.5% versus the vote, with honest limitations noted.

### Physical test (real disguises, scored)

**Physical test** in the app (or `python physical_test.py --person Mohannad --condition "head tilts"`)
opens the camera; press **SPACE** for each photo while wearing or doing the condition. Every photo
is scored twice, with the detector fallback off and on, and saved to `results\physical tests\`
with a `results.csv` and a `summary.txt`. Mohannad's head-tilt run: YuNet and MTCNN found the
face 13/13, Haar 3/13, dlib HOG 6/13; the combined system was right 8/13.

### LFW benchmark (Mohannad)

`lfw_benchmark.py` runs the whole system on 30 LFW celebrities (5 enrollment + 5 test photos each,
seed 490); `lfw_followup.py` adds blur strengths, low resolution and 50 strangers who are not enrolled.
Both need the LFW archive `lfw-funneled.tgz`. Results are in `results\lfw benchmark\` and
`results\lfw follow-up\`.

| Condition (150 test photos) | Correct, fallback off | Correct, fallback on |
|---|---:|---:|
| Original | 100% | 100% |
| Dimmed to 35% brightness | 100% | 100% |
| Image tilted 60° (both directions) | 43.0% | 32.0% |
| Rotated + dimmed | 11.7% | 6.7% |
| Rotated + mild blur | 39.3% | 30.7% |
| Blur face | 11.3% | 7.3% |
| Pixelate | 4.7% | 4.0% |

- **Lighting alone does not matter; tilt does.**
- **Blur has a tipping point:** Gaussian sigma 1–2 changes nothing (147–149/150), sigma 4 gives
  119/150, sigma 8 only 5/150. Shrinking the image to 64 px wide still gives 145/150.
- **Strangers get named:** 7 of 50 people who were never enrolled were given an enrolled person's
  name (14%). This is the false-accept problem the reliability gate is built to reduce.
- **Fallback has a cost:** on our webcam photos it helped dlib (7/15 → 13/15), but on rotated LFW
  photos it lowered the combined result, because the recognizers then disagreed (more "conflict").

### Learned privacy filter (Mohannad)

`train_face_privacy.py` trains a small PyTorch network (9 → 24 → 50) that looks at 9 measurements of a
face (size, pose, brightness, contrast, sharpness) and predicts, for each of 10 privacy filters,
whether each recognizer would still name the person, whether a detector would still find the face,
and whether any name is given. It then picks the filter with the lowest predicted cost (a name given
+ a missed face + how much the face pixels change). Trained on LFW with identity-disjoint
train / validation / test people (120 / 60 / 60 eligible photos).

| On 60 test photos (12 unseen people) | Correct name | Wrong name only | Found, no name | Not found |
|---|---:|---:|---:|---:|
| No filter | 60 | 0 | 0 | 0 |
| Always pixelate | 4 | 9 | 46 | 1 |
| Learned choice | 4 | 9 | 46 | 1 |

**Honest result:** the learned choice is identical to "always pixelate"; it picked pixelate for
52 of 60 photos. The network learned that plain pixelation is the best single option, so the extra
model adds nothing measurable here. Try it with **Learned privacy** in the live view, or
`python train_face_privacy.py apply input.jpg output.png`. `webcam_comparison.py --name <person>`
records original vs pixelate vs learned on the same webcam frames
(`results\webcam_comparison_*.mp4` / `.json`).

### Our improvements (each can be switched off live to compare)

| Weakness found | Improvement | Key |
|---|---|---|
| A recognizer can't identify a face its own detector missed (dlib's HOG misses turned heads) | **Detector fallback**: dlib and FaceNet use YuNet's face when their own detector misses. dlib went from 7/15 to 13/15 on held-out photos | F |
| A printed photo of an enrolled person is accepted | **Blink liveness**: a name is only *VERIFIED LIVE* after a blink (eye aspect ratio from dlib's 68 landmarks). A still photo can't blink; a video of the person still could | L |
| Names flicker between a person and "unknown" near the cutoff | **Smoothing + hysteresis** over the last 8 frames | T |
| Each model gives its own answer; a full mask just reads as "unknown" | **Combined verdict**: majority vote of the recognizers, *CONFLICT* if they name different people, and *FACE COVERED / HIDDEN* when a face is there but at most 1 of 4 detectors sees it | always on |

- **Smoothing** (on by default) averages each score over the last 8 frames and only changes the
  name when the average clearly crosses the cutoff, so it doesn't flicker between a name and
  "unknown". Turn it off with **T** to show the raw frame-by-frame answers.
- **Speed**: the video never waits for the models (they run in a background thread), faces are
  searched in a 640 px copy of the frame (`--detect-width`), MTCNN skips faces under 40 px, the CPU
  and GPU models run in parallel, and dlib runs in its own process. `--no-dlib` skips dlib.

## Cameras

The scripts use a camera whose name contains "BRIO" if there is one, and otherwise the
computer's first camera (e.g. the laptop webcam). To pick another camera, give its number
or part of its name; the setup check prints the list.

```powershell
.\.venv\Scripts\python.exe -W ignore 'live view.py' --camera "Integrated"
```

Only one program can use a camera at a time, so close the live view before enrolling.

## Files

| File | What it is |
|---|---|
| `start here.py` | The app: live view, enrollment, people, import/export, filter test |
| `filters.py` | The 15 Snapchat/TikTok-style filters |
| `filter test.py` | Runs every filter on the held-out photos and makes the table + chart |
| `robust facenet.py` | Fine-tunes FaceNet against filters on LFW, and evaluates it |
| `Robust FaceNet report.md` | The report on the fine-tuned FaceNet |
| `models\facenet robust.pt` | The fine-tuned FaceNet weights (107 MB) |
| `reliability gate.py` | Trains the learned accept/reject gate and compares it with the vote |
| `Reliability Gate report.md` | The course report on the reliability gate |
| `physical_test.py` | Scored photos of one person under one real condition (Mohannad) |
| `lfw_benchmark.py`, `lfw_followup.py` | The whole system on LFW: rotation, dimming, blur, resolution, strangers (Mohannad) |
| `train_face_privacy.py` | The learned privacy filter selector (Mohannad) |
| `models\face_privacy.pt` | Its trained weights |
| `webcam_comparison.py` | Original vs pixelate vs learned on the same webcam frames (Mohannad) |
| `Start Face Lab.command` | Double-click launcher on a Mac |
| `facekit.py` | Shared code: the detectors, recognizers, gallery, improvements and drawing |
| `enroll.py` | Captures a person's photos from the webcam |
| `live view.py` | Real-time view of what every model sees |
| `setup.ps1` | One-time install on a new Windows computer |
| `models\` | YuNet and SFace model files (FaceNet and dlib weights install with their packages) |
| `data\` | Enrolled photos – personal data, not included in the shared zip |
