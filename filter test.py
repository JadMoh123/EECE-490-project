"""
Filter test - how well does each face model survive each Snapchat/TikTok-style filter?

    python "filter test.py"

For every enrolled person's held-out test photos (data/probes/<name>/), applies every filter in
filters.py and runs all 7 models on the result. Records, per filter:
    detectors   - % of photos where the detector still finds a face
    recognizers - % of photos where the recognizer names the RIGHT person (raw model)
    improved    - % where our improved system (detector fallback + majority vote) names the right person
    wrong name  - % where some recognizer confidently names a DIFFERENT enrolled person (a false match)

Writes to results/filter test/:
    filter test <time>.csv        one row per photo x filter x model
    filter test <time> summary.md the percentages as a table
    filter test <time> chart.png  heatmap for the report
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import facekit as fk
import filters

OUT_DIR = fk.RESULTS_DIR / "filter test"
COLUMNS = (["haar", "yunet", "hog", "mtcnn"] + ["sface", "dlib", "facenet"] + ["improved"])
COL_LABEL = {"haar": "Haar", "yunet": "YuNet", "hog": "dlib HOG", "mtcnn": "MTCNN", "sface": "SFace",
             "dlib": "dlib ResNet", "facenet": "FaceNet", "improved": "Improved\nsystem"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fk.DEFAULT_DATA))
    ap.add_argument("--max-per-person", type=int, default=15, help="test photos used per person")
    ap.add_argument("--robust-facenet", action="store_true", help="use our fine-tuned FaceNet (robust facenet.py)")
    args = ap.parse_args()

    probes_root = Path(args.data) / "probes"
    system = fk.FaceSystem(args.data, verbose=False, robust_facenet=args.robust_facenet)
    people = [p for p in system.people if fk.list_images(probes_root / p)]
    if not people:
        raise SystemExit("No test photos found - enroll someone first (enroll.py saves 15 test photos).")
    photos = [(p, path) for p in people for path in fk.list_images(probes_root / p)[:args.max_per_person]]
    print(f"Testing {len(filters.ORDER)} filters on {len(photos)} photos of {len(people)} people: {', '.join(people)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H-%M") + (" fine-tuned facenet" if system.robust else "")
    rows = []
    hits = {f: {c: 0 for c in COLUMNS} for f in filters.ORDER}
    wrong = {f: 0 for f in filters.ORDER}
    counted = {f: 0 for f in filters.ORDER}
    t0 = time.time()
    for i, (person, path) in enumerate(photos, 1):
        clean = cv2.imread(str(path))
        if clean is None:
            continue
        face = fk.largest(system.detectors["yunet"].detect(clean))
        geom = filters.FaceGeom.from_face(face)
        if geom is None:  # filters need to know where the face is on the clean photo
            continue
        for fname in filters.ORDER:
            img = filters.apply(fname, clean, geom)
            r = system.analyze(img, detect_width=640)
            raw = {m: (r[m].identity, r[m].score) for m in fk.RECOGNIZERS}
            system.apply_fallback(img, r)
            text, _ = fk.verdict(r, None)
            improved_ok = text.startswith(f"{person}  -")
            counted[fname] += 1
            for d in fk.DETECTORS:
                hits[fname][d] += r[d].detected
                rows.append([person, path.name, fname, d, int(r[d].detected), "", "", f"{r[d].det_score:.3f}"])
            any_wrong = False
            for m in fk.RECOGNIZERS:
                ident, score = raw[m]
                ok = ident == person
                hits[fname][m] += ok
                is_wrong = ident not in (person, "unknown", "no face", "not enrolled")
                any_wrong |= is_wrong
                rows.append([person, path.name, fname, m, int(ident != "no face"), ident, int(ok), f"{score:.3f}"])
            hits[fname]["improved"] += improved_ok
            wrong[fname] += any_wrong
            rows.append([person, path.name, fname, "improved", "", text, int(improved_ok), ""])
        print(f"  photo {i}/{len(photos)} done ({time.time() - t0:.0f}s)")

    csv_path = OUT_DIR / f"filter test {stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["person", "photo", "filter", "model", "face_found", "identity", "correct", "score"])
        w.writerows(rows)

    pct = np.array([[100 * hits[f][c] / max(1, counted[f]) for c in COLUMNS] for f in filters.ORDER])
    wrong_pct = [100 * wrong[f] / max(1, counted[f]) for f in filters.ORDER]
    n = counted["none"]

    md = [f"# Filter test - {stamp}", "",
          f"{n} held-out photos of {len(people)} people ({', '.join(people)}). "
          "Detector columns: % of photos where a face was found. Recognizer columns: % where the right person "
          "was named. Improved = detector fallback + majority vote. Wrong name = % of photos where at least one "
          "recognizer named a different enrolled person.", "",
          "| Filter | " + " | ".join(COL_LABEL[c].replace("\n", " ") for c in COLUMNS) + " | Wrong name |",
          "|---|" + "---:|" * (len(COLUMNS) + 1)]
    for fi, f in enumerate(filters.ORDER):
        md.append(f"| {filters.FILTERS[f][0]} | " + " | ".join(f"{v:.0f}%" for v in pct[fi]) +
                  f" | {wrong_pct[fi]:.0f}% |")
    md_path = OUT_DIR / f"filter test {stamp} summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    chart_path = OUT_DIR / f"filter test {stamp} chart.png"
    make_chart(pct, wrong_pct, n, people, chart_path)

    print("\n" + "\n".join(md[4:]))
    print(f"\nSaved:\n  {csv_path}\n  {md_path}\n  {chart_path}")


# ----------------------------------------------------------------------------- chart
# Sequential single-hue ramp (blue, light -> dark), light surface; text in neutral ink.
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def make_chart(pct, wrong_pct, n, people, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    labels = [filters.FILTERS[f][0] for f in filters.ORDER]
    n_rows, n_cols = pct.shape
    fig, ax = plt.subplots(figsize=(11, 0.42 * n_rows + 2.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    gap = 0.04  # thin surface-coloured gap between cells
    for i in range(n_rows):
        for j in range(n_cols):
            x = j + (0.35 if j >= 4 else 0) + (0.35 if j >= 7 else 0)  # space between the three groups
            v = pct[i, j]
            ax.add_patch(plt.Rectangle((x + gap / 2, i + gap / 2), 1 - gap, 1 - gap, color=cmap(v / 100),
                                       linewidth=0))
            ax.text(x + 0.5, i + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v >= 55 else TEXT_PRIMARY)
        ax.text(n_cols + 0.7 + 0.2, i + 0.5, f"{wrong_pct[i]:.0f}%", ha="left", va="center", fontsize=9,
                color=TEXT_PRIMARY if wrong_pct[i] > 0 else TEXT_SECONDARY)
    xs = [j + 0.5 + (0.35 if j >= 4 else 0) + (0.35 if j >= 7 else 0) for j in range(n_cols)]
    ax.set_xticks(xs)
    ax.set_xticklabels([COL_LABEL[c] for c in COLUMNS], fontsize=9, color=TEXT_PRIMARY)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(n_rows)])
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    ax.set_xlim(0, n_cols + 0.7 + 1.2)
    ax.set_ylim(n_rows, 0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(2.0, -1.25, "Found a face (%)", ha="center", fontsize=9, color=TEXT_SECONDARY)
    ax.text(4.35 + 1.5, -1.25, "Named the right person (%)", ha="center", fontsize=9, color=TEXT_SECONDARY)
    ax.text(n_cols + 0.9, -0.55, "Wrong\nname", ha="left", va="bottom", fontsize=9, color=TEXT_PRIMARY)
    fig.suptitle("Do the face models still work with a filter on?", x=0.02, ha="left", fontsize=14,
                 color=TEXT_PRIMARY, fontweight="bold")
    fig.text(0.02, 0.955 - 0.1 / (0.42 * n_rows + 2.2) * 2,
             f"{n} held-out photos of {len(people)} people. Darker = model still works more often.",
             fontsize=9.5, color=TEXT_SECONDARY, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
