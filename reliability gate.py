"""
Reliability gate - a small machine-learning model that decides WHEN to trust a face match.

The face system proposes an identity from 3 recognizers (SFace, dlib, FaceNet). Sometimes the
proposal is right, sometimes a filter/disguise makes it wrong, and sometimes the person is not
even enrolled. The "reliability gate" is a trained classifier that looks at the recognizers'
scores + agreement and outputs ACCEPT (trust this identity) or REJECT (don't).

We compare the trained gate against the project's existing rule - the majority VOTE - on the
SAME held-out photos, using grouped cross-validation so a photo never appears in both train and
test. Honest by design: the report prints whichever method wins each metric, including ties and
cases where the simple vote beats the model.

    python "reliability gate.py"

Data (no new photos needed - reuses the enrolled galleries + held-out probe photos + filters):
  - GENUINE trial : the person IS enrolled. Correct action = accept, but only if the proposed
                    name is actually them. Filters/disguises can still make it wrong.
  - IMPOSTOR trial: the person is removed from the gallery, so they are a stranger. Correct
                    action = reject. If any name is accepted, that is a false accept (the
                    security-critical error).

Outputs to results/reliability gate/:
  features <time>.csv        one row per trial with every feature + label
  predictions <time>.csv     per-trial accept/reject for vote and for the gate
  metrics <time>.csv         accuracy / false-accept / false-reject per method
  chart <time>.png           the comparison chart
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import facekit as fk
import filters

OUT_DIR = fk.RESULTS_DIR / "reliability gate"
REC = fk.RECOGNIZERS  # ["sface", "dlib", "facenet"]


# --------------------------------------------------------------------------- feature extraction
def score_against(recognizer, emb, templates: dict):
    """Scores of one embedding against a set of gallery templates -> {name: score}."""
    return {n: recognizer.score(emb, t) for n, t in templates.items()}


def top_two(scores: dict):
    if not scores:
        return None, float("nan"), float("nan")
    ordered = sorted(scores.values(), reverse=True)
    best = max(scores, key=scores.get)
    s1 = ordered[0]
    s2 = ordered[1] if len(ordered) > 1 else float("nan")
    return best, s1, s2


def build_instance(system, embs, det_flags, gallery_names, true_person):
    """One trial: embeddings (per recognizer or None) scored against `gallery_names`.
    Returns (feature_dict, label, proposal, vote_accept, vote_name)."""
    per_rec = {}
    votes = []  # (name, top1, above_threshold)
    for r in REC:
        emb = embs[r]
        templates = {n: system.templates[r][n] for n in gallery_names if n in system.templates[r]}
        if emb is None or not templates:
            per_rec[r] = dict(det=0, s1=0.0, s2=0.0, margin=0.0, rel=0.0, pred=None)
            continue
        scores = score_against(system.recognizers[r], emb, templates)
        pred, s1, s2 = top_two(scores)
        has2 = not np.isnan(s2)
        margin = (s1 - s2) if has2 else (s1 - fk.THRESHOLDS[r])
        per_rec[r] = dict(det=1, s1=float(s1), s2=float(s2) if has2 else 0.0, margin=float(margin),
                          rel=float(s1 - fk.THRESHOLDS[r]), pred=pred)
        votes.append((pred, s1, s1 >= fk.THRESHOLDS[r]))

    n_rec = sum(per_rec[r]["det"] for r in REC)
    preds = [per_rec[r]["pred"] for r in REC if per_rec[r]["pred"] is not None]
    proposal = max(set(preds), key=lambda n: (preds.count(n), sum(
        per_rec[r]["s1"] for r in REC if per_rec[r]["pred"] == n))) if preds else None
    agree = preds.count(proposal) / max(1, n_rec) if proposal else 0.0
    s1s = [per_rec[r]["s1"] for r in REC if per_rec[r]["det"]]

    feat = {}
    for r in REC:
        feat[f"{r}_det"] = per_rec[r]["det"]
        feat[f"{r}_s1"] = per_rec[r]["s1"]
        feat[f"{r}_margin"] = per_rec[r]["margin"]
        feat[f"{r}_rel"] = per_rec[r]["rel"]
    feat["n_detectors"] = sum(det_flags.values())
    feat["n_recognizers"] = n_rec
    feat["agreement"] = agree
    feat["score_mean"] = float(np.mean(s1s)) if s1s else 0.0
    feat["score_std"] = float(np.std(s1s)) if len(s1s) > 1 else 0.0

    label = int(proposal is not None and proposal == true_person and true_person in gallery_names)

    # baseline: the project's majority VOTE on the same proposal
    confident = [name for name, s1, ok in votes if ok]
    vote_accept = int(bool(confident) and len(set(confident)) == 1
                      and confident.count(confident[0]) * 2 >= n_rec)
    vote_name = confident[0] if vote_accept else None
    vote_correct_accept = int(vote_accept and vote_name == true_person and true_person in gallery_names)
    return feat, label, proposal, vote_accept, vote_correct_accept


def extract(system, data_dir, max_per_person):
    probes_root = Path(data_dir) / "probes"
    people = [p for p in system.people if fk.list_images(probes_root / p)]
    if len(people) < 2:
        raise SystemExit("Need at least 2 enrolled people with probe photos (enroll.py saves 15 each).")
    rows, feats, labels, groups, meta = [], [], [], [], []
    yunet = system.detectors["yunet"]
    t0 = time.time()
    jobs = [(p, i, path) for p in people for i, path in enumerate(fk.list_images(probes_root / p)[:max_per_person])]
    for j, (person, photo_i, path) in enumerate(jobs, 1):
        clean = cv2.imread(str(path))
        if clean is None:
            continue
        geom = filters.FaceGeom.from_face(fk.largest(yunet.detect(clean)))
        if geom is None:
            continue
        for fname in filters.ORDER:
            img = filters.apply(fname, clean, geom)
            det_flags = {d: fk.largest(system.detectors[d].detect(img)) is not None for d in fk.DETECTORS}
            embs = {}
            for r in REC:
                face = fk.largest(system.detectors[fk.RECOGNIZER_DETECTOR[r]].detect(img))
                embs[r] = system.recognizers[r].embed(img, face) if face else None
            # GENUINE: full gallery (person enrolled)  +  IMPOSTOR: gallery without this person
            for trial, gallery in [("genuine", people), ("impostor", [p for p in people if p != person])]:
                feat, label, proposal, vote_acc, vote_corr = build_instance(system, embs, det_flags, gallery, person)
                feats.append(feat)
                labels.append(label)
                groups.append(f"{person}#{photo_i}")  # a photo never splits across train/test
                meta.append(dict(person=person, photo=path.name, filter=fname, trial=trial,
                                 proposal=proposal or "", label=label, vote_accept=vote_acc,
                                 vote_correct=vote_corr))
                rows.append({**meta[-1], **feat})
        if j % 10 == 0:
            print(f"  {j}/{len(jobs)} photos ({time.time() - t0:.0f}s)")
    cols = list(feats[0])
    X = np.array([[f[c] for c in cols] for f in feats], dtype=np.float32)
    return X, np.array(labels), np.array(groups), cols, meta, rows


# --------------------------------------------------------------------------- evaluation
def rates(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    acc = float(np.mean(y_true == y_pred))
    neg, pos = y_true == 0, y_true == 1
    far = float(np.mean(y_pred[neg] == 1)) if neg.any() else 0.0  # accepted something it should reject
    frr = float(np.mean(y_pred[pos] == 0)) if pos.any() else 0.0  # rejected a correct identity
    bal = float((np.mean(y_pred[pos] == 1) if pos.any() else 0) +
                (np.mean(y_pred[neg] == 0) if neg.any() else 0)) / 2
    return dict(accuracy=acc, false_accept=far, false_reject=frr, balanced_accuracy=bal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fk.DEFAULT_DATA))
    ap.add_argument("--max-per-person", type=int, default=15)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold

    system = fk.FaceSystem(args.data, verbose=False)
    print("Extracting features (genuine + impostor trials over every filter)...")
    X, y, groups, cols, meta, rows = extract(system, args.data, args.max_per_person)
    n_groups = len(set(groups))
    print(f"\n{len(y)} trials | {int(y.sum())} should-accept, {int((y == 0).sum())} should-reject "
          f"| {len(cols)} features | {n_groups} photo-groups")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H-%M")
    with open(OUT_DIR / f"features {stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    models = {
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,
                                                                                          class_weight="balanced")),
        "Decision tree (depth 3)": lambda: DecisionTreeClassifier(max_depth=3, class_weight="balanced",
                                                                  random_state=0),
    }
    folds = min(args.folds, n_groups)
    gkf = GroupKFold(n_splits=folds)
    methods = ["Majority vote (baseline)"] + list(models)
    oof = {m: np.full(len(y), -1) for m in methods}  # out-of-fold predictions
    importances = []

    for tr, te in gkf.split(X, y, groups):
        oof["Majority vote (baseline)"][te] = [meta[i]["vote_accept"] for i in te]
        for name, make in models.items():
            clf = make()
            clf.fit(X[tr], y[tr])
            oof[name][te] = clf.predict(X[te])
            if name.startswith("Logistic"):
                importances.append(clf[-1].coef_[0])

    metrics = {m: rates(y, oof[m]) for m in methods}
    print("\n=== Held-out comparison (grouped by photo, so no photo is in train and test) ===")
    hdr = f"{'method':26s} {'accuracy':>9s} {'false-accept':>13s} {'false-reject':>13s} {'balanced':>9s}"
    print(hdr)
    for m in methods:
        r = metrics[m]
        print(f"{m:26s} {r['accuracy']:8.1%} {r['false_accept']:12.1%} {r['false_reject']:12.1%} "
              f"{r['balanced_accuracy']:8.1%}")

    # who wins each metric (lower is better for the error rates)
    better = {"accuracy": max, "balanced_accuracy": max, "false_accept": min, "false_reject": min}
    print("\nWinner per metric (ties noted):")
    verdicts = {}
    for k, pick in better.items():
        best_val = pick(metrics[m][k] for m in methods)
        winners = [m for m in methods if abs(metrics[m][k] - best_val) < 1e-9]
        verdicts[k] = winners
        print(f"  {k:18s}: {' = '.join(winners)}  ({best_val:.1%})")

    with open(OUT_DIR / f"metrics {stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "accuracy", "false_accept", "false_reject", "balanced_accuracy"])
        for m in methods:
            r = metrics[m]
            w.writerow([m, r["accuracy"], r["false_accept"], r["false_reject"], r["balanced_accuracy"]])
    with open(OUT_DIR / f"predictions {stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["person", "photo", "filter", "trial", "proposal", "label"] +
                   [m.split(" (")[0] for m in methods])
        for i in range(len(y)):
            w.writerow([meta[i]["person"], meta[i]["photo"], meta[i]["filter"], meta[i]["trial"],
                        meta[i]["proposal"], y[i]] + [int(oof[m][i]) for m in methods])

    coef = np.mean(importances, axis=0) if importances else np.zeros(len(cols))
    make_chart(metrics, methods, cols, coef, int(y.sum()), int((y == 0).sum()), n_groups,
               OUT_DIR / f"chart {stamp}.png")
    print(f"\nSaved to {OUT_DIR}")
    return metrics, methods, cols, coef, verdicts, int(y.sum()), int((y == 0).sum()), len(y), stamp


# --------------------------------------------------------------------------- chart
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
# categorical slots 1,2,3 (blue, orange, aqua) for the three methods
METHOD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def make_chart(metrics, methods, cols, coef, n_pos, n_neg, n_groups, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_keys = ["accuracy", "balanced_accuracy", "false_accept", "false_reject"]
    metric_labels = ["Accuracy", "Balanced\naccuracy", "False accept\n(worse →)", "False reject\n(worse →)"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=160, gridspec_kw={"width_ratios": [3, 2]})
    fig.patch.set_facecolor(SURFACE)
    for a in (ax, ax2):
        a.set_facecolor(SURFACE)

    x = np.arange(len(metric_keys))
    w = 0.78 / len(methods)
    for mi, m in enumerate(methods):
        vals = [metrics[m][k] for k in metric_keys]
        xs = x + (mi - (len(methods) - 1) / 2) * w
        bars = ax.bar(xs, vals, w - 0.03, label=m.split(" (")[0], color=METHOD_COLORS[mi % 3], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10, color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_yticklabels([f"{int(v*100)}%" for v in np.arange(0, 1.01, 0.25)], color=INK2, fontsize=9)
    ax.axhline(0, color="#d8d8d4", lw=1)
    ax.grid(axis="y", color="#ececea", zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3)
    ax.text(0, -0.17, "Higher is better for accuracy; lower is better for the two error rates.",
            transform=ax.transAxes, fontsize=9, color=INK2)

    order = np.argsort(np.abs(coef))[::-1][:8][::-1]
    names = [cols[i] for i in order]
    vals = coef[order]
    colors = ["#2a78d6" if v >= 0 else "#eb6834" for v in vals]
    ax2.barh(np.arange(len(order)), vals, color=colors, zorder=3)
    ax2.set_yticks(np.arange(len(order)))
    ax2.set_yticklabels(names, fontsize=9, color=INK)
    ax2.axvline(0, color="#d8d8d4", lw=1)
    ax2.set_title("What the gate learned\n(logistic-regression weights)", fontsize=10.5, color=INK, loc="left")
    ax2.text(0, -0.14, "Blue → pushes toward ACCEPT, orange → toward REJECT.", transform=ax2.transAxes,
             fontsize=9, color=INK2)
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(length=0)
    ax2.grid(axis="x", color="#ececea", zorder=0)

    fig.suptitle("Reliability gate vs. the majority-vote rule", x=0.02, ha="left", fontsize=15,
                 color=INK, fontweight="bold")
    fig.text(0.02, 0.925, f"Held-out photos, grouped {n_groups}-way cross-validation · "
                          f"{n_pos} should-accept + {n_neg} should-reject trials.",
             fontsize=9.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
