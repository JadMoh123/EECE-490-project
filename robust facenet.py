"""
Robust FaceNet - fine-tuning FaceNet so that filters and occlusions fool it less.

This is the deep-learning part of the project: we retrain the last layers of FaceNet
(InceptionResnetV1, pretrained on VGGFace2) on LFW, using our own filters as training augmentation.

    python "robust facenet.py" prepare     # find + align every LFW face, build the splits
    python "robust facenet.py" train       # fine-tune, keep the best epoch (chosen on VALIDATION)
    python "robust facenet.py" evaluate    # original vs fine-tuned on the untouched TEST people

Honest-evaluation rules built in:
  * Train people (LFW, 10+ photos each), validation people and test people are three DIFFERENT
    sets of identities. The model never sees a test person, in any form.
  * Epoch and threshold are chosen on validation only. The test set is used once, at the end.
  * Only 8 filters are used in training ("seen"); 7 are held back ("unseen") to test whether the
    robustness generalises to attacks the model never trained on.
  * Our own team photos are a second, real-world test (never used in training).

How it learns (two losses, added together):
  1. CosFace identity loss: tell the 158 training people apart, even through a filter.
  2. Consistency loss: the FILTERED face's embedding should match the ORIGINAL model's embedding
     of the CLEAN face. This teaches "ignore the filter" while keeping FaceNet's embedding space,
     so galleries built from clean photos keep working.
Only the last blocks (repeat_3, block8, last_linear, last_bn) are trained; the rest stays frozen.
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import facekit as fk
import filters

CACHE = fk.DEFAULT_DATA / "lfw cache"
INDEX = CACHE / "lfw index.npz"
OUT = fk.RESULTS_DIR / "robust facenet"
WEIGHTS = fk.MODELS_DIR / "facenet robust.pt"

TRAIN_FILTERS = ["sunglasses", "mask", "censor", "cap", "beard", "blur", "night", "glitch"]
UNSEEN_FILTERS = ["pixelate", "dog", "clown", "bigeyes", "beauty", "cartoon", "vintage"]
VAL_FILTERS = ["none", "sunglasses", "mask", "censor", "blur"]  # all clean or SEEN, never unseen
TRAINABLE = ("repeat_3", "block8", "last_linear", "last_bn")
SEED = 0
MARGIN, SIZE = 14, 160


def lfw_root() -> Path:
    from sklearn.datasets import get_data_home
    return Path(get_data_home()) / "lfw_home" / "lfw_funneled"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- image helpers
def crop160(img, box):
    """MTCNN-style crop (same margin as facekit.facenet_crop) -> 160x160 BGR uint8."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    mx, my = MARGIN * (x2 - x1) / (SIZE - MARGIN), MARGIN * (y2 - y1) / (SIZE - MARGIN)
    x1, y1 = int(max(x1 - mx / 2, 0)), int(max(y1 - my / 2, 0))
    x2, y2 = int(min(x2 + mx / 2, W)), int(min(y2 + my / 2, H))
    return cv2.resize(img[y1:max(y2, y1 + 2), x1:max(x2, x1 + 2)], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def geom_of(box, lm):
    return filters.FaceGeom.from_face(fk.Face(tuple(int(v) for v in box), 1.0, np.asarray(lm, np.float32)))


def view(img, box, lm, fname):
    """The face as the model sees it with filter `fname` on (the crop box comes from the clean photo,
    so we measure the RECOGNIZER's robustness, not the detector's)."""
    if fname != "none":
        img = filters.apply(fname, img, geom_of(box, lm))
    return crop160(img, box)


def to_batch(crops, dev):
    a = np.stack([np.ascontiguousarray(c[..., ::-1]) for c in crops]).astype(np.float32)
    return (torch.from_numpy(a).permute(0, 3, 1, 2).to(dev) - 127.5) / 128.0


@torch.no_grad()
def embed(model, crops, dev, bs=256):
    model.eval()
    out = []
    for s in range(0, len(crops), bs):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            e = model(to_batch(crops[s:s + bs], dev))
        out.append(F.normalize(e.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def load_model(robust, dev):
    from facenet_pytorch import InceptionResnetV1
    m = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
    if robust:
        ck = torch.load(WEIGHTS, map_location=dev)
        m.load_state_dict(ck["state_dict"])
    return m


def best_threshold(scores, labels):
    """Threshold with the highest accuracy (chosen on VALIDATION pairs only)."""
    order = np.argsort(scores)
    s, y = scores[order], labels[order]
    pos_above = y[::-1].cumsum()[::-1]  # positives at or above each cut
    neg_below = np.concatenate([[0], (1 - y).cumsum()[:-1]])
    acc = (pos_above + neg_below) / len(y)
    k = int(np.argmax(acc))
    return float(s[k]), float(acc[k])


def pair_scores(ref_emb, probe_emb, pos, pairs):
    a = ref_emb[[pos[i] for i in pairs[:, 0]]]
    b = probe_emb[[pos[i] for i in pairs[:, 1]]]
    return (a * b).sum(1)


# --------------------------------------------------------------------------- 1. prepare
def prepare(args):
    from facenet_pytorch import MTCNN
    root = lfw_root()
    if not root.exists():
        raise SystemExit(f"LFW not found at {root}. Download it first (scikit-learn fetch_lfw_people).")
    dev = device()
    items = []
    for p in sorted(os.listdir(root)):
        if (root / p).is_dir():
            files = sorted(f for f in os.listdir(root / p) if f.endswith(".jpg"))
            if len(files) >= 2:
                items += [(p, f"{p}/{f}") for f in files]
    n = len(items)
    print(f"{n} LFW photos of people with 2+ photos")
    yunet = fk.YuNetDetector(score_threshold=0.5)
    mtcnn = MTCNN(keep_all=True, device=dev)
    boxes = np.zeros((n, 4), np.float32)
    lms = np.zeros((n, 5, 2), np.float32)
    ok = np.zeros(n, bool)
    t0 = time.time()
    for s in range(0, n, 64):
        batch = items[s:s + 64]
        imgs = [cv2.imread(str(root / rel)) for _, rel in batch]
        mb, _ = mtcnn.detect([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs])
        for j, im in enumerate(imgs):
            faces = yunet.detect(im)
            if not faces:
                continue
            c = np.array([im.shape[1] / 2, im.shape[0] / 2])
            ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])  # noqa: E731
            f = min(faces, key=lambda f: np.linalg.norm(ctr(f.box) - c))  # LFW faces are centred
            box = np.array(f.box, np.float32)
            if mb[j] is not None and len(mb[j]):
                k = int(np.argmin([np.linalg.norm(ctr(b) - c) for b in mb[j]]))
                box = np.asarray(mb[j][k], np.float32)
            boxes[s + j], lms[s + j], ok[s + j] = box, f.landmarks, True
        if (s // 64) % 20 == 0:
            print(f"  {s + len(batch)}/{n} ({time.time() - t0:.0f}s)")

    persons = np.array([p for p, _ in items])
    rel = np.array([r for _, r in items])
    uniq, counts = np.unique(persons[ok], return_counts=True)
    cnt = dict(zip(uniq, counts))
    train_people = sorted(p for p, c in cnt.items() if c >= 10)
    rest = sorted(p for p, c in cnt.items() if 2 <= c < 10)
    rng = np.random.default_rng(SEED)
    rng.shuffle(rest)
    val_people, test_people = sorted(rest[:len(rest) // 2]), sorted(rest[len(rest) // 2:])

    def make_pairs(people):
        ids_by = {p: np.where((persons == p) & ok)[0] for p in people}
        gen = []
        for p, ids in ids_by.items():
            combos = [(int(a), int(b)) for ai, a in enumerate(ids) for b in ids[ai + 1:]]
            rng.shuffle(combos)
            gen += combos[:2]
        pool = np.concatenate(list(ids_by.values()))
        imp = set()
        while len(imp) < len(gen):
            a, b = rng.choice(pool, 2, replace=False)
            if persons[a] != persons[b]:
                imp.add((int(a), int(b)))
        return np.array([(a, b, 1) for a, b in gen] + [(a, b, 0) for a, b in sorted(imp)], np.int64)

    val_pairs, test_pairs = make_pairs(val_people), make_pairs(test_people)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(INDEX, rel=rel, persons=persons, boxes=boxes, lms=lms, ok=ok,
             train_people=np.array(train_people), val_people=np.array(val_people),
             test_people=np.array(test_people), val_pairs=val_pairs, test_pairs=test_pairs)
    n_train = int(np.sum(ok & np.isin(persons, train_people)))
    print(f"faces found: {ok.sum()}/{n}")
    print(f"TRAIN: {len(train_people)} people, {n_train} photos")
    print(f"VAL:   {len(val_people)} people, {len(val_pairs)} pairs | TEST: {len(test_people)} people, "
          f"{len(test_pairs)} pairs (half same-person, half different)")
    print(f"overlap between splits: {len(set(train_people) & set(val_people) | set(train_people) & set(test_people) | set(val_people) & set(test_people))} people")


# --------------------------------------------------------------------------- 2. train
class CosFace(nn.Module):
    """Large-margin cosine softmax: s * (cos(theta) - m) for the true class."""

    def __init__(self, protos, s=30.0, m=0.25):
        super().__init__()
        self.W = nn.Parameter(protos.clone())
        self.s, self.m = s, m

    def forward(self, e, y):
        cos = e @ F.normalize(self.W, dim=1).t()
        return self.s * (cos - self.m * F.one_hot(y, cos.shape[1]))


def train(args):
    from sklearn.metrics import roc_auc_score
    idx = np.load(INDEX)
    rel, persons, boxes, lms, ok = idx["rel"], idx["persons"], idx["boxes"], idx["lms"], idx["ok"]
    root, dev = lfw_root(), device()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    train_people = list(idx["train_people"])
    cls = {p: i for i, p in enumerate(train_people)}
    tr = np.where(ok & np.isin(persons, train_people))[0]
    labels = np.array([cls[persons[i]] for i in tr])
    print(f"Loading {len(tr)} training photos of {len(train_people)} people...")
    imgs = {int(i): cv2.imread(str(root / rel[i])) for i in tr}

    val_pairs = idx["val_pairs"]
    val_ids = np.unique(val_pairs[:, :2])
    vpos = {int(i): k for k, i in enumerate(val_ids)}
    vimgs = {int(i): cv2.imread(str(root / rel[i])) for i in val_ids}
    print(f"Preparing validation views ({len(val_ids)} photos x {len(VAL_FILTERS)} conditions)...")
    vcrops = {f: [view(vimgs[int(i)], boxes[i], lms[i], f) for i in val_ids] for f in VAL_FILTERS}

    def validate(model):
        clean = embed(model, vcrops["none"], dev)
        aucs = {}
        for f in VAL_FILTERS:
            pe = clean if f == "none" else embed(model, vcrops[f], dev)
            aucs[f] = float(roc_auc_score(val_pairs[:, 2], pair_scores(clean, pe, vpos, val_pairs)))
        return aucs

    student, teacher = load_model(False, dev), load_model(False, dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    for n, p in student.named_parameters():
        p.requires_grad_(n.startswith(TRAINABLE))

    base = validate(student)
    print("validation AUC, original FaceNet: " + "  ".join(f"{k} {v:.3f}" for k, v in base.items()))

    # class prototypes from the original model -> stable start for the CosFace head
    clean_emb = embed(teacher, [crop160(imgs[int(i)], boxes[i]) for i in tr], dev)
    protos = torch.zeros(len(train_people), 512)
    for c in range(len(train_people)):
        protos[c] = torch.from_numpy(clean_emb[labels == c].mean(0))
    head = CosFace(F.normalize(protos, dim=1)).to(dev)

    trainable = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": trainable, "lr": args.lr}, {"params": head.parameters(), "lr": args.lr * 10}],
                            weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10], total_steps=steps,
                                                pct_start=0.15)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    auto = lambda: torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")  # noqa: E731

    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "training log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["epoch", "loss", "identity_loss", "consistency_loss", "seconds"] +
                                [f"val_auc_{f}" for f in VAL_FILTERS] + ["val_score"])
        csv.writer(fh).writerow([0, "", "", "", 0] + [f"{base[f]:.4f}" for f in VAL_FILTERS] +
                                [f"{np.mean(list(base.values())):.4f}"])

    best, best_epoch = np.mean(list(base.values())), 0
    torch.save({"state_dict": student.state_dict(), "epoch": 0}, WEIGHTS)  # fallback: unchanged model
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        student.train()
        for name, m in student.named_children():  # frozen parts (and dropout) stay in eval mode
            if name not in ("repeat_3", "block8", "last_bn"):
                m.eval()
        perm = rng.permutation(len(tr))
        tot = ce_sum = dist_sum = 0.0
        nb = 0
        for s in range(0, len(perm), args.batch):
            bi = perm[s:s + args.batch]
            clean_c, aug_c = [], []
            for k in bi:
                i = int(tr[k])
                im = imgs[i]
                f = TRAIN_FILTERS[rng.integers(len(TRAIN_FILTERS))] if rng.random() < args.p_filter else "none"
                c = crop160(im, boxes[i])
                a = view(im, boxes[i], lms[i], f) if f != "none" else c
                if rng.random() < 0.5:
                    c, a = c[:, ::-1], a[:, ::-1]
                clean_c.append(c)
                aug_c.append(a)
            y = torch.from_numpy(labels[bi]).to(dev)
            with torch.no_grad(), auto():
                t = F.normalize(teacher(to_batch(clean_c, dev)).float(), dim=1)
            with auto():
                e = student(to_batch(aug_c, dev))
            e = F.normalize(e.float(), dim=1)
            ce = F.cross_entropy(head(e, y), y)
            dist = (1 - (e * t).sum(1)).mean()
            loss = ce + args.lam * dist
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, ce_sum, dist_sum, nb = tot + loss.item(), ce_sum + ce.item(), dist_sum + dist.item(), nb + 1
        aucs = validate(student)
        score = float(np.mean(list(aucs.values())))
        secs = time.time() - t0
        print(f"epoch {ep:2d}  loss {tot / nb:.3f} (identity {ce_sum / nb:.3f}, consistency {dist_sum / nb:.3f})  "
              + "  ".join(f"{k} {v:.3f}" for k, v in aucs.items()) + f"  | val {score:.4f}  {secs:.0f}s"
              + ("  <- best" if score > best else ""))
        with open(log_path, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([ep, f"{tot / nb:.4f}", f"{ce_sum / nb:.4f}", f"{dist_sum / nb:.4f}", f"{secs:.0f}"]
                                    + [f"{aucs[f]:.4f}" for f in VAL_FILTERS] + [f"{score:.4f}"])
        if score > best:
            best, best_epoch = score, ep
            torch.save({"state_dict": student.state_dict(), "epoch": ep}, WEIGHTS)

    # decision threshold for the chosen model, from VALIDATION clean pairs
    chosen = load_model(True, dev)
    clean = embed(chosen, vcrops["none"], dev)
    thr, acc = best_threshold(pair_scores(clean, clean, vpos, val_pairs), val_pairs[:, 2])
    ck = torch.load(WEIGHTS, map_location="cpu")
    ck.update(threshold=thr, train_filters=TRAIN_FILTERS, val_score=best)
    torch.save(ck, WEIGHTS)
    print(f"\nBest epoch: {best_epoch} (validation score {best:.4f}). Threshold {thr:.3f} "
          f"(validation accuracy {acc:.1%}). Saved {WEIGHTS}")


# --------------------------------------------------------------------------- 3. evaluate
def evaluate(args):
    from sklearn.metrics import roc_auc_score
    if not WEIGHTS.exists():
        raise SystemExit("No fine-tuned weights yet - run the train step first.")
    idx = np.load(INDEX)
    rel, persons, boxes, lms = idx["rel"], idx["persons"], idx["boxes"], idx["lms"]
    root, dev = lfw_root(), device()
    models = {"Original FaceNet": load_model(False, dev), "Fine-tuned FaceNet": load_model(True, dev)}

    # thresholds for BOTH models from validation clean pairs (same rule for each)
    val_pairs = idx["val_pairs"]
    val_ids = np.unique(val_pairs[:, :2])
    vpos = {int(i): k for k, i in enumerate(val_ids)}
    vclean = [crop160(cv2.imread(str(root / rel[i])), boxes[i]) for i in val_ids]
    thr = {}
    for name, m in models.items():
        e = embed(m, vclean, dev)
        thr[name], _ = best_threshold(pair_scores(e, e, vpos, val_pairs), val_pairs[:, 2])

    test_pairs = idx["test_pairs"]
    test_ids = np.unique(test_pairs[:, :2])
    tpos = {int(i): k for k, i in enumerate(test_ids)}
    timgs = {int(i): cv2.imread(str(root / rel[i])) for i in test_ids}
    clean_crops = [crop160(timgs[int(i)], boxes[i]) for i in test_ids]
    ref = {name: embed(m, clean_crops, dev) for name, m in models.items()}
    y = test_pairs[:, 2]
    rows = []
    boot_rng = np.random.default_rng(1)
    boot_idx = boot_rng.integers(0, len(y), (2000, len(y)))  # same resamples for every condition
    print(f"\nTEST: {len(np.unique(persons[test_ids]))} people never seen in training, {len(test_pairs)} pairs")
    print(f"{'condition':12s} {'kind':7s} | {'orig acc':>8s} {'tuned acc':>9s} {'change':>7s} {'95% CI':>15s} | "
          f"{'orig AUC':>8s} {'tuned AUC':>9s}")
    for f in ["none"] + TRAIN_FILTERS + UNSEEN_FILTERS:
        crops = clean_crops if f == "none" else [view(timgs[int(i)], boxes[i], lms[i], f) for i in test_ids]
        res, correct = {}, {}
        for name, m in models.items():
            pe = ref[name] if f == "none" else embed(m, crops, dev)
            sc = pair_scores(ref[name], pe, tpos, test_pairs)
            correct[name] = ((sc >= thr[name]) == y).astype(np.float64)
            res[name] = (float(correct[name].mean()), float(roc_auc_score(y, sc)))
        # paired bootstrap: 95% interval for (fine-tuned accuracy - original accuracy)
        d = correct["Fine-tuned FaceNet"] - correct["Original FaceNet"]
        lo, hi = np.percentile(d[boot_idx].mean(1), [2.5, 97.5])
        kind = "clean" if f == "none" else ("seen" if f in TRAIN_FILTERS else "unseen")
        rows.append([f, kind, *res["Original FaceNet"], *res["Fine-tuned FaceNet"], float(lo), float(hi)])
        sig = "*" if lo > 0 or hi < 0 else " "
        print(f"{filters.FILTERS[f][0]:12s} {kind:7s} | {res['Original FaceNet'][0]:8.1%} {res['Fine-tuned FaceNet'][0]:9.1%} "
              f"{(res['Fine-tuned FaceNet'][0] - res['Original FaceNet'][0]) * 100:+6.1f}{sig} "
              f"[{lo * 100:+5.1f}, {hi * 100:+5.1f}] | {res['Original FaceNet'][1]:8.3f} {res['Fine-tuned FaceNet'][1]:9.3f}")
    print("* = the 95% interval excludes zero (a real difference, not noise)")

    team = team_photo_test(models, thr, dev)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H-%M")
    with open(OUT / f"test results {stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filter", "kind", "original_accuracy", "original_auc", "finetuned_accuracy", "finetuned_auc",
                    "change_ci95_low", "change_ci95_high"])
        w.writerows(rows)
    with open(OUT / f"team photos {stamp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filter", "kind", "original_recognised", "finetuned_recognised", "photos"])
        w.writerows(team)
    make_chart(rows, len(test_pairs), OUT / f"chart {stamp}.png")
    print(f"\nThresholds (from validation): " + ", ".join(f"{k} {v:.3f}" for k, v in thr.items()))
    print(f"Saved to {OUT}")


@torch.no_grad()
def team_photo_test(models, thr, dev):
    """Our own photos: does the fine-tuned model still recognise Jad / lea through each filter?"""
    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(keep_all=True, device=dev)
    yunet = fk.YuNetDetector()

    def locate(img):
        b, _ = mtcnn.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        f = fk.largest(yunet.detect(img))
        if b is None or f is None:
            return None
        k = int(np.argmax([(x[2] - x[0]) * (x[3] - x[1]) for x in b]))
        return b[k], f.landmarks

    people = [p.name for p in sorted((fk.DEFAULT_DATA / "enrolled").iterdir()) if p.is_dir()]
    gallery = {name: {} for name in models}
    for person in people:
        crops = []
        for path in fk.list_images(fk.DEFAULT_DATA / "enrolled" / person):
            img = cv2.imread(str(path))
            loc = locate(img)
            if loc:
                crops.append(crop160(img, loc[0]))
        for name, m in models.items():
            e = embed(m, crops, dev).mean(0)
            gallery[name][person] = e / np.linalg.norm(e)
    probes = [(p, cv2.imread(str(path))) for p in people for path in fk.list_images(fk.DEFAULT_DATA / "probes" / p)]
    probes = [(p, img, locate(img)) for p, img in probes]
    probes = [x for x in probes if x[2]]
    rows = []
    print(f"\nOUR PHOTOS: {len(probes)} held-out photos of {', '.join(people)} (never used in training)")
    for f in ["none"] + TRAIN_FILTERS + UNSEEN_FILTERS:
        crops = [view(img, loc[0], loc[1], f) for _, img, loc in probes]
        hits = {}
        for name, m in models.items():
            e = embed(m, crops, dev)
            names = list(gallery[name])
            G = np.stack([gallery[name][n] for n in names])
            sc = e @ G.T
            pred = [names[j] if sc[i, j] >= thr[name] else "unknown" for i, j in enumerate(sc.argmax(1))]
            hits[name] = sum(pr == p for pr, (p, _, _) in zip(pred, probes))
        kind = "clean" if f == "none" else ("seen" if f in TRAIN_FILTERS else "unseen")
        rows.append([f, kind, hits["Original FaceNet"], hits["Fine-tuned FaceNet"], len(probes)])
        print(f"  {filters.FILTERS[f][0]:12s} {kind:7s}  original {hits['Original FaceNet']:2d}/{len(probes)}   "
              f"fine-tuned {hits['Fine-tuned FaceNet']:2d}/{len(probes)}")
    return rows


# --------------------------------------------------------------------------- chart
def make_chart(rows, n_pairs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    ORIG, TUNED = "#9a9893", "#2a78d6"
    order = [r for r in rows if r[1] == "clean"] + sorted([r for r in rows if r[1] == "seen"], key=lambda r: r[2]) + \
        sorted([r for r in rows if r[1] == "unseen"], key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(10.5, 0.46 * len(order) + 2.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ys, labels, y = [], [], 0
    prev = None
    for r in order:
        if prev is not None and r[1] != prev:
            y += 0.7
        ys.append(y)
        labels.append(filters.FILTERS[r[0]][0])
        prev = r[1]
        y += 1
    for yy, r in zip(ys, order):
        o, t = r[2] * 100, r[4] * 100
        ax.plot([o, t], [yy, yy], color="#c9c7c1", lw=2, zorder=1)
        ax.scatter([o], [yy], s=70, color=ORIG, zorder=2, edgecolor=SURFACE, linewidth=2)
        ax.scatter([t], [yy], s=70, color=TUNED, zorder=3, edgecolor=SURFACE, linewidth=2)
        d = t - o
        real = r[6] > 0 or r[7] < 0  # 95% interval excludes zero
        ax.text(max(o, t) + 1.2, yy, f"{d:+.1f}" + (" *" if real else ""), va="center", fontsize=9,
                color=INK if real else INK2, fontweight="bold" if real else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=10, color=INK)
    ax.invert_yaxis()
    groups = [("Clean", "clean"), ("Seen in training", "seen"), ("Never seen in training", "unseen")]
    for title, kind in groups:
        yy = [y for y, r in zip(ys, order) if r[1] == kind]
        if yy:
            ax.text(-0.02, min(yy) - 0.75, title.upper(), transform=ax.get_yaxis_transform(), ha="right",
                    fontsize=8.5, color=INK2, fontweight="bold")
    lo = min(min(r[2], r[4]) for r in order) * 100
    ax.set_xlim(max(0, lo - 6), 104)
    ax.set_xlabel("Verification accuracy on unseen people (%)", fontsize=10, color=INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="x", color=GRID, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.scatter([], [], s=70, color=ORIG, label="Original FaceNet")
    ax.scatter([], [], s=70, color=TUNED, label="Fine-tuned FaceNet (ours)")
    ax.legend(frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.suptitle("Fine-tuning FaceNet against filters", x=0.02, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.02, 0.935, f"LFW test people never seen in training · {n_pairs} pairs · number = change in points, "
                          f"* = real (95% interval excludes zero)", fontsize=9.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "evaluate"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=4.0, help="weight of the consistency loss")
    ap.add_argument("--p-filter", dest="p_filter", type=float, default=0.75, help="chance a training photo gets a filter")
    a = ap.parse_args()
    {"prepare": prepare, "train": train, "evaluate": evaluate}[a.step](a)
