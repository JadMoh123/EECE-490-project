# A Learned Reliability Gate for Face Recognition

**EECE 490 — Machine Learning**
Jad Moharam · Omar Tabsh · Mohannad Ghorayeb

---

## Abstract

We built a real-time face-recognition system that runs several widely used models, and we
studied how to *falsify* it with physical disguises and digital filters. This report covers the
machine-learning contribution: a **reliability gate** — a trained classifier that decides *when
to trust* a face match — and a fair comparison against the rule-based **majority vote** the
system used before. On held-out photos, evaluated with photo-grouped cross-validation, a
logistic-regression gate raised accuracy from **93.2% to 98.2%** and, most importantly, cut the
**false-accept rate from 4.4% to 1.5%** (the error where the system trusts a wrong or
unauthorised identity). We also report, honestly, the limits of this result: it is trained and
tested on only two enrolled identities, so the headline numbers are optimistic and the simple
vote remains an attractive baseline where no training data or labelled trials are available.

## 1. Problem

A face recognizer outputs, for a detected face, the most similar enrolled identity and a
similarity score. A deployed system must then make a **decision**: accept this identity, or
reject it as unknown. The cost of the two errors is very different:

- **False accept** — trusting a wrong identity (a disguise read as the wrong person, or a
  stranger matched to an enrolled name). This is the security-critical error.
- **False reject** — refusing a correct identity (common when a filter lowers the score, or the
  three recognizers disagree). This is a usability cost.

The system originally made this decision with a **majority vote**: accept a name only if a
majority of the recognizers that see a face agree on it and each is above its own fixed
similarity threshold. The fixed thresholds are hand-set and treat every recognizer's score the
same way. Our hypothesis: a model that *learns* how to combine the scores — especially the
**margin** between the best and second-best match — can make this accept/reject decision more
reliably, at no extra runtime cost.

## 2. Data

No new photos were collected. We reuse the project's assets: the enrolled galleries, the 15
**held-out** probe photos per person (never used to build the gallery), and the 15 digital
filters from `filters.py` (sunglasses, mask, eye bar, cap, beard, stickers, blur, pixelate,
cartoon, night, etc.), which act as controlled, repeatable "attacks".

Each **trial** is one probe photo under one filter, scored against a gallery. We construct two
kinds, which together give the gate both things it must learn to separate:

| Trial type | Gallery | Correct decision | How made |
|---|---|---|---|
| **Genuine** | the person **is** enrolled | accept — *but only if the proposed name is actually them* | full gallery |
| **Impostor** | the person is **removed** from the gallery | reject — any accepted name is a false accept | leave-one-person-out |

This yields **960 trials** (2 people × 15 photos × 16 filter states × 2 gallery configurations):
**437 should-accept** and **523 should-reject**. The leave-one-person-out construction is a
standard open-set protocol: it manufactures genuine "stranger" cases from the data we have,
without enrolling anyone new.

### Features (17, all from scores the system already computes)

Per recognizer (SFace, dlib, FaceNet): whether it detected a face, its top-1 score, its
**margin** (top-1 minus second-best gallery score), and its score minus its threshold.
Across recognizers: number of detectors that found a face, number of recognizers that detected,
their **agreement** (fraction sharing the proposed name), and the mean and spread of the scores.
The features are cheap — they are by-products of a normal recognition pass — so the gate adds no
measurable latency.

## 3. Method

The **proposal** (which identity is on trial) is the same for every method: the name most of the
detecting recognizers rank first. Each method then only decides **accept or reject** that
proposal, so the comparison is apples-to-apples.

- **Baseline — Majority vote:** the project's existing rule, no training.
- **Reliability gate — Logistic regression:** linear model on the 17 features, class-balanced.
  Chosen as the primary model because it is simple, fast, and its weights are readable.
- **Reliability gate — Decision tree (depth 3):** a second, non-linear model for comparison.

**Evaluation.** We use **GroupKFold** cross-validation with the group set to the source photo, so
all 16 filtered versions of a photo stay together — a photo never appears in both training and
test. Every reported number is computed on held-out folds. We report accuracy, balanced
accuracy, false-accept rate (over should-reject trials) and false-reject rate (over should-accept
trials).

## 4. Results

**Held-out comparison (photo-grouped cross-validation, 960 trials):**

| Method | Accuracy | False accept ↓ | False reject ↓ | Balanced acc. |
|---|---:|---:|---:|---:|
| Majority vote (baseline) | 93.2% | 4.4% | 9.6% | 93.0% |
| **Logistic regression (gate)** | **98.2%** | **1.5%** | **2.1%** | **98.2%** |
| Decision tree (depth 3) | 97.7% | 1.9% | 2.7% | 97.7% |

![Comparison chart](results/reliability%20gate/chart%202026-12-01%2018-00.png)

The learned gate beats the vote on **every** metric. The gain that matters most for a security
system is the **false-accept rate, which drops from 4.4% to 1.5%** — roughly a third of the
baseline's rate.

**Breakdown by trial type** (held-out accuracy):

| | Majority vote | Logistic gate |
|---|---:|---:|
| Genuine trials (480) | 91.0% | 96.5% |
| Impostor trials (480) | 95.4% | 100% |
| Impostor false-accepts | 4.6% | 0% |
| Clean photos, no filter (32) | 95.0% | 100% |

**What the gate learned.** The largest positive (accept-pushing) weights are `sface_margin` and
`facenet_margin` — the gap between the best and second-best match. This is the signal the fixed
thresholds throw away: the vote asks only "is the top score above a line?", while the gate asks
"is the top match *clearly* ahead of the runner-up?". A confident, well-separated match is
trusted; a match that barely edges out another identity is not. `dlib_det` carries a negative
weight — when dlib's weaker HOG detector fires it is a mild reason for caution — consistent with
our earlier finding that dlib is the least reliable of the three recognizers.

## 5. Honest limitations (where the simple method is still attractive)

The headline numbers should not be oversold:

1. **Only two identities.** Impostor rejection reaching 100% is almost certainly optimistic;
   telling two people apart is far easier than telling hundreds apart. With more enrolled people
   the false-accept rate of *both* methods would rise, and the gap could narrow. This is the
   single biggest caveat and the clearest next experiment (enroll 5–10 people and re-run).
2. **The vote needs no training data and no labelled trials.** It is a fixed rule that works the
   moment the system is installed; the gate needs a labelled set of genuine and impostor trials,
   which a real deployment may not have. Where that data is unavailable, the vote is the sensible
   default.
3. **On clean, unfiltered photos the vote is already strong** (95%), so much of the gate's
   advantage comes from the hard, disguised cases. If a deployment never sees disguises, the
   simpler rule is close.
4. **The filters are a proxy for real disguises.** They are consistent and repeatable (good for a
   controlled experiment) but are drawn on, not worn, so they do not perfectly match physical
   masks and sunglasses under real lighting.

The decision tree matches the logistic model closely, which suggests the signal is mostly a
simple, near-linear combination of margins — not something that needs a heavy model.

## 6. Conclusion

A lightweight, learned gate makes the accept/reject decision more reliably than a fixed
majority-vote rule, chiefly by using the **margin** between the best and second-best match, and it
cuts the security-critical false-accept error from 4.4% to 1.5% at no runtime cost. The result is
a concrete, measurable *defensive* improvement that answers the "so we can better it" half of the
project. Its main limitation — two identities — is also its clearest path forward.

## 7. Reproduce

```powershell
.\.venv\Scripts\python.exe -W ignore "reliability gate.py"
```

Writes to `results\reliability gate\`: `features ….csv` (every trial and feature),
`predictions ….csv` (per-trial accept/reject for each method), `metrics ….csv`, and the
comparison `chart ….png`. The evaluation is deterministic given the enrolled galleries.

*Methods and figures in this report were produced with the project's own code; see
`reliability gate.py`.*
