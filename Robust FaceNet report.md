# Fine-Tuning FaceNet to Resist Filters

**EECE 490 — Machine Learning**
Jad Moharam · Omar Tabsh · Mohannad Ghorayeb

---

## Summary

Our earlier tests showed which phone-style filters fool face recognition. Here we **retrained
part of FaceNet itself** so that those filters fool it less. We fine-tuned 10.5 million of
FaceNet's 27.9 million weights on the LFW face dataset, using our own filters as training
augmentation, and tested on 761 people the model never saw.

- **Blur**, the filter that hurt FaceNet most, went from **56.3% to 70.8%** verification accuracy
  (+14.5 points, 95% interval +12.9 to +16.1).
- **6 of the 8 filters used in training** improved by a statistically real amount (+0.8 to +14.5 points).
- **Clean photos were not hurt** (98.9% → 98.7%, a change within noise).
- **It did not generalise to filters it never trained on**: 6 of 7 unseen filters showed no real
  change, and the one that did (pixelate, +0.8) is still near chance.

## 1. What we changed

FaceNet (InceptionResnetV1, pretrained on VGGFace2) turns a face into a 512-number embedding. Two
photos of the same person should give similar embeddings. A filter such as blur pushes the
embedding away from the person's clean photos, so the match fails.

We kept FaceNet's early layers frozen (they detect generic edges and textures) and retrained its
last blocks (`repeat_3`, `block8`, `last_linear`, `last_bn`): **10.5M of 27.9M parameters (38%)**.

The model is trained with two losses added together:

1. **Identity loss (CosFace).** Classify the 158 training people correctly *through* a filter,
   with a margin that forces each person's embeddings to cluster tightly
   (scale 30, margin 0.25; the class weights start from each person's average clean embedding).
2. **Consistency loss.** The embedding of a *filtered* face should match the *original* FaceNet's
   embedding of the *clean* face: `1 − cos(student(filtered), teacher(clean))`, weighted 4×.
   This teaches the network to ignore the filter while keeping its embedding space, so galleries
   built from clean photos keep working.

**Augmentation:** for each training photo, a 75% chance of one random training filter, plus
random horizontal flips.

**Training:** AdamW (learning rate 1e-4 for FaceNet, 1e-3 for the classifier head, weight decay
1e-4), one-cycle schedule, batch 64, mixed precision, 12 epochs at about 8 seconds each on an
RTX 4080 SUPER.

## 2. Data and an honest evaluation

**Dataset:** LFW (Labeled Faces in the Wild): 13,233 photos of 5,749 people, downloaded through
scikit-learn. Faces were located with MTCNN and landmarks with YuNet (found in all 9,164 photos of
people with 2+ photos).

| Split | People | Used for |
|---|---:|---|
| **Train** | 158 (people with 10+ photos), 4,324 photos | Learning the weights |
| **Validation** | 761 other people, 2,276 pairs | Choosing the epoch and the decision threshold |
| **Test** | 761 more people, 2,254 pairs | The final numbers, used once |

- The three splits share **zero** people.
- Each split's pairs are half "same person" and half "different person". The test asks:
  is this filtered photo the same person as this clean one?
- **Seen vs. unseen filters:** only 8 filters were used in training (sunglasses, face mask,
  eye bar, cap, beard, blur, night, glitch). The other 7 (pixelate, dog, clown, big eyes,
  beauty, cartoon, vintage) were never used in training or in choosing the model.
- The epoch was chosen by the average validation AUC on clean photos plus 4 seen filters. The
  best was epoch 12; the score was still rising slightly, so longer training might help further.
- **Thresholds** were chosen on validation for each model the same way: original 0.385,
  fine-tuned 0.378.
- **Confidence intervals:** a paired bootstrap (2,000 resamples of the test pairs) gives a 95%
  interval for each change. A change only counts as real if its interval excludes zero.
- The face crop comes from the clean photo, so these numbers measure the **recognizer** alone,
  not the detector.

## 3. Results on unseen people

![Original vs fine-tuned FaceNet](results/robust%20facenet/chart%202026-12-01%2019-02.png)

| Filter | Trained on it? | Original | Fine-tuned | Change | 95% interval |
|---|---|---:|---:|---:|---|
| No filter | — | 98.9% | 98.7% | −0.3 | −0.7 to +0.1 |
| **Blur face** | yes | 56.3% | **70.8%** | **+14.5** | **+12.9 to +16.1** |
| **Sunglasses** | yes | 94.0% | **97.2%** | **+3.2** | **+2.4 to +4.1** |
| **Glitch** | yes | 91.1% | **93.8%** | **+2.7** | **+1.7 to +3.6** |
| **Eye bar** | yes | 93.7% | **95.3%** | **+1.6** | **+0.7 to +2.6** |
| **Face mask** | yes | 94.0% | **95.4%** | **+1.5** | **+0.6 to +2.3** |
| **Beard** | yes | 97.6% | **98.3%** | **+0.8** | **+0.3 to +1.2** |
| Cap | yes | 97.9% | 98.3% | +0.4 | −0.2 to +1.0 |
| Night | yes | 96.5% | 96.4% | −0.1 | −0.8 to +0.6 |
| Pixelate | **no** | 50.8% | 51.7% | +0.8 | +0.2 to +1.6 |
| Cartoon | **no** | 74.7% | 75.5% | +0.8 | −0.3 to +1.8 |
| Big eyes | **no** | 94.3% | 95.0% | +0.7 | −0.1 to +1.6 |
| Clown | **no** | 96.8% | 97.1% | +0.3 | −0.3 to +0.9 |
| Dog | **no** | 96.9% | 96.9% | +0.0 | −0.6 to +0.7 |
| Vintage | **no** | 98.6% | 98.5% | −0.1 | −0.5 to +0.2 |
| Beauty | **no** | 98.8% | 98.6% | −0.2 | −0.6 to +0.3 |

Bold rows are real changes. Accuracy is at each model's validation threshold, where 50% is chance.
AUC scores, the threshold-free measure, are in `results\robust facenet\test results ….csv`;
blur went from 0.760 to 0.922.

## 4. Results on our own photos

The same comparison on our team's 30 held-out photos (Jad and lea; never used in training).
Galleries were rebuilt from the enrolled photos with each model.

| Filter | Original | Fine-tuned |
|---|---:|---:|
| Blur face | 6 / 30 | **11 / 30** |
| Glitch | 25 / 30 | 26 / 30 |
| Face mask | 29 / 30 | 27 / 30 |
| Dog | 29 / 30 | 27 / 30 |
| Cartoon | 29 / 30 | 27 / 30 |
| Beard, night | 30 / 30 | 29 / 30 |
| No filter, sunglasses, eye bar, cap, clown, big eyes, beauty, vintage | 30 / 30 | 30 / 30 |
| Pixelate | 4 / 30 | 4 / 30 |

Blur nearly doubles, matching the LFW result. A few filters lose 1–2 photos; with only 30 photos
and 2 people, differences that small can't be separated from noise. The LFW test, with 2,254
pairs, is the reliable measure.

## 5. What we learned

1. **Fine-tuning works on the attacks it practised.** The clearest gain is blur (+14.5 points),
   which destroys the most detail and had the most room to improve.
2. **It does not transfer to new attacks.** Training on blur did not teach it to handle pixelate,
   even though both remove detail. Robustness learned this way is specific to the augmentations
   used, so a defender has to anticipate the attack.
3. **Some filters can't be fixed by a better recognizer.** Pixelate stays near chance: the
   identifying information is gone from the image, so no model can recover it.
4. **The bigger weakness is the detector.** Given the correct face position, the original
   FaceNet already handles sunglasses, masks and eye bars well (93–94%). In our live filter test
   those filters hurt mostly because MTCNN **lost the face**. Making the detector robust is the
   natural next step.
5. **No cost on clean photos:** accuracy without filters stayed within noise (−0.3 points).

## 6. Limitations

- One training run with one random seed; we didn't measure run-to-run variation.
- Hyperparameters (loss weight, learning rate, which layers to unfreeze) were set once, not searched.
- LFW photos are mostly front-facing celebrity photos, which differ from webcam frames.
- Only 158 training identities; larger datasets (e.g. CASIA-WebFace) would likely help.
- The filters are drawn onto photos, not physical disguises.

## 7. Using it and reproducing it

- **In the app:** tick **"Use our fine-tuned FaceNet"** before starting the live view or the
  filter test. From the command line, add `--robust-facenet`. The weights are
  `models\facenet robust.pt` (107 MB).
- **Reproduce** (about 10 minutes on the GPU, plus a 233 MB LFW download the first time):

```powershell
.\.venv\Scripts\python.exe -W ignore "robust facenet.py" prepare
```

```powershell
.\.venv\Scripts\python.exe -W ignore "robust facenet.py" train
```

```powershell
.\.venv\Scripts\python.exe -W ignore "robust facenet.py" evaluate
```

Outputs go to `results\robust facenet\`: `training log.csv`, `test results ….csv` (with the
confidence intervals), `team photos ….csv` and the chart.
