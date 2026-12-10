"""Capture and score physical test photos with identical inputs for both fallback settings."""
import argparse
import csv
from copy import copy
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import cv2

import facekit as fk


def score_capture(system, frame, participant):
    raw = system.analyze(frame, detect_width=640)
    fallback = {name: copy(result) for name, result in raw.items()}
    system.apply_fallback(frame, fallback)
    row = {f'{name}_detected': int(raw[name].detected) for name in fk.DETECTORS}
    for mode, results in [('baseline', raw), ('fallback', fallback)]:
        verdict, _ = fk.verdict(results)
        row[f'{mode}_verdict'] = verdict
        row[f'{mode}_correct'] = int(verdict.partition('  -  ')[0] == participant)
        for name in fk.RECOGNIZERS:
            result = results[name]
            row[f'{mode}_{name}_prediction'] = result.identity
            row[f'{mode}_{name}_score'] = f'{result.score:.4f}'
            row[f'{mode}_{name}_via'] = result.via or ''
    return row


def write_summary(session):
    with (session / 'results.csv').open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source))
    total = len(rows)
    lines = [f'Participant: {rows[0]["participant"]}', f'Condition: {rows[0]["condition"]}',
             f'Photos: {total}', '', 'Detectors (face found)']
    for name in fk.DETECTORS:
        found = sum(int(row[f'{name}_detected']) for row in rows)
        lines.append(f'{name}: {found}/{total} ({found / total:.0%})')
    for mode in ('baseline', 'fallback'):
        lines += ['', f'{mode.capitalize()} (correct / wrong name / unknown / no face)']
        for name in fk.RECOGNIZERS:
            predictions = [row[f'{mode}_{name}_prediction'] for row in rows]
            correct = sum(prediction == row['participant'] for prediction, row in zip(predictions, rows))
            unknown = predictions.count('unknown') + predictions.count('not enrolled')
            missed = predictions.count('no face')
            wrong = total - correct - unknown - missed
            lines.append(f'{name}: {correct} / {wrong} / {unknown} / {missed}')
        correct = sum(int(row[f'{mode}_correct']) for row in rows)
        lines.append(f'Combined correct: {correct}/{total} ({correct / total:.0%})')
    (session / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--person', required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--camera', default=fk.DEFAULT_CAMERA)
    args = parser.parse_args()

    system = fk.FaceSystem()
    if args.person not in system.people:
        parser.error(f'{args.person} has no enrolled profile')
    cap = fk.open_camera(args.camera)
    folder = fk.RESULTS_DIR / 'physical tests'
    window = 'Physical test'
    session = None
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit('Camera read failed')
            preview = cv2.flip(frame, 1)
            cv2.putText(preview, f'{args.person} | {args.condition} | {count} saved | SPACE capture, Q quit',
                        (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 255, 255), 2)
            cv2.imshow(window, fk.resize_max(preview, 1280))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key != ord(' '):
                continue
            photo = f'capture-{count + 1:03d}.png'
            row = {'participant': args.person, 'condition': args.condition, 'photo': photo,
                   **score_capture(system, frame, args.person)}
            if session is None:
                folder.mkdir(parents=True, exist_ok=True)
                session = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=folder))
            path = session / photo
            if not cv2.imwrite(str(path), frame):
                raise OSError(f'Could not save {path}')
            with (session / 'results.csv').open('a', encoding='utf-8', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=list(row))
                if count == 0:
                    writer.writeheader()
                writer.writerow(row)
            count += 1
            write_summary(session)
            print(f'Saved {path} | baseline: {row["baseline_verdict"]} | fallback: {row["fallback_verdict"]}', flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
