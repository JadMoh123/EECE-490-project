"""Measure blur strength, resolution, and false identifications on the saved LFW split."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path, PurePosixPath
import random
import tarfile
from tempfile import mkdtemp

import cv2
import numpy as np

import facekit as fk
from lfw_benchmark import verdict_category
from physical_test import score_capture


def unseen_photos(archive_path, enrolled, count=50):
    rng = random.Random(491)
    candidates = {}
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if (member.isfile() and len(parts) == 3 and parts[0] == 'lfw_funneled'
                    and parts[1] not in enrolled and member.name.endswith('.jpg')):
                candidates.setdefault(parts[1], []).append(member.name)
    selected = {
        rng.choice(sorted(candidates[person]))
        for person in rng.sample(sorted(candidates), count)
    }
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            if member.name in selected:
                with archive.extractfile(member) as source:
                    frame = cv2.imdecode(np.frombuffer(source.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f'Unreadable photo: {member.name}')
                path = PurePosixPath(member.name)
                yield path.parent.name, path.name, frame


def blur(frame, face, sigma):
    if face is None:
        raise ValueError('Expected YuNet to detect a face in every original probe')
    from filters import FaceGeom
    x1, y1, x2, y2 = FaceGeom.from_face(face).face_rect(frame.shape, 0.1)
    out = frame.copy()
    out[y1:y2, x1:x2] = cv2.GaussianBlur(frame[y1:y2, x1:x2], (0, 0), sigma)
    return out


def reduce_resolution(frame, width):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def run(saved, archive, directory):
    split = json.loads((saved / 'split.json').read_text(encoding='utf-8'))
    system = fk.FaceSystem(saved / 'gallery', verbose=False)
    photos = []
    for person, groups in split.items():
        for filename in groups['probes']:
            frame = cv2.imread(str(saved / 'gallery' / 'probes' / person / filename))
            if frame is None:
                raise ValueError(f'Unreadable photo: {filename}')
            face = fk.largest(system.detectors['yunet'].detect(frame))
            photos.append((person, filename, frame, face))

    report = [
        f'Existing LFW gallery: {len(split)} identities. Original probe set: {len(photos)} photos.',
        'Face blur: Gaussian sigma in pixels on the YuNet face region.',
        'Resolution: reduced width in pixels, then resized to the original dimensions for inference.',
        'Unenrolled: one original photo each from 50 identities outside the gallery, sampled with seed 491.',
        'False identification means the combined verdict assigned any enrolled name.',
        'Regular unknown, conflict, no face, and covered face are tallied separately.',
        '',
    ]

    def variants():
        yield 'Original', ((p, n, f) for p, n, f, _ in photos)
        for sigma in (1, 2, 4, 8, 12):
            yield f'Face blur sigma {sigma}', ((p, n, blur(f, face, sigma)) for p, n, f, face in photos)
        for width in (125, 64, 32):
            yield f'Resolution {width}px', ((p, n, reduce_resolution(f, width)) for p, n, f, _ in photos)
        yield 'Unenrolled', unseen_photos(archive, set(split))

    with (directory / 'trials.jsonl').open('w', encoding='utf-8') as output:
        for condition, inputs in variants():
            total = detected = 0
            modes = {mode: Counter() for mode in ('baseline', 'fallback')}
            for person, filename, frame in inputs:
                row = score_capture(system, frame, person)
                total += 1
                detected += any(row[f'{name}_detected'] for name in fk.DETECTORS)
                for mode, counts in modes.items():
                    counts[verdict_category(row, mode)] += 1
                output.write(json.dumps({'participant': person, 'condition': condition, 'photo': filename, **row}) + '\n')
            lines = [f'{condition}: detected {detected}/{total}']
            for mode, counts in modes.items():
                lines.append(f'  {mode}: {dict(counts)}')
            print('\n'.join(lines), flush=True)
            report.extend([*lines, ''])
    (directory / 'summary.txt').write_text('\n'.join(report), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('saved_benchmark', type=Path)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    root = fk.RESULTS_DIR / 'lfw follow-up'
    root.mkdir(parents=True, exist_ok=True)
    destination = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=root))
    print(f'Results: {destination}', flush=True)
    run(args.saved_benchmark, args.archive, destination)
