"""Run Face Lab's recognition comparison on a separate LFW gallery."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import tarfile
from tempfile import mkdtemp

import cv2

import facekit as fk
import filters
from physical_test import score_capture

SEED = 490
PHOTOS_PER_SPLIT = 5
CONDITIONS = (
    'Original', 'Pixelate', 'Blur face', 'Dimming', '60-degree rotation',
    'Rotation + dimming', 'Rotation + mild blur',
)


def split_archive(archive_path, gallery, people_count, exclude_prior_privacy_runs=False):
    rng = random.Random(SEED)
    people = defaultdict(list)
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if (member.isfile() and len(parts) == 3 and parts[0] == 'lfw_funneled'
                    and parts[1] not in ('.', '..') and parts[2].endswith('.jpg')):
                people[parts[1]].append(member)
        eligible = sorted(name for name, photos in people.items() if len(photos) >= 2 * PHOTOS_PER_SPLIT)
        if exclude_prior_privacy_runs:
            previous = set()
            for count in (48, 80):
                previous.update(random.Random(SEED).sample(eligible, min(count, len(eligible))))
            eligible = [name for name in eligible if name not in previous]
        if len(eligible) < people_count:
            raise ValueError(f'Only {len(eligible)} people have enough photos')
        split = {}
        destinations = {}
        for name in sorted(rng.sample(eligible, people_count)):
            selected = rng.sample(sorted(people[name], key=lambda photo: photo.name), 2 * PHOTOS_PER_SPLIT)
            split[name] = {}
            for role, photos in [('enrolled', selected[:PHOTOS_PER_SPLIT]), ('probes', selected[PHOTOS_PER_SPLIT:])]:
                dest = gallery / role / name
                dest.mkdir(parents=True)
                split[name][role] = []
                for member in photos:
                    filename = PurePosixPath(member.name).name
                    destinations[member.name] = dest / filename
                    split[name][role].append(filename)
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            if member.name in destinations:
                with archive.extractfile(member) as source, destinations.pop(member.name).open('wb') as output:
                    shutil.copyfileobj(source, output)
    if destinations:
        raise ValueError('Some selected LFW images could not be extracted')
    return split


def variants(condition, frame, geom):
    if condition == 'Original':
        yield 0, frame
    elif condition in ('Pixelate', 'Blur face'):
        key = 'pixelate' if condition == 'Pixelate' else 'blur'
        yield 0, filters.apply(key, frame, geom)
    elif condition == 'Dimming':
        yield 0, cv2.convertScaleAbs(frame, alpha=0.35)
    else:
        h, w = frame.shape[:2]
        for angle in (-60, 60):
            matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
            rotated = cv2.warpAffine(frame, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
            if condition == 'Rotation + dimming':
                rotated = cv2.convertScaleAbs(rotated, alpha=0.35)
            elif condition == 'Rotation + mild blur':
                rotated = cv2.GaussianBlur(rotated, (0, 0), sigmaX=min(h, w) / 240)
            yield angle, rotated


def verdict_category(row, mode):
    if row[f'{mode}_correct']:
        return 'correct'
    label = row[f'{mode}_verdict'].partition('  -  ')[0]
    if label.startswith('Conflict:'):
        return 'conflict'
    if label in ('Unknown person', 'Face covered / hidden', 'No face'):
        return label
    return 'wrong name'


def run(archive, directory, count):
    gallery = directory / 'gallery'
    split = split_archive(archive, gallery, count)
    (directory / 'split.json').write_text(json.dumps(split, indent=2) + '\n', encoding='utf-8')
    system = fk.FaceSystem(gallery, verbose=False)
    print(f'Gallery ready for {count} people', flush=True)
    photos = []
    for person, groups in split.items():
        for filename in groups['probes']:
            frame = cv2.imread(str(gallery / 'probes' / person / filename))
            if frame is None:
                raise ValueError(f'Could not read {filename}')
            geom = filters.FaceGeom.from_face(fk.largest(system.detectors['yunet'].detect(frame)))
            photos.append((person, filename, frame, geom))

    report = [
        'Face Lab benchmark on Labeled Faces in the Wild (funneled images)',
        f'{count} people, {PHOTOS_PER_SPLIT} enrollment and {PHOTOS_PER_SPLIT} held-out photos each. Seed: {SEED}.',
        'Sampled among identities with at least 10 photos. Closed-set identification with Face Lab defaults.',
        'Each rotated photo was tested in both directions. Other conditions use one trial per photo.',
        f'Face filter placement succeeded on {sum(geom is not None for _, _, _, geom in photos)}/{len(photos)} test photos.',
        'Photos without detectable landmarks are retained. Face-local filters leave those photos unchanged.',
        'Template coverage: ' + ', '.join(f'{name} {len(system.templates[name])}/{count}' for name in fk.RECOGNIZERS),
        '',
    ]
    with (directory / 'trials.jsonl').open('w', encoding='utf-8') as output:
        for condition in CONDITIONS:
            totals = {mode: Counter() for mode in ('baseline', 'fallback')}
            for person, filename, frame, geom in photos:
                for angle, variant in variants(condition, frame, geom):
                    row = score_capture(system, variant, person)
                    for mode, counts in totals.items():
                        counts[verdict_category(row, mode)] += 1
                    record = {'person': person, 'photo': filename, 'condition': condition, 'rotation': angle,
                              'filter_applied': geom is not None if condition in ('Pixelate', 'Blur face') else None,
                              **row}
                    output.write(json.dumps(record) + '\n')
            lines = [condition]
            for mode, counts in totals.items():
                total = sum(counts.values())
                correct = counts['correct']
                lines.append(f'  {mode}: {correct}/{total} correct ({correct / total:.1%}); {dict(counts)}')
            print('\n'.join(lines), flush=True)
            report.extend([*lines, ''])
    (directory / 'summary.txt').write_text('\n'.join(report), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--people', type=int, default=30)
    args = parser.parse_args()
    if args.people < 2:
        parser.error('--people must be at least 2')
    if not args.archive.is_file():
        parser.error('LFW archive does not exist')
    root = fk.RESULTS_DIR / 'lfw benchmark'
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=root))
    print(f'Results: {directory}', flush=True)
    run(args.archive, directory, args.people)


if __name__ == '__main__':
    main()
