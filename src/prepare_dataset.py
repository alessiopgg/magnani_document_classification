"""Resolve the frozen deduplicated dataset and export the blind induction set."""
import argparse
import zipfile
from pathlib import Path

from common import CONFIG, dataset, find_images, read_csv, read_json, sha, write_csv


def frozen_rows():
    """The 3,743 targets plus the 20 originally reserved documents."""
    data = dataset()
    rows = {r['id']: dict(attachment_id=r['id'], classe=r['classe'], sha256=r['jpg_sha'], role='target')
            for r in data['data']}
    for r in read_csv(CONFIG / 'selection.csv'):
        i = r['attachment_id']
        if i not in rows:
            rows[i] = dict(attachment_id=i, classe=r['classe'], sha256=r['sha256'], role='reserved')
        elif rows[i]['sha256'] != r['sha256'] or rows[i]['classe'] != r['classe']:
            raise ValueError(f'Selection mismatch: {i}')
    if len(rows) != 3763 or len({r['sha256'] for r in rows.values()}) != 3763:
        raise ValueError('Frozen dataset is not unique')
    return sorted(rows.values(), key=lambda r: int(r['attachment_id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/prepared'))
    parser.add_argument('--induction', type=Path, help='Export blind JPG ZIP and a separate label CSV')
    args = parser.parse_args()
    rows = frozen_rows()
    paths = find_images(args.images, {r['sha256'] for r in rows})
    for row in rows:
        row['image_path'] = str(paths[row['sha256']].resolve())
    write_csv(args.output / 'manifest.csv', rows, list(rows[0]))
    targets = [r for r in rows if r['role'] == 'target']
    write_csv(args.output / 'targets.csv', targets, list(rows[0]))
    print(f'Verified {len(rows)} distinct original JPEGs; {len(targets)} initial targets.')
    if args.induction:
        samples = read_json(CONFIG / 'induction.json')['immagini']
        args.induction.mkdir(parents=True, exist_ok=True)
        dest = args.induction / '01_immagini_cieche.zip'
        with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for row in samples:
                raw = paths[row['sha256']].read_bytes()
                if sha(raw) != row['sha256']:
                    raise ValueError('JPEG changed during export')
                z.writestr(row['image_id'] + '.jpg', raw)
        labels = [{k: r[k] for k in ('image_id', 'classe')} for r in samples]
        write_csv(args.induction / '02_etichette.csv', labels, ['image_id', 'classe'])
        print(f'Blind images and separate labels: {args.induction}')


if __name__ == '__main__':
    main()
