"""Frozen inputs and small shared helpers for the classification experiments."""
import base64
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs'
CLASSES = {4: ['Fascicolo Cause', 'Fascicolo Immobili', 'Fattura', 'Lettera'],
           2: ['Fattura', 'Lettera']}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':')).encode())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def api(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def dataset():
    return read_json(CONFIG / 'dataset.json')


def select_targets(experiment, scope='full'):
    """Use frozen IDs, never sample a new evaluation set at runtime."""
    data = dataset()
    n, test = experiment['classes'], experiment['test']
    rows = [r for r in data['data'] if r['classe'] in CLASSES[n]]
    if test == 'T1' or experiment.get('input') == 'text':
        rows = [r for r in rows if r['htr_sha'] is not None]
    if test in ('T3', 'T4', 'T5'):
        reserved = {r['sha256'] for r in read_csv(CONFIG / 'selection.csv')}
        rows = [r for r in rows if r['jpg_sha'] not in reserved]
    if len(rows) != experiment['targets']:
        raise ValueError(f"Unexpected target count for {experiment['key']}")
    if scope == 'balanced':
        if n != 2:
            raise ValueError('The balanced subset is defined only for the binary task')
        keep = set(data['binary_ids'])
    elif scope == 'outside-pilot':
        keep = {r['id'] for r in rows} - set(data['pilot_ids'])
    elif scope == 'full':
        keep = {r['id'] for r in rows}
    else:
        raise ValueError(scope)
    return sorted((r for r in rows if r['id'] in keep), key=lambda r: int(r['id']))


def find_images(folder, required_hashes):
    """Identify original JPEGs by content rather than machine-specific filenames."""
    if folder is None or not folder.is_dir():
        raise ValueError('Supply --images with the directory of original JPEGs')
    missing = set(required_hashes)
    paths = {}
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.jpg', '.jpeg'):
            continue
        raw = path.read_bytes()
        digest = sha(raw)
        if digest in missing and raw.startswith(b'\xff\xd8'):
            paths[digest] = path
            missing.remove(digest)
            if not missing:
                break
    if missing:
        raise ValueError(f'{len(missing)} original JPEG hashes missing; example: {min(missing)}')
    return paths


def image_base64(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f'JPEG changed: {path}')
    return base64.b64encode(raw).decode('ascii')
