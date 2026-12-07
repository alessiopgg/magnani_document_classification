#!/usr/bin/env python3
"""Export official LAM (Kaggle) and Leopardi (AImageLab/HWD) HTR test sets.

Python 3.10+. Install: pip install kagglehub msgpack
Original images and ground-truth strings are preserved without preprocessing.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile

LAM_HANDLE = "vpippi/lam-dataset"  # Author-linked in github.com/aimagelab/LAM
LEOPARDI_URL = "https://github.com/aimagelab/HWD/releases/download/leopardi/leopardi.zip"
EXPECTED = {"lam": 3523, "leopardi_current": 587, "leopardi_old": 569}


def digest_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_csv(path: Path, headers: list[str], records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def safe_name(name: str) -> str:
    path = PurePosixPath(str(name).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError(f"Unsafe image path in official annotations: {name!r}")
    return path.name


def finish(out: Path, rows: list[dict], provenance: dict) -> None:
    if not rows:
        raise ValueError("No samples found")
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs (export refused)")
    write_csv(out / "samples.csv", ["image_id", "image_path", "source_image", "split"], rows)
    write_csv(out / "references.csv", ["sample_id", "reference"],
              [{"sample_id": row["image_id"], "reference": row["reference"]} for row in rows])
    write_csv(out / "manifest.csv", ["image_id", "image_path", "source_image", "reference", "split", "image_sha256"], rows)
    details = {**provenance, "exported_count": len(rows),
               "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "reference_policy": "verbatim: no normalization or correction",
               "image_policy": "original bytes copied, no resizing or enhancement"}
    (out / "dataset_info.json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"READY: {out}: {len(rows)} samples; images + samples.csv + references.csv + manifest.csv")


def lam_records(value: object) -> list[dict]:
    if isinstance(value, list):
        rows = value
    elif isinstance(value, dict):
        rows = next((value[k] for k in ("samples", "data", "lines", "annotations")
                     if isinstance(value.get(k), list)), [])
    else:
        return []
    if not isinstance(rows, list) or not rows:
        return []
    if not all(isinstance(row, dict) and "img" in row and "text" in row for row in rows):
        return []
    return rows


def find_lam_annotation(root: Path) -> tuple[Path, list[dict]]:
    """Only accept the publisher's basic split; never recreate a random split."""
    candidates = []
    for path in sorted(root.rglob("*.json")):
        rel = path.relative_to(root).as_posix().lower()
        if "decade" in rel or "metadata" in rel or path.stat().st_size > 80_000_000:
            continue
        try:
            rows = lam_records(json.loads(path.read_text(encoding="utf-8-sig")))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not rows:
            continue
        splits = {str(row.get("nameset", row.get("split", ""))).lower().strip() for row in rows}
        # Metadata can contain all splits or just one split per file.
        if splits & {"train", "test", "val", "validation"}:
            selected = [row for row in rows if str(row.get("nameset", row.get("split", ""))).lower().strip() == "test"]
        elif "test" in path.stem.lower():
            selected = rows
        else:
            continue
        if not selected:
            continue
        if len(selected) == EXPECTED["lam"]:
            priority = (0 if "basic" in rel else 1, 0 if "split" in rel else 1, rel)
            candidates.append((priority, path, selected))
    if not candidates:
        examples = [str(p.relative_to(root)) for p in sorted(root.rglob("*.json"))[:20]]
        raise ValueError("Cannot identify the official LAM basic/test annotations (3,523 samples). "
                         f"Found JSON files: {examples}. Inspect the download rather than generating a new split.")
    candidates.sort(key=lambda e: e[0])
    best = candidates[0]
    # Fail if two equally plausible basic-split sources disagree.
    for item in candidates[1:]:
        if item[0][:2] == best[0][:2]:
            signature = lambda records: sorted((str(x["img"]), str(x["text"])) for x in records)
            if signature(item[2]) != signature(best[2]):
                raise ValueError(f"Conflicting official LAM test manifests: {best[1]} and {item[1]}")
    return best[1], best[2]


def image_map_lam(root: Path) -> dict[str, Path]:
    # Official layout contains img/*.jpg; search other directories only if needed.
    images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    files = {}
    for path in images:
        key = path.name.lower()
        if key in files:
            raise ValueError(f"Ambiguous LAM image basename: {path.name}: {files[key]} vs {path}")
        files[key] = path
    return files


def make_lam(out: Path, source_dir: Path | None, limit: int | None) -> None:
    if source_dir:
        root = source_dir.expanduser().resolve()
    else:
        try:
            import kagglehub
        except ImportError as exc:
            raise RuntimeError("Install the official Kaggle downloader: pip install kagglehub") from exc
        print(f"Downloading author's Kaggle dataset {LAM_HANDLE} ...", flush=True)
        root = Path(kagglehub.dataset_download(LAM_HANDLE)).resolve()
    if not root.is_dir():
        raise ValueError(f"LAM directory not found: {root}")
    annotations, records = find_lam_annotation(root)
    if len(records) != EXPECTED["lam"]:
        raise ValueError("LAM split is not the official 3,523-sample test split")
    lookup = image_map_lam(root)
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    rows = []
    for item in sorted(records, key=lambda r: str(r["img"]))[:limit]:
        filename = safe_name(str(item["img"]))
        original = lookup.get(filename.lower())
        if original is None:
            raise FileNotFoundError(f"LAM original image missing: {filename}")
        reference = item["text"]
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"Invalid LAM reference for {filename}")
        image_id = "lam_" + re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem)
        relative = f"images/{image_id}{original.suffix.lower()}"
        target = out / relative
        if not target.exists() or digest_file(original) != digest_file(target):
            shutil.copyfile(original, target)
        rows.append({"image_id": image_id, "image_path": relative, "source_image": filename,
                     "reference": reference, "split": "test", "image_sha256": digest_file(target)})
    finish(out, rows, {"dataset": "LAM", "source_dataset": f"https://www.kaggle.com/datasets/{LAM_HANDLE}",
                       "source_repository": "https://github.com/aimagelab/LAM",
                       "source_directory": str(root), "annotation_file": str(annotations.relative_to(root)),
                       "annotation_sha256": digest_file(annotations), "split": "basic/test",
                       "full_split_count": EXPECTED["lam"], "partial_export": limit is not None})


def download_zip(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and is_zipfile(path):
        print(f"Using cached official archive: {path}")
        return
    temp = path.with_name(path.name + ".partial")
    offset = temp.stat().st_size if temp.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    print(f"Downloading official Leopardi archive (~1.38 GB): {LEOPARDI_URL}", flush=True)
    with urlopen(Request(LEOPARDI_URL, headers=headers), timeout=180) as response:
        resume = offset and response.status == 206
        with temp.open("ab" if resume else "wb") as file:
            count = offset if resume else 0
            for chunk in iter(lambda: response.read(2 * 1024 * 1024), b""):
                file.write(chunk)
                count += len(chunk)
                if count % (128 * 1024 * 1024) < len(chunk):
                    print(f"  downloaded {count / 1e6:.0f} MB", flush=True)
    if not is_zipfile(temp):
        raise RuntimeError(f"Incomplete or invalid ZIP: {temp}")
    temp.replace(path)


def decode_msgpack(data: bytes) -> list[tuple[str, str]]:
    try:
        import msgpack
    except ImportError as exc:
        raise RuntimeError("Install msgpack: pip install msgpack") from exc
    value = msgpack.unpackb(data, raw=False)
    if not isinstance(value, list):
        raise ValueError("Leopardi msgpack must contain a list")
    result = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 2 or not all(isinstance(v, str) for v in row):
            raise ValueError(f"Invalid Leopardi annotation: {repr(row)[:120]}")
        result.append((row[0], row[1]))
    return result


def zip_member(archive: ZipFile, suffix: str) -> str:
    hits = [name for name in archive.namelist() if name.endswith(suffix)
            and not name.startswith("__MACOSX/")]
    if len(hits) != 1:
        raise ValueError(f"Expected one official ZIP member ending in {suffix}; found {len(hits)}: {hits[:8]}")
    return hits[0]


def make_leopardi(out: Path, zip_path: Path | None, source_dir: Path | None,
                  split_source: str, limit: int | None) -> None:
    if not zip_path and not source_dir:
        zip_path = out.parent / "sources" / "leopardi.zip"
        download_zip(zip_path)
    name = ("old_splits/test.msgpack" if split_source == "old" else "test.msgpack")
    expected = EXPECTED["leopardi_" + split_source]
    archive = None
    try:
        if source_dir:
            base = source_dir.expanduser().resolve()
            matches = [p for p in base.rglob("test.msgpack")
                       if ("old_splits" in p.parts) == (split_source == "old")]
            if len(matches) != 1:
                raise ValueError(f"Cannot locate unique {name} in {base}: {matches[:8]}")
            labels_path = matches[0]
            img_dir = labels_path.parent.parent / "lines" if split_source == "old" else labels_path.parent / "lines"
            annotations = decode_msgpack(labels_path.read_bytes())
            source_desc = str(labels_path)
            gt_sha = digest_file(labels_path)
            def read_image(filename: str) -> bytes:
                return (img_dir / Path(safe_name(filename)).with_suffix(".jpg")).read_bytes()
        else:
            archive_path = zip_path.expanduser().resolve()
            if not is_zipfile(archive_path):
                raise ValueError(f"Leopardi archive missing/invalid: {archive_path}")
            archive = ZipFile(archive_path)
            paths = [p for p in archive.namelist() if PurePosixPath(p).name == "test.msgpack"
                     and ("old_splits" in PurePosixPath(p).parts) == (split_source == "old")]
            if len(paths) != 1:
                raise ValueError(f"Expected exactly one Leopardi {name}; found {paths}")
            member = paths[0]
            base = PurePosixPath(member).parent
            image_root = base.parent if split_source == "old" else base
            raw_gt = archive.read(member)
            annotations = decode_msgpack(raw_gt)
            gt_sha = hashlib.sha256(raw_gt).hexdigest()
            source_desc = f"{archive_path}:{member}"
            def read_image(filename: str) -> bytes:
                member_img = str(image_root / "lines" / Path(safe_name(filename)).with_suffix(".jpg").name)
                return archive.read(member_img)
        if len(annotations) != expected:
            raise ValueError(f"Leopardi {split_source} test has {len(annotations)} lines, "
                             f"expected {expected}. Do not silently change the test split.")
        out.mkdir(parents=True, exist_ok=True)
        (out / "images").mkdir(exist_ok=True)
        rows = []
        for index, (filename, reference) in enumerate(annotations[:limit]):
            safe_name(filename)
            if not reference.strip():
                raise ValueError(f"Empty Leopardi reference at index {index}")
            image_id = f"leopardi_{index:05d}"
            relative = f"images/{image_id}.jpg"
            content = read_image(filename)
            target = out / relative
            if not target.exists() or hashlib.sha256(content).hexdigest() != digest_file(target):
                target.write_bytes(content)
            rows.append({"image_id": image_id, "image_path": relative, "source_image": filename,
                         "reference": reference, "split": "test", "image_sha256": hashlib.sha256(content).hexdigest()})
        finish(out, rows, {"dataset": "Leopardi", "source_dataset": LEOPARDI_URL,
                           "source_repository": "https://github.com/aimagelab/HWD",
                           "source_annotations": source_desc, "annotation_sha256": gt_sha,
                           "split": f"{split_source}/test", "full_split_count": expected,
                           "partial_export": limit is not None,
                           "split_note": "current HWD test=587; CAIP 2021 paper test=569; "
                                         "old-split naming is verified against the acquired archive"})
    finally:
        if archive is not None:
            archive.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", choices=("lam", "leopardi", "all"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--limit", type=int, help="Export first N lines for a smoke test; omit for full set")
    parser.add_argument("--lam-dir", type=Path, help="Previously downloaded official Kaggle dataset directory")
    parser.add_argument("--leopardi-zip", type=Path, help="Previously downloaded official release ZIP")
    parser.add_argument("--leopardi-dir", type=Path, help="Previously extracted official release directory")
    parser.add_argument("--leopardi-split-source", choices=("current", "old"), default="current",
                        help="HWD split version; do not equate current with CAIP 2021")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.leopardi_zip and args.leopardi_dir:
        parser.error("Use only one of --leopardi-zip and --leopardi-dir")
    try:
        if args.dataset in ("lam", "all"):
            make_lam(args.output_dir / "lam", args.lam_dir, args.limit)
        if args.dataset in ("leopardi", "all"):
            make_leopardi(args.output_dir / "leopardi", args.leopardi_zip, args.leopardi_dir,
                          args.leopardi_split_source, args.limit)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
