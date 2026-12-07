#!/usr/bin/env python3
"""Reproducible image transcription with Ollama. Python 3.10+, standard library only."""

from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import time
from typing import Any
from urllib import error, request

VERSION = "1.0.0"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_FIELDS = ("immagine_path", "image_path", "image_file", "image", "path")
ID_FIELDS = ("attachment_id", "image_id", "id")
RESULT_FIELDS = [
    "image_id", "image_path", "image_sha256", "transcript_path", "status",
    "error", "model", "model_digest", "started_at_utc", "elapsed_seconds",
    "done_reason", "total_duration_seconds", "load_duration_seconds",
    "prompt_tokens", "output_tokens", "dc_format_originale",
    "categoria_normalizzata", "unita_archivistica_id",
]


@dataclass(frozen=True)
class ImageItem:
    image_id: str
    path: Path
    label_original: str = ""
    label_normalized: str = ""
    archival_unit_id: str = ""


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def store_json(path: Path, obj: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def store_text(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def is_image(path: Path) -> bool:
    return (path.suffix.lower() in IMAGE_EXTENSIONS
            and not path.name.startswith("._")
            and "__MACOSX" not in path.parts)


def derive_id(path: Path) -> str:
    match = re.search(r"preview[_-]id[_-](\d+)", path.stem, flags=re.I)
    candidate = match.group(1) if match else path.stem
    candidate = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate).strip("._-")
    if not candidate:
        raise ValueError(f"Cannot derive an image ID from {path}")
    return candidate


def image_index(root: Path) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise ValueError(f"Image root is not a directory: {root}")
    lookup: dict[str, list[Path]] = {}
    for path in root.rglob("*"):
        if path.is_file() and is_image(path):
            lookup.setdefault(path.name.casefold(), []).append(path.resolve())
    return lookup


def portable_basename(value: str) -> str:
    return PureWindowsPath(value).name if "\\" in value else Path(value).name


def input_images(args: argparse.Namespace) -> list[ImageItem]:
    source = args.input.expanduser()
    items: list[ImageItem] = []
    missing: list[str] = []
    if source.is_dir():
        paths = sorted((p.resolve() for p in source.rglob("*") if p.is_file() and is_image(p)), key=str)
        items = [ImageItem(derive_id(p), p) for p in paths]
    elif source.is_file() and is_image(source):
        items = [ImageItem(derive_id(source), source.resolve())]
    elif source.is_file() and source.suffix.lower() == ".csv":
        lookup = image_index(args.image_root.expanduser()) if args.image_root else {}
        with source.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            cols = reader.fieldnames or []
            image_col = args.image_column or next((c for c in IMAGE_FIELDS if c in cols), None)
            id_col = args.id_column or next((c for c in ID_FIELDS if c in cols), None)
            if not image_col or image_col not in cols:
                raise ValueError(f"Image column not found in CSV. Available columns: {cols}")
            if args.id_column and id_col not in cols:
                raise ValueError(f"ID column not found in CSV: {args.id_column}")
            requested_ids = {value.strip() for value in args.ids.split(",")} if args.ids else None
            for line, row in enumerate(reader, start=2):
                if args.limit is not None and len(items) >= args.limit:
                    break
                raw = (row.get(image_col) or "").strip()
                row_id = ((row.get(id_col) or "").strip() if id_col else "")
                row_id = row_id or (derive_id(Path(portable_basename(raw))) if raw else "")
                if requested_ids is not None and row_id not in requested_ids:
                    continue
                if not raw:
                    missing.append(f"row {line}: empty {image_col}")
                    continue
                path = Path(raw).expanduser()
                if not path.is_file() and not PureWindowsPath(raw).is_absolute():
                    path = source.parent / path
                if not path.is_file() and args.image_root:
                    matches = lookup.get(portable_basename(raw).casefold(), [])
                    if len(matches) > 1:
                        raise ValueError(f"Ambiguous image basename in --image-root: {raw} -> {matches[:4]}")
                    if matches:
                        path = matches[0]
                if not path.is_file():
                    missing.append(f"row {line}: {raw}")
                    continue
                path = path.resolve()
                if not is_image(path):
                    missing.append(f"row {line}: unsupported image: {path}")
                    continue
                image_id = row_id
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", image_id):
                    raise ValueError(f"Unsafe image ID at CSV row {line}: {image_id!r}")
                items.append(ImageItem(
                    image_id=image_id, path=path,
                    label_original=row.get("dc_format_originale", ""),
                    label_normalized=row.get("categoria_normalizzata", ""),
                    archival_unit_id=row.get("unita_archivistica_id", ""),
                ))
    else:
        raise ValueError(f"Input must be an image, image directory or CSV: {source}")

    if missing and not args.skip_missing:
        excerpt = "\n  ".join(missing[:5])
        raise ValueError(f"{len(missing)} input images could not be resolved:\n  {excerpt}\n"
                         "Use --image-root to remap CSV paths or --skip-missing to continue.")
    if missing:
        print(f"WARNING: skipping {len(missing)} missing inputs, examples: {missing[:3]}", file=sys.stderr)
    unique: dict[str, Path] = {}
    for item in items:
        if item.image_id in unique:
            raise ValueError(f"Duplicate output ID {item.image_id!r}: {unique[item.image_id]} and {item.path}. "
                             "Use unique IDs (CSV --id-column) to avoid overwriting transcripts.")
        unique[item.image_id] = item.path
    if args.ids:
        selected = {value.strip() for value in args.ids.split(",")}
        items = [item for item in items if item.image_id in selected]
    if args.limit is not None:
        items = items[:args.limit]
    if not items:
        raise ValueError("No eligible images found after applying filters")
    return items


def api_json(base_url: str, endpoint: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    url = base_url.rstrip("/") + endpoint
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with request.urlopen(req, timeout=timeout) as res:
            obj = json.loads(res.read().decode("utf-8"))
    except error.HTTPError as exc:
        message = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code} at {endpoint}: {message}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"Unexpected Ollama API response at {endpoint}")
    if "error" in obj:
        raise RuntimeError(f"Ollama error: {obj['error']}")
    return obj


def model_metadata(base_url: str, model: str, timeout: float) -> dict[str, Any]:
    tags = api_json(base_url, "/api/tags", None, timeout)
    found = next((m for m in tags.get("models", []) if model in (m.get("name"), m.get("model"))), None)
    if found is None:
        names = [m.get("name", "") for m in tags.get("models", [])]
        raise ValueError(f"Model {model!r} is not installed in Ollama. Available: {names}")
    details = found.get("details") or {}
    result = {"name": found.get("name", model), "digest": found.get("digest"),
              "family": details.get("family"), "parameter_size": details.get("parameter_size"),
              "quantization_level": details.get("quantization_level")}
    try:
        extra = api_json(base_url, "/api/show", {"model": model}, timeout)
        capabilities = extra.get("capabilities")
        result["capabilities"] = capabilities
        if isinstance(capabilities, list) and "vision" not in capabilities:
            raise ValueError(f"Model {model!r} does not report vision capability: {capabilities}")
    except RuntimeError as exc:
        print(f"WARNING: cannot read /api/show: {exc}", file=sys.stderr)
    return result


def read_previous(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {row["image_id"]: row for row in csv.DictReader(file)}


def append_result(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        file.flush()
        os.fsync(file.fileno())


def nonneg_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("Must be non-negative")
    return result


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return result


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe images with any installed Ollama vision model")
    parser.add_argument("--input", type=Path, required=True, help="Image, image directory, or Pescia dataset CSV")
    parser.add_argument("--model", required=True, help="Exact Ollama model:tag (check `ollama list`)")
    parser.add_argument("--output-dir", type=Path, required=True, help="One output directory per model/configuration")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", help="Literal transcription prompt")
    prompts.add_argument("--prompt-file", type=Path, help="UTF-8 text file containing the prompt")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
                        help="Ollama server URL, e.g. http://127.0.0.1:11435")
    parser.add_argument("--image-root", type=Path, help="Map CSV Windows paths to local images by basename")
    parser.add_argument("--image-column", help="CSV column holding image paths (default autodetect)")
    parser.add_argument("--id-column", help="CSV ID column (default autodetect attachment_id)")
    parser.add_argument("--ids", help="Comma-separated image IDs to process, e.g. 19149,31554")
    parser.add_argument("--limit", type=positive_int, help="Process at most N images")
    parser.add_argument("--skip-missing", action="store_true", help="Skip unresolved CSV paths with a warning")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-ctx", type=positive_int, default=8192)
    parser.add_argument("--num-predict", type=int, default=-1,
                        help="Maximum output tokens; -1 asks Ollama for no explicit cap")
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--think", dest="think", action="store_const", const=True, default=None)
    thinking.add_argument("--no-think", dest="think", action="store_const", const=False)
    parser.add_argument("--timeout", type=positive_int, default=900, help="Timeout per request, in seconds")
    parser.add_argument("--retries", type=nonneg_int, default=2)
    parser.add_argument("--resume", action="store_true", help="Skip successful, unmodified image outputs")
    parser.add_argument("--dry-run", action="store_true", help="Validate input and show selection without calling Ollama")
    return parser


def execute(args: argparse.Namespace) -> dict[str, int]:
    if not args.ollama_url.startswith(("http://", "https://")):
        args.ollama_url = "http://" + args.ollama_url
    if args.num_predict == 0 or args.num_predict < -1:
        raise ValueError("--num-predict must be -1 or a positive integer")
    if not (0 <= args.temperature <= 2):
        raise ValueError("--temperature must be between 0 and 2")
    prompt = args.prompt if args.prompt is not None else args.prompt_file.expanduser().read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    items = input_images(args)
    print(f"Selected {len(items)} image(s) from {args.input}")
    if args.dry_run:
        for item in items[:10]:
            print(f"  {item.image_id} -> {item.path}")
        if len(items) > 10:
            print(f"  ... and {len(items) - 10} more")
        return {"selected": len(items), "success": 0, "failed": 0, "skipped": 0}

    model = model_metadata(args.ollama_url, args.model, min(args.timeout, 60))
    try:
        ollama_version = api_json(args.ollama_url, "/api/version", None, min(args.timeout, 60)).get("version")
    except RuntimeError:
        ollama_version = None
    options = {"temperature": args.temperature, "seed": args.seed,
               "num_ctx": args.num_ctx, "num_predict": args.num_predict}
    setup = {
        "schema_version": VERSION, "model": args.model, "model_info": model,
        "ollama_version": ollama_version,
        "ollama_url": args.ollama_url, "prompt": prompt, "prompt_sha256": sha256(prompt.encode("utf-8")),
        "options": options, "think": args.think,
    }
    # Preserve the precise model revision, prompt and inference settings within a run.
    fingerprint = sha256(json.dumps(setup, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    out = args.output_dir.expanduser()
    config_path = out / "run_config.json"
    results_path = out / "results.csv"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("config_sha256") != fingerprint:
            raise ValueError("Output directory contains a DIFFERENT model/prompt/configuration. Use a new --output-dir.")
        if not args.resume:
            raise ValueError("This run already exists. Specify --resume to continue it, or choose a new --output-dir.")
    elif results_path.exists() or (out / "transcripts").exists():
        raise ValueError("Output directory contains results without run_config.json; refusing to overwrite them")
    else:
        (out / "transcripts").mkdir(parents=True, exist_ok=True)
        store_json(config_path, {**setup, "config_sha256": fingerprint,
                                 "created_at_utc": timestamp(), "input_source": str(args.input),
                                 "python_version": sys.version.split()[0], "platform": sys.platform,
                                 "image_root": str(args.image_root) if args.image_root else None})
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    previous = read_previous(results_path)
    counters = {"selected": len(items), "success": 0, "failed": 0, "skipped": 0}

    try:
        for number, item in enumerate(items, start=1):
            target = out / "transcripts" / f"{item.image_id}.txt"
            earlier = previous.get(item.image_id)
            # Verify the image bytes did not change since its transcription, even on resume.
            try:
                blob = item.path.read_bytes()
                digest = sha256(blob)
            except OSError as exc:
                print(f"[{number}/{len(items)}] ERROR {item.image_id}: {exc}", file=sys.stderr)
                counters["failed"] += 1
                continue
            if (args.resume and earlier and earlier["status"] == "ok" and target.is_file()
                    and earlier.get("image_sha256") == digest):
                counters["skipped"] += 1
                print(f"[{number}/{len(items)}] SKIP {item.image_id}", flush=True)
                continue

            # Avoid leaving a transcript from an earlier image or incomplete attempt.
            if target.exists():
                target.unlink()
            started = timestamp()
            tick = time.perf_counter()
            record: dict[str, Any] = {
                "image_id": item.image_id, "image_path": str(item.path), "image_sha256": digest,
                "transcript_path": str(target), "status": "error", "error": "",
                "model": args.model, "model_digest": model.get("digest", ""),
                "started_at_utc": started, "elapsed_seconds": "", "done_reason": "",
                "total_duration_seconds": "", "load_duration_seconds": "",
                "prompt_tokens": "", "output_tokens": "",
                "dc_format_originale": item.label_original,
                "categoria_normalizzata": item.label_normalized,
                "unita_archivistica_id": item.archival_unit_id,
            }
            payload: dict[str, Any] = {
                "model": args.model, "prompt": prompt, "images": [base64.b64encode(blob).decode("ascii")],
                "stream": False, "options": options,
            }
            if args.think is not None:
                payload["think"] = args.think
            for attempt in range(args.retries + 1):
                try:
                    response = api_json(args.ollama_url, "/api/generate", payload, args.timeout)
                    transcription = response.get("response")
                    if not isinstance(transcription, str) or not transcription.strip():
                        raise ValueError("Ollama returned an empty or non-text transcription")
                    if not response.get("done", True):
                        raise ValueError("Ollama returned an incomplete generation")
                    store_text(target, transcription)  # preserve original output; no post-processing
                    stop_reason = response.get("done_reason", "")
                    record.update({
                        "status": "truncated" if stop_reason == "length" else "ok",
                        "error": "Output reached generation limit" if stop_reason == "length" else "",
                        "done_reason": stop_reason,
                        "total_duration_seconds": round(response.get("total_duration", 0) / 1e9, 3),
                        "load_duration_seconds": round(response.get("load_duration", 0) / 1e9, 3),
                        "prompt_tokens": response.get("prompt_eval_count", ""),
                        "output_tokens": response.get("eval_count", ""),
                    })
                    break
                except (RuntimeError, error.URLError, TimeoutError, OSError) as exc:
                    msg = str(exc)
                    retryable = not ("HTTP 4" in msg and "HTTP 408" not in msg and "HTTP 429" not in msg)
                    if attempt < args.retries and retryable:
                        pause = min(2 ** attempt, 10)
                        print(f"  retry {attempt + 1}/{args.retries} after error: {msg[:180]}", file=sys.stderr)
                        time.sleep(pause)
                        continue
                    record["error"] = msg[:500]
                    break
                except ValueError as exc:
                    record["error"] = str(exc)[:500]
                    break
            record["elapsed_seconds"] = round(time.perf_counter() - tick, 3)
            append_result(results_path, record)
            previous[item.image_id] = {k: str(v) for k, v in record.items()}
            if record["status"] == "ok":
                counters["success"] += 1
            else:
                counters["failed"] += 1
            print(f"[{number}/{len(items)}] {record['status'].upper()} {item.image_id} "
                  f"({record['elapsed_seconds']}s){': ' + record['error'] if record['error'] else ''}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted. Use --resume to continue.", file=sys.stderr)
        raise
    finally:
        all_rows = read_previous(results_path)
        cumulative = {"ok": 0, "error": 0, "truncated": 0}
        for row in all_rows.values():
            if row.get("status") in cumulative:
                cumulative[row["status"]] += 1
        store_json(out / "summary.json", {"current_invocation": counters,
                                          "cumulative_latest_status": cumulative,
                                          "last_updated_utc": timestamp(),
                                          "config_sha256": fingerprint})
    return counters


def main() -> int:
    args = make_parser().parse_args()
    try:
        counters = execute(args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print("Summary:", json.dumps(counters, ensure_ascii=False))
    return 1 if counters["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
