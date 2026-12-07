#!/usr/bin/env python3
"""Classificazione APERTA diretta delle immagini dell'Archivio Magnani tramite Ollama.

Il modello riceve esclusivamente pixel e istruzioni, MAI le etichette archivistiche.
Salva un JSONL dopo ogni scansione; la stessa esecuzione e' riprendibile.
Dipendenze: Python 3.9+, Pillow.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

PROMPT_VERSION = "pescia-image-only-openlabels-v2-2026-11-06"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
ATTACHMENT_ID_RE = re.compile(r"(?:^|[_\-])id[_\-]?(\d+)(?=[_\-.]|$)", re.IGNORECASE)

# Nessuna tassonomia predefinita: il modello sceglie liberamente il genere.
# La struttura JSON e' vincolata, ma il contenuto di "genere_documentario" NON lo e'.
SCHEMA = {
    "type": "object",
    "properties": {
        "genere_documentario": {"type": "string"},
        "argomento": {"type": "string"},
        "motivazione": {"type": "string"},
        "evidenze": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "indizi_visivi": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "certezza": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["genere_documentario", "argomento", "motivazione",
                 "evidenze", "indizi_visivi", "certezza"],
    "additionalProperties": False,
}

PROMPT = """You are an expert in historical Italian archival documents.
Classify the PRIMARY DOCUMENT GENRE or function directly from the provided scanned IMAGE.
This is an OPEN-LABEL task: choose your own brief, precise Italian genre label.
There is NO predefined category list. Do not map the document to any fixed taxonomy.

Use BOTH the visible text you can actually read AND the visual layout, writing style,
headings, tabular structure and physical appearance of the page, when informative.
Do NOT transcribe the whole page and do NOT rely on filename, IDs, metadata or archive names.
The archive watermark or caption is not evidence of document genre.

Produce in ITALIAN:
- genere_documentario: one freely chosen, concise document-genre label; do not use an overly
  specific summary as a label. If the genre cannot be inferred, write "Non determinabile".
- argomento: short description of what the document is about, if inferable.
- motivazione: 1-2 sentences explaining why this genre fits the visible page.
- evidenze: 0-3 SHORT VERBATIM text snippets that are genuinely legible in the image.
  Do not invent or silently correct a word. Use [] if nothing is confidently readable.
- indizi_visivi: 0-3 SHORT observations about the visible layout or physical format.
- certezza: high, medium, or low (subjective qualitative confidence, not a probability).

The requested label concerns the genre/function of THIS VISIBLE PAGE, not a parent
archival folder, series or collection. When evidence is weak, express uncertainty rather
than invent information. Keep your response concise and return ONLY valid JSON matching
the provided schema, with no code fences or extra text.
"""


def request_json(url: str, payload: dict | None, timeout: int) -> dict:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        message = e.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {e.code}: {message}") from e


def attachment_id(filename: str) -> str:
    match = ATTACHMENT_ID_RE.search(filename)
    return match.group(1) if match else ""


def read_id_filter(path: Path) -> set[str]:
    """Supporta un CSV con colonna id/id_allegato o file di testo con ID per riga."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        rd = csv.DictReader(io.StringIO(text))
        if not rd.fieldnames:
            raise ValueError("CSV degli ID vuoto")
        cols = {c.strip().lower(): c for c in rd.fieldnames}
        col = next((cols[c] for c in ("id_allegato", "attachment_id", "image_id", "id", "document_id")
                    if c in cols), None)
        if col is None:
            raise ValueError("CSV degli ID: colonna attesa id, id_allegato o document_id")
        return {str(row[col]).strip() for row in rd if row.get(col) and str(row[col]).strip()}
    return {line.strip() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")}


def prepare_image(path: Path, max_edge: int) -> tuple[str, dict]:
    """Ridimensiona solo se necessario; conserva sempre il file originale intatto."""
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        original_size = list(img.size)
        if max(img.size) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        processed_size = list(img.size)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=92, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), {
        "dimensioni_originali": original_size,
        "dimensioni_inviate": processed_size,
    }


def parse_prediction(content: str) -> dict:
    result = json.loads(content.strip())
    if not isinstance(result, dict):
        raise ValueError("Risposta JSON non e' un oggetto")
    for key in SCHEMA["required"]:
        if key not in result:
            raise ValueError(f"Chiave JSON assente: {key}")
    for key in ("genere_documentario", "argomento", "motivazione", "certezza"):
        if not isinstance(result[key], str):
            raise ValueError(f"Campo {key} non testuale")
    if not result["genere_documentario"].strip():
        raise ValueError("genere_documentario vuoto")
    if result["certezza"] not in ("high", "medium", "low"):
        raise ValueError("certezza non valida")
    for key in ("evidenze", "indizi_visivi"):
        if (not isinstance(result[key], list) or len(result[key]) > 3
                or not all(isinstance(item, str) for item in result[key])):
            raise ValueError(f"{key} non valide")
    return result


def write_jsonl(handle, obj: dict) -> None:
    handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
    handle.flush()


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] Riga JSONL non valida {path}:{line_number}, ignorata", file=sys.stderr)


def export_csv(jsonl: Path, csv_path: Path) -> None:
    rows = list(read_jsonl(jsonl))
    if not rows:
        return
    columns = [
        "id_allegato", "relpath", "genere_documentario", "argomento",
        "certezza", "motivazione", "evidenze", "indizi_visivi",
        "elapsed_s", "ollama_s", "prompt_tokens", "output_tokens", "model",
        "dimensioni_originali", "dimensioni_inviate", "sha256",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            item = dict(row)
            for column in ("evidenze", "indizi_visivi", "dimensioni_originali", "dimensioni_inviate"):
                if isinstance(item.get(column), (list, dict)):
                    item[column] = json.dumps(item[column], ensure_ascii=False)
            writer.writerow(item)


def run(args: argparse.Namespace) -> int:
    image_dir = args.image_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "predizioni.jsonl"
    csv_path = out_dir / "predizioni.csv"
    errors_path = out_dir / "errori.jsonl"
    if args.csv_only:
        export_csv(jsonl, csv_path)
        print(f"CSV aggiornato: {csv_path}")
        return 0
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Cartella immagini non trovata: {image_dir}")

    config = {
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "model": args.model,
        "max_edge": args.max_edge,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "temperature": 0,
        "seed": args.seed,
        "image_only": True,
        "note": "Classificazione APERTA direttamente da immagine; no metadati, no HTR, nessuna tassonomia",
    }
    config_path = out_dir / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise RuntimeError(f"Configurazione diversa da quella gia' usata in {out_dir}. "
                               "Scegli una nuova --out-dir per evitare risultati mescolati.")
    else:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    paths = sorted((p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                   key=lambda p: str(p).lower())
    if args.ids_file:
        ids = read_id_filter(args.ids_file.expanduser().resolve())
        paths = [p for p in paths if attachment_id(p.name) in ids]
    if args.shuffle:
        random.Random(args.seed).shuffle(paths)
    if args.limit:
        paths = paths[:args.limit]
    done = {row.get("relpath") for row in read_jsonl(jsonl) if row.get("relpath")}
    pending = [p for p in paths if p.relative_to(image_dir).as_posix() not in done]
    print(f"Immagini individuate: {len(paths)} | completate in passato: {len(paths) - len(pending)} "
          f"| da eseguire: {len(pending)}")
    print(f"Modello: {args.model} | endpoint: {args.api_url} | output: {out_dir}")
    if args.dry_run:
        for p in pending[:10]:
            print("  ", p.relative_to(image_dir), "ID:", attachment_id(p.name) or "non ricavato")
        return 0

    api_base = args.api_url.rstrip("/")
    tags = request_json(api_base + "/api/tags", None, args.timeout)
    installed = [row.get("name", "") for row in tags.get("models", [])]
    if args.model not in installed:
        raise RuntimeError(f"Modello '{args.model}' non trovato sul server. Disponibili: {installed}")

    start = time.monotonic()
    success = 0
    failures = 0
    consecutive_failures = 0
    with jsonl.open("a", encoding="utf-8") as good, errors_path.open("a", encoding="utf-8") as bad:
        for index, path in enumerate(pending, 1):
            relpath = path.relative_to(image_dir).as_posix()
            picture_id = attachment_id(path.name)
            tic = time.monotonic()
            prediction = None
            last_error = ""
            try:
                sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                encoded, sizes = prepare_image(path, args.max_edge)
                payload = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": PROMPT, "images": [encoded]}],
                    "stream": False,
                    "think": False,
                    "format": SCHEMA,
                    "keep_alive": "30m",
                    "options": {"temperature": 0, "seed": args.seed,
                                "num_ctx": args.num_ctx, "num_predict": args.num_predict},
                }
                for attempt in range(1, args.retries + 2):
                    try:
                        response = request_json(api_base + "/api/chat", payload, args.timeout)
                        prediction = parse_prediction(response.get("message", {}).get("content", ""))
                        break
                    except Exception as exc:
                        last_error = f"Tentativo {attempt}: {type(exc).__name__}: {exc}"
                        if attempt <= args.retries:
                            print("[RETRY]", picture_id or relpath, last_error[:300], flush=True)
                            time.sleep(min(2 * attempt, 8))
            except Exception as exc:
                last_error = f"Immagine: {type(exc).__name__}: {exc}"

            elapsed = round(time.monotonic() - tic, 3)
            if prediction is not None:
                row = {
                    "id_allegato": picture_id, "relpath": relpath,
                    **prediction,
                    "elapsed_s": elapsed,
                    "ollama_s": round(response.get("total_duration", 0) / 1e9, 3),
                    "prompt_tokens": response.get("prompt_eval_count"),
                    "output_tokens": response.get("eval_count"),
                    "model": args.model,
                    **sizes,
                    "sha256": sha256,
                }
                write_jsonl(good, row)
                success += 1
                consecutive_failures = 0
                print(f"[{index}/{len(pending)}] OK id={picture_id or '?'} "
                      f"{prediction['genere_documentario']} | {elapsed:.1f}s", flush=True)
            else:
                write_jsonl(bad, {"id_allegato": picture_id, "relpath": relpath,
                                  "elapsed_s": elapsed, "errore": last_error})
                failures += 1
                consecutive_failures += 1
                print(f"[{index}/{len(pending)}] ERRORE id={picture_id or '?'} {last_error[:280]}",
                      file=sys.stderr, flush=True)
                if consecutive_failures >= args.abort_after_failures:
                    print("Troppi errori consecutivi: interruzione di sicurezza.", file=sys.stderr)
                    break
            if (success + failures) % args.export_every == 0:
                export_csv(jsonl, csv_path)
            if args.sleep > 0:
                time.sleep(args.sleep)
    export_csv(jsonl, csv_path)
    print(f"Completati in questo avvio: {success} | errori: {failures} "
          f"| secondi totali: {time.monotonic()-start:.1f}")
    print(f"JSONL: {jsonl}\nCSV: {csv_path}\nErrori: {errors_path}")
    return 0 if failures == 0 else 2


def main() -> int:
    p = argparse.ArgumentParser(description="Archivio Magnani: classificazione delle immagini con Qwen VLM")
    p.add_argument("--image-dir", type=Path, required=True, help="Cartella che contiene le scansioni")
    p.add_argument("--out-dir", type=Path, required=True, help="Cartella separata per questo esperimento")
    p.add_argument("--api-url", default="http://127.0.0.1:11435", help="Endpoint Ollama su IRIS")
    p.add_argument("--model", default="qwen3.5:35b-a3b-q4_K_M")
    p.add_argument("--max-edge", type=int, default=2400, help="Lato massimo da inviare, pixel")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--num-predict", type=int, default=768)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="Numero massimo da includere; 0=intero dataset")
    p.add_argument("--shuffle", action="store_true", help="Ordine casuale ma riproducibile")
    p.add_argument("--ids-file", type=Path, help="CSV/lista di ID per ripetere il pilot preesistente")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--abort-after-failures", type=int, default=5)
    p.add_argument("--export-every", type=int, default=50)
    p.add_argument("--sleep", type=float, default=0)
    p.add_argument("--dry-run", action="store_true", help="Conta e mostra file senza invocare Ollama")
    p.add_argument("--csv-only", action="store_true", help="Rigenera il CSV dal JSONL")
    return run(p.parse_args())


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print("ERRORE:", exc, file=sys.stderr)
        raise SystemExit(1)
