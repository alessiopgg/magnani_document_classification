#!/usr/bin/env python3
"""Model-agnostic OCR/HTR evaluation from TXT directories or CSVs. Python 3.10+; stdlib only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

VERSION = "1.0.0"
ID_COLUMNS = ("sample_id", "image_id", "attachment_id", "id")
REFERENCE_COLUMNS = ("reference", "ground_truth", "gt", "transcription", "text")
PREDICTION_COLUMNS = ("prediction", "transcription", "transcript", "text")
FILE_COLUMNS = ("reference_path", "prediction_path", "transcript_path", "text_path", "gt_path")


def normalize(text: str, policy: str) -> str:
    """Normalize text only for scoring; never modify the original TXT files."""
    if policy == "none":
        return text
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    """Levenshtein distance, O(min(n, m)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length, O(min(n, m)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def measure(reference: str, prediction: str, policy: str = "historical") -> dict[str, int | float]:
    ref = normalize(reference, policy)
    hyp = normalize(prediction, policy)
    if not ref:
        raise ValueError("A reference is empty after normalization; CER/WER are undefined")
    rwords, pwords = ref.split(), hyp.split()
    if not rwords:
        raise ValueError("A reference has no words after normalization")
    character_edits = edit_distance(ref, hyp)
    word_edits = edit_distance(rwords, pwords)
    overlap = sum((Counter(rwords) & Counter(pwords)).values())
    ordered_overlap = lcs_length(rwords, pwords)
    denominator = len(rwords) + len(pwords)
    return {
        "ref_chars": len(ref), "pred_chars": len(hyp), "char_edits": character_edits,
        "ref_words": len(rwords), "pred_words": len(pwords), "word_edits": word_edits,
        "word_overlap": overlap, "ordered_overlap": ordered_overlap,
        "cer": 100 * character_edits / len(ref),
        "wer": 100 * word_edits / len(rwords),
        "word_f1": 100 * 2 * overlap / denominator if denominator else 0.0,
        "ordered_word_f1": 100 * 2 * ordered_overlap / denominator if denominator else 0.0,
    }


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        return columns, list(reader)


def choose_column(columns: list[str], explicit: str | None, options: tuple[str, ...], role: str) -> str:
    found = explicit or next((name for name in options if name in columns), None)
    if found is None or found not in columns:
        raise ValueError(f"Cannot find {role} column. Available: {columns}. Provide the corresponding --*-column option.")
    return found


def load_source(path: Path, *, role: str, id_column: str | None = None,
                text_column: str | None = None) -> dict[str, str]:
    """Read TXT files keyed by filename stem, or CSV keyed by sample ID."""
    source = path.expanduser().resolve()
    if source.is_dir():
        folder = source / "transcripts" if (source / "transcripts").is_dir() else source
        paths = sorted(folder.rglob("*.txt"))
        if not paths:
            raise ValueError(f"No TXT files in {folder}")
        values = {}
        for item in paths:
            identifier = item.stem
            if identifier in values:
                raise ValueError(f"Duplicate sample ID {identifier!r} in {folder}")
            values[identifier] = item.read_text(encoding="utf-8-sig")
        # A transcribe.py run can contain TXT files from truncated/failed attempts.
        status_file = source / "results.csv"
        if role == "prediction" and folder != source and status_file.exists():
            _, rows = read_csv(status_file)
            statuses = {row.get("image_id", ""): row.get("status", "") for row in rows}
            values = {key: value for key, value in values.items()
                      if statuses.get(key) == "ok"}
        return values
    if source.is_file() and source.suffix.lower() == ".csv":
        columns, rows = read_csv(source)
        key = choose_column(columns, id_column, ID_COLUMNS, "ID")
        candidates = REFERENCE_COLUMNS if role == "reference" else PREDICTION_COLUMNS
        col = text_column or next((name for name in candidates if name in columns), None)
        file_col = None
        if col is None:
            file_col = next((name for name in FILE_COLUMNS if name in columns), None)
            if file_col is None:
                raise ValueError(f"CSV needs a text column ({candidates}) or file path column ({FILE_COLUMNS}): {source}")
        elif col not in columns:
            raise ValueError(f"Missing text column {col!r} in {source}")
        values = {}
        for line, row in enumerate(rows, 2):
            identifier = (row.get(key) or "").strip()
            if not identifier:
                raise ValueError(f"Empty sample ID in {source}, row {line}")
            if identifier in values:
                raise ValueError(f"Duplicate sample ID {identifier!r} in {source}, row {line}")
            if file_col:
                filename = (row.get(file_col) or "").strip()
                if not filename:
                    raise ValueError(f"Empty transcript path in {source}, row {line}")
                target = Path(filename).expanduser()
                if not target.is_absolute():
                    target = source.parent / target
                value = target.read_text(encoding="utf-8-sig")
            else:
                value = row.get(col or "") or ""
            values[identifier] = value
        if not values:
            raise ValueError(f"CSV has no samples: {source}")
        return values
    raise ValueError(f"Expected TXT directory or CSV file, got: {source}")


def source_fingerprint(values: dict[str, str]) -> str:
    """Stable content fingerprint, independent of input file ordering."""
    digest = hashlib.sha256()
    for key in sorted(values):
        for field in (key, values[key]):
            data = field.encode("utf-8")
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
    return digest.hexdigest()


def read_groups(path: Path, id_column: str | None, group_column: str) -> dict[str, str]:
    cols, rows = read_csv(path)
    key = choose_column(cols, id_column, ID_COLUMNS, "ID")
    if group_column not in cols:
        raise ValueError(f"Group column {group_column!r} missing in {path}")
    groups = {}
    for row in rows:
        identifier = (row.get(key) or "").strip()
        if not identifier or identifier in groups:
            raise ValueError(f"Missing or duplicated group ID in {path}: {identifier!r}")
        groups[identifier] = (row.get(group_column) or "").strip() or "ungrouped"
    return groups


def percentages(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    sums = {k: sum(int(row[k]) for row in rows)
            for k in ("ref_chars", "char_edits", "ref_words", "pred_words", "word_edits",
                      "word_overlap", "ordered_overlap")}
    if not sums["ref_chars"] or not sums["ref_words"]:
        raise ValueError("Cannot aggregate empty evaluation")
    denom = sums["ref_words"] + sums["pred_words"]
    return {
        "evaluated": len(rows),
        "cer": round(100 * sums["char_edits"] / sums["ref_chars"], 6),
        "wer": round(100 * sums["word_edits"] / sums["ref_words"], 6),
        "word_f1": round(200 * sums["word_overlap"] / denom, 6),
        "ordered_word_f1": round(200 * sums["ordered_overlap"] / denom, 6),
        **sums,
    }


def save_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute CER/WER/Word F1 from HTR transcriptions")
    parser.add_argument("--reference", type=Path, required=True, help="GT TXT directory or CSV with sample ID and text")
    parser.add_argument("--predictions", action="append", required=True, metavar="MODEL=PATH",
                        help="Model name and TXT directory, transcribe.py run directory or prediction CSV; repeatable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-name", default="unspecified", help="GT provenance, e.g. ChatGPT silver or LAM public GT")
    parser.add_argument("--dataset", default="unspecified", help="Dataset label saved to outputs")
    parser.add_argument("--normalization", choices=("historical", "none"), default="historical")
    parser.add_argument("--id-column", help="Override CSV ID column (defaults: sample_id, image_id, attachment_id, id)")
    parser.add_argument("--reference-column", help="Override reference CSV text column")
    parser.add_argument("--prediction-column", help="Override prediction CSV text column")
    parser.add_argument("--groups", type=Path, help="Optional CSV mapping IDs to groups (e.g. handwritten/printed)")
    parser.add_argument("--group-column", default="group", help="Column in --groups (default: group)")
    parser.add_argument("--allow-missing", action="store_true", help="Evaluate overlap and report missing/extra IDs (avoid for definitive comparison)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing evaluation outputs")
    args = parser.parse_args()
    try:
        return evaluate(args)
    except (OSError, ValueError, UnicodeError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def evaluate(args: argparse.Namespace) -> int:
    references = load_source(args.reference, role="reference", id_column=args.id_column,
                             text_column=args.reference_column)
    groups = read_groups(args.groups, args.id_column, args.group_column) if args.groups else {}
    if args.groups:
        missing_groups = references.keys() - groups.keys()
        if missing_groups:
            raise ValueError(f"Missing group annotations for {len(missing_groups)} reference IDs: "
                             f"{sorted(missing_groups)[:5]}")
    seen_models = set()
    models: list[tuple[str, Path, dict[str, str]]] = []
    for spec in args.predictions:
        model, separator, path = spec.partition("=")
        if not separator or not model.strip() or not path.strip():
            raise ValueError(f"Invalid --predictions {spec!r}; expected MODEL=PATH")
        model = model.strip()
        if model in seen_models:
            raise ValueError(f"Duplicate model name {model!r}")
        seen_models.add(model)
        source = Path(path)
        values = load_source(source, role="prediction", id_column=args.id_column,
                             text_column=args.prediction_column)
        models.append((model, source, values))

    # Validate all models before creating output files: no silently biased model comparisons.
    coverage = []
    for model, source, values in models:
        missing = sorted(references.keys() - values.keys())
        extra = sorted(values.keys() - references.keys())
        coverage.append({"model": model, "reference_count": len(references),
                         "prediction_count": len(values), "matched": len(references.keys() & values.keys()),
                         "missing_count": len(missing), "extra_count": len(extra),
                         "missing_ids": ";".join(missing), "extra_ids": ";".join(extra)})
        if (missing or extra) and not args.allow_missing:
            raise ValueError(f"{model}: {len(missing)} missing and {len(extra)} unexpected IDs. "
                             f"First missing: {missing[:5]}, first extra: {extra[:5]}. "
                             "Use --allow-missing only for incomplete exploratory evaluations.")

    out = args.output_dir.expanduser()
    expected = ["per_sample.csv", "summary.csv", "coverage.csv", "run_config.json"]
    if args.groups:
        expected.append("summary_by_group.csv")
    if not args.overwrite and any((out / name).exists() for name in expected):
        raise ValueError("Evaluation output already exists. Choose another --output-dir or use --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    detail: list[dict[str, Any]] = []
    summary = []
    by_group = []
    for model, source, predictions in models:
        evaluated = []
        for identifier in sorted(references.keys() & predictions.keys()):
            scores = measure(references[identifier], predictions[identifier], args.normalization)
            row = {"sample_id": identifier, "model": model, "group": groups.get(identifier, ""),
                   **{key: round(value, 6) if isinstance(value, float) else value for key, value in scores.items()}}
            evaluated.append(row)
            detail.append(row)
        if not evaluated:
            raise ValueError(f"{model}: no matching samples")
        summary.append({"dataset": args.dataset, "reference": args.reference_name,
                        "model": model, **percentages(evaluated)})
        if args.groups:
            for group in sorted({row["group"] for row in evaluated}):
                subset = [row for row in evaluated if row["group"] == group]
                by_group.append({"dataset": args.dataset, "reference": args.reference_name,
                                 "model": model, "group": group, **percentages(subset)})

    detail_columns = ["sample_id", "model", "group", "cer", "wer", "word_f1", "ordered_word_f1",
                      "ref_chars", "pred_chars", "char_edits", "ref_words", "pred_words",
                      "word_edits", "word_overlap", "ordered_overlap"]
    summary_columns = ["dataset", "reference", "model", "evaluated", "cer", "wer", "word_f1", "ordered_word_f1",
                       "ref_chars", "char_edits", "ref_words", "pred_words", "word_edits", "word_overlap", "ordered_overlap"]
    coverage_columns = ["model", "reference_count", "prediction_count", "matched", "missing_count", "extra_count",
                        "missing_ids", "extra_ids"]
    save_csv(out / "per_sample.csv", detail, detail_columns)
    save_csv(out / "summary.csv", summary, summary_columns)
    save_csv(out / "coverage.csv", coverage, coverage_columns)
    if args.groups:
        save_csv(out / "summary_by_group.csv", by_group,
                 ["dataset", "reference", "model", "group", *summary_columns[3:]])
    config = {"version": VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": args.dataset, "reference_name": args.reference_name,
              "reference_source": str(args.reference),
              "reference_sha256": source_fingerprint(references),
              "predictions": [{"model": name, "source": str(path),
                               "transcriptions_sha256": source_fingerprint(values)}
                              for name, path, values in models],
              "normalization": args.normalization,
              "normalization_description": (
                  "Unicode NFKC; casefold; replace Unicode punctuation with spaces; collapse whitespace"
                  if args.normalization == "historical" else "Exact text, no normalization"),
              "aggregation": "micro: sum edit counts/denominators before division; F1 from global word overlaps",
              "metric_units": "percent", "groups_source": str(args.groups) if args.groups else None,
              "allow_missing": args.allow_missing,
              "reference_count": len(references)}
    (out / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in summary:
        print(f"{item['model']}: n={item['evaluated']} CER={item['cer']:.3f}% "
              f"WER={item['wer']:.3f}% Word F1={item['word_f1']:.3f}%")
    print(f"Saved results to {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
