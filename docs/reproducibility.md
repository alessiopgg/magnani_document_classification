# Reproducibility and review status

## Evidence available

- T1/T2 original source hashes match those recorded in all 16 historical execution manifests. The request constructor was invoked offline, intercepting HTTP requests without contacting a model.
- T3/T4/T5 request templates were extracted from the actual execution manifests. Their system prompt is precisely the T2 prompt followed by the corresponding original rule library. Every other request field matches the corresponding T2 request. Both T5 tasks are included.
- `configs/payload_audit.json` stores the reference fingerprint for the 36 historical T1–T5 normalized request objects (plus 16 T0 references added later) (placeholders for the target HTR and JPEG bytes, and exact SHA-256 for the few-shot JPEGs). `tests/test_protocol.py` compares the unified builder against these fingerprints.
- The original T4 induction runner's SHA-256 matches the final post-patch execution manifest. The adaptation changes paths and removes automatic result ZIP creation, not the request logic. The six prompts and original induction plan are copied byte for byte.
- The frozen manifest and selection contain IDs and hashes, not model predictions. Reconstruct the JPEGs locally. The few-shot order is taken from the T1/T2 manifest, not from the initial ranking of 20 candidates.

- The new evaluator was checked offline against all 100,797 historical final prediction rows from the 36 configurations: the target IDs, labels, and number of correct predictions match. No historical prediction file is included. Automated regression tests pass, including a simulated API run and resumption.

## Differences from the historical orchestration

The unified runner is a refactor, not a byte-identical copy of the previous orchestration. It keeps payloads and evaluation IDs, records a new manifest, stops on transport errors and resumes by ID, and skips the historical automatic smoke schedule. It does not reproduce the original binary campaign's cache/ordering history. Original T1/T2 format retries are retained for JSON errors, but transport retry timing and diagnostic logging are simplified. Timings should be newly measured, not expected to match the paper. New HTR or new rules cannot silently enter the fixed benchmark. The original GPT backend is not reproducibly pinned; use the provided original rule files for fixed-library comparisons.

## Additional recovered configurations

- T0: all five original source/configuration SHA-256 values match the executed dataset manifest. The four system prompts match its recorded hashes after the original `.strip()` operation. The original zero-shot message builder and API constructor were called offline with mocked HTTP; 16 more normalized payload fingerprints were added. The exact ordered ID lists from the T0 reference manifest agree with the execution manifest and the frozen evaluation sets. This checks the request protocol, not the historical T0 predictions (not supplied here).
- HTR: three prompt files and nine recorded configurations are preserved. Prompt hashes match the embedded run-config prompts. The primary corpus configuration is `qwen35_moe_en_v2`. Machine-specific path fields are omitted; prompt text, digest, options and thinking flag are retained. Historical per-document recovery provenance, complete transcripts, and final LAM/Leopardi manifests remain unavailable.
- Open-label: original text prompt and frozen 100 sample IDs, order, text lengths and hashes recovered. Personal paths are removed; `--htr-dir` resolves the original files. The original visual runner is preserved, but its final run options have not been independently recovered.
- The separate Qwen3-VL classification campaign is out of scope until its results are reviewed. No source, configuration, rule library or result from that campaign is included.

## Interpretation

A payload hash is evidence of request equivalence, not proof of deterministic inference. This refactored implementation has been tested offline, not run on the historical GPUs. Exact byte equality is not claimed for fresh HTR output, new induced rule text, timing or model predictions. Class labels come from Europeana's normalized metadata; multiple pages from one archival unit can be correlated. The repository contains no claims of a held-out archival-unit split.
