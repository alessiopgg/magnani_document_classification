# Magnani document classification

Reproduction code for the NLP project on historical documents from the Magnani Archive, Museo della Carta di Pescia (Europeana collection 1011).

The experiments compare text-based and multimodal classification, and test whether natural-language rules induced from a small labelled set can improve classification without fine-tuning. The Italian prompts, original demonstrations, frozen evaluation IDs and six rule libraries are preserved. No scans, model weights, historical predictions, reports or databases are distributed in this repository.

**Status: review candidate.** The unified T0–T5 engine reconstructs the 52 registered requests, including both T5 tasks. The original HTR prompts/options and open-label pilot sample have been recovered. The separate Qwen3-VL classification campaign is intentionally excluded from this version. No new GPU experiment has been run with this refactored engine yet. See [reproducibility notes](docs/reproducibility.md).

## Experiments

| Test | Target input | Examples | Additional rules |
| --- | --- | --- | --- |
| T0 | Qwen HTR text or original JPEG | None | None |
| T1 | Qwen HTR text | Text, transcribed by GPT | None |
| T2 | Original JPEG | Images | None |
| T3 | Original JPEG | Images | GPT-induced |
| T4 | Original JPEG | Images | Self-induced (Gemma or Qwen) |
| T5 | Original JPEG | Images | Qwen rules transferred to Gemma |

T2 is not a neutral prompt: the original instructions already contain manually written criteria. The rule experiments add a library to this same system prompt. T1 and T2 also differ in their example modality. The four labels are `Fascicolo Cause`, `Fascicolo Immobili`, `Fattura`, `Lettera`; the binary task uses the last two. The fascicle labels describe archival membership, not necessarily the genre of the individual page.

### Dataset sizes

| Test | Four classes | Two classes (extended) |
| --- | ---: | ---: |
| T0 (text) / T1 | 3,708 | 1,881 |
| T0 (image) / T2 | 3,743 | 1,891 |
| T3–T5 | 3,711 | 1,875 |

The original balanced binary T1/T2 subset contains 402 samples. After the induction exclusions it contains 401. The T3–T5 outside-pilot subsets contain 3,639 and 1,838 scans, respectively. Comparisons including T1 use the common HTR-valid subset, outside the pilot. The dataset is frozen by exact JPEG SHA-256, not perceptual similarity. Other pages of the same archival unit can remain in the test set.

## 1. Setup

Use Linux (or WSL), Python 3.10+ and an Ollama server on the same machine. The historical classification server was Ollama 0.40.6 on port 11435. Classification uses only the Python standard library. The auxiliary HTR benchmark preparation and induction scripts have a few additional dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Install the checkpoints needed for the configurations you want to run, for example:

```bash
export OLLAMA_HOST=127.0.0.1:11435
ollama pull gemma4:31b-it-q4_K_M
ollama pull qwen3.5:35b-a3b-q4_K_M
ollama pull qwen3.5:9b-q4_K_M
ollama pull gpt-oss:20b
ollama list
```

These are the original recorded model tags, not a guarantee of current registry availability. Tags may change: the runner checks the actual full model digest and Ollama version against `configs/experiments.json`, and stops if they differ. Start the server separately if needed (`OLLAMA_HOST=127.0.0.1:11435 ollama serve`). Do not start a second server over an existing IRIS session.

## 2. Obtain and prepare data

Obtain the original JPEG files from the Magnani archive / Europeana (collection 1011), respecting the rights of the source records. The original XML dump URL used by the metadata parser is `https://download.europeana.eu/download/XML/1011.zip`. See the archival site at https://archiviomagnani.museodellacarta.org/.

The original metadata parser is provided if you want to repeat the normalization step. It can read a local XML archive and scans:

```bash
python src/europeana.py --xml-zip /path/to/1011.zip \
  --images-dir /path/to/original-jpgs --out data/metadata --hash-duplicates
```

The exact experimental dataset is already defined by the manifest. Resolve it by hash (the filenames may differ), without copying or resizing images:

```bash
python src/prepare_dataset.py --images /path/to/original-jpgs \
  --output data/prepared --induction data/induction
```

The command writes `manifest.csv` (3,763 unique canonical images), `targets.csv` (3,743 initially held-out targets) and the blind induction ZIP and separate labels. It does not recompute the historical manual example selection. All 20 originally reserved documents are reconstructed from the frozen selection, and all 52 induction/few-shot hashes are excluded from T3–T5.

## 3. HTR

The original generic HTR runner is `src/transcribe.py`. It supports CSV inputs, model tags, an explicit prompt, generation options and resumption. For T1 the original HTR text files are needed, named `<attachment_id>.txt`. The runner checks the normalized text hash (UTF-8, BOM stripped and outer whitespace stripped). If HTR is regenerated, new texts may differ. `--allow-regenerated-htr` permits an explicitly marked reproduction variant; use a separate results directory. It does not alter the historical target selection.

The recovered `qwen35_moe_en_v2` configuration uses the English page prompt (byte-verified), Qwen3.5 35B MoE, thinking OFF, context 8192, maximum output 4096, temperature 0 and seed 42. The full original corpus used the metadata dataset; for reproducing T1, the verified target manifest is sufficient:

```bash
python src/transcribe.py --input data/prepared/targets.csv \
  --model qwen3.5:35b-a3b-q4_K_M \
  --prompt-file prompts/htr/page_transcription_en_v2.txt \
  --output-dir data/htr --ollama-url http://127.0.0.1:11435 \
  --num-ctx 8192 --num-predict 4096 --temperature 0 --seed 42 \
  --no-think --resume
```

The original corpus runner produced `transcripts/` inside its output directory. `configs/htr.json` records the nine recovered configurations, including the later recovery attempts and their distinct generation options. They are retained for provenance, not automatically combined: the exact per-document assignment of recovery outputs and full original transcript files have not been recovered. A fresh HTR run therefore cannot be assumed byte-identical to the historical T1 inputs. Pass `--allow-regenerated-htr` to classification only for a separately identified reproduction variant.

### External line-level HTR evaluation (optional)

```bash
python src/prepare_htr_benchmarks.py --dataset all --output-dir data/benchmarks
python src/transcribe.py --input data/benchmarks/lam/samples.csv \
  --model qwen3.5:35b-a3b-q4_K_M \
  --prompt-file prompts/htr/line_transcription_it.txt \
  --output-dir results/htr/lam/qwen --ollama-url http://127.0.0.1:11435 \
  --num-ctx 4096 --num-predict 512 --temperature 0 --seed 42 --no-think --resume
python src/evaluate_htr.py --reference data/benchmarks/lam/references.csv \
  --predictions qwen=results/htr/lam/qwen/transcripts --dataset lam \
  --output-dir results/htr/lam/evaluation
```

Repeat with `leopardi` and the desired historical checkpoint. Use the official LAM basic test split and current Leopardi split. The line prompt and options are verified against the recovered Gemma smoke configuration; the full historical external-run manifests remain unavailable. No public benchmark files are bundled.

### Open-label pilot (optional)

`configs/open_sample.csv` preserves the 100 original attachment IDs, order and text hashes, without personal filesystem paths. With the original HTR texts available:

```bash
python src/open_text.py run --sample configs/open_sample.csv \
  --htr-dir data/htr/transcripts --model qwen3.5:35b-a3b-q4_K_M \
  --tag qwen35 --think off --output results/open_text
python src/open_text.py run --sample configs/open_sample.csv \
  --htr-dir data/htr/transcripts --model gpt-oss:20b \
  --tag gptoss20b --think low --output results/open_text
python src/open_image.py --image-dir /path/to/original-jpgs \
  --ids-file configs/open_sample.csv --out-dir results/open_image
```

The text script checks the historical text hashes, and the original open-label prompt is included. The image runner uses its original embedded prompt and image preprocessing; the exact original image-run options were not recovered. The open-label pilot includes duplicate attachment images and is separate from the closed-class benchmark. For the entire open-label sample, obtain the full corpus HTR, not only the deduplicated T1 target set. The optional `sample` subcommand creates a new sample and is not needed to reproduce the frozen pilot.

## 4. Run classification

```bash
python src/classify.py --list
```

Each named experiment fixes the checkpoint, generation parameters, task, input mode and rule source. Examples on IRIS:

```bash
# T0: zero-shot visual baseline, four classes
python src/classify.py --experiment 4classi_t0_t2_gemma4_off \
  --images ~/project_pescia/data/pescia/images

# T1: text-based, four classes
python src/classify.py --experiment 4classi_t1_gemma4_off \
  --htr-dir ~/project_pescia/pipeline/runs/pescia/qwen35_moe_en_v2/transcripts

# T2: visual few-shot, four classes
python src/classify.py --experiment 4classi_t2_gemma4_off \
  --images ~/project_pescia/data/pescia/images

# T3: GPT rules, four classes
python src/classify.py --experiment 4classi_t3_gemma4_off \
  --images ~/project_pescia/data/pescia/images

# T4: Qwen using its own rules, binary task
python src/classify.py --experiment 2classi_t4_qwen35_on \
  --images ~/project_pescia/data/pescia/images

# T5: Qwen -> Gemma, binary task
python src/classify.py --experiment 2classi_t5_gemma4_off_regole_qwen35 \
  --images ~/project_pescia/data/pescia/images
```

For T0, text keys contain `_t0_t1_` and image keys `_t0_t2_`; supply both input directories when running all T0 configurations for a task. For all configurations of one test/task use `--test T3 --classes 4` (with the appropriate input arguments). Add `--check` for an input/server precheck without inference. Add `--limit 2 --output results/smoke` for a small diagnostic run; do not treat it as a benchmark. `--scope balanced` runs only the frozen binary subset, `--scope outside-pilot` excludes the pilot, and the default `--scope full` runs the full extended set. Use `--url` for a different local port.

Predictions are committed to SQLite one by one and exported to CSV. Repeating an identical command resumes the same run. A changed input, request, code version or model cannot silently share a checkpoint. For long runs on IRIS use a separate `tmux` session. The refactored runner has the same request construction and historical response-validation policies, but does not repeat the original smoke schedule or transient retry schedule; transport errors stop and allow resumption. It directly runs the extended binary dataset rather than replaying the historical two-stage balanced/extension schedule. Execution order, caches and timings can therefore differ.

## 5. Generate rules (optional)

The six rule libraries in `rules/` are the original fixed inputs for the reported experiments. They are used directly by the classification runner. No induction is needed to reproduce those inference conditions.

To repeat the local induction procedure, first export `data/induction` in step 2, then:

```bash
python src/induce_rules.py --export data/induction --output results/induction --verifica
python src/induce_rules.py --export data/induction --output results/induction
```

This retains the historical six-stage request logic including the explicit Qwen JSON schema. The original induction precheck expects both recorded checkpoints installed. It analyses 40 blind images, reveals labels only after the observations, induces rules separately for the binary and four-class tasks, checks hypotheses against each relevant image, refines, verifies again and synthesizes. It writes observations, intermediate audits and new libraries to the specified output directory. New libraries may differ from the fixed originals. The repository deliberately does not overwrite the fixed rule files or silently use regenerated rules; evaluating new rules requires a new registered configuration and payload fingerprint.

For GPT induction, follow `prompts/induction_gpt/PROMPT_01_WORK_ANALISI_CIECA.md` with only the blind ZIP. Then use `PROMPT_02_WORK_INDUZIONE_REGOLE.md` and the separate label CSV, retaining the observations. GPT's original exact backend version/effort was not recorded. Do not send the classification evaluation set to the teacher.

## 6. Evaluate

```bash
# One run, outside the original pilot
python src/evaluate.py results/2classi_t5_gemma4_off_regole_qwen35/full

# Paired comparison with T4 on exactly the common IDs
python src/evaluate.py results/2classi_t5_gemma4_off_regole_qwen35/full \
  --compare results/2classi_t4_gemma4_off/full \
  --scope outside-pilot --output results/t5_binary_comparison.json
```

The evaluation reports accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1 and confusion counts. Failed generations count as incorrect. An incomplete run is flagged, not treated as final. Paired comparisons require completed predictions on a nonempty common subset and use the exact McNemar test. Use `--scope common-htr` for a comparison involving T1, and `--scope balanced` for the binary control. Correct for multiple tests when reporting a family of comparisons; the included p-values are unadjusted, exploratory and assume independent scans. The same archival unit may contribute multiple scans.

## Repository map

```text
src/
  common.py                 # frozen inputs, SHA-256 and API helpers
  prepare_dataset.py        # resolve original scans and blind induction export
  classify.py               # one engine for T0–T5
  induce_rules.py           # historical local induction logic, portable paths
  evaluate.py               # classification evaluation
  europeana.py              # original XML metadata parser
  transcribe.py             # original HTR engine
  prepare_htr_benchmarks.py # LAM / Leopardi extraction
  evaluate_htr.py            # CER, WER, word-level F1
  open_text.py / open_image.py # original exploratory pilots
configs/                    # frozen manifests, selection, model digests
prompts/                    # original classification and induction texts
rules/                      # six original libraries
tests/                     # offline regression tests
docs/                      # detailed reproduction notes
```

## Citation and rights

This is a review candidate for the university project. Before making it public, confirm the applicable rights and attribution for the archive, Europeana metadata, embedded few-shot transcriptions, third-party code and model checkpoints. No license for the repository has been chosen yet. Do not imply that dataset or model licenses are granted by this repository.
