# Classificazione dei documenti dell'Archivio Magnani

Il progetto confronta la classificazione basata sulle trascrizioni HTR (*Handwritten Text Recognition*) con quella multimodale, analizzando come regole discriminative espresse in linguaggio naturale, indotte a partire da un piccolo insieme di esempi etichettati, possano migliorare la classificazione. Viene inoltre studiato il trasferimento di queste regole tra modelli differenti.

La repository conserva i prompt originali, gli esempi few-shot, gli identificativi dei campioni di valutazione e le sei librerie di regole. Non distribuisce scansioni, pesi dei modelli, predizioni storiche, relazioni o database.



## Esperimenti

| Test | Input da classificare | Esempi | Regole aggiuntive |
| --- | --- | --- | --- |
| T0 | Testo HTR Qwen o JPEG originale | Nessuno | Nessuna |
| T1 | Testo HTR Qwen | Testi trascritti da GPT | Nessuna |
| T2 | JPEG originale | Immagini | Nessuna |
| T3 | JPEG originale | Immagini | Indotte da GPT |
| T4 | JPEG originale | Immagini | Autoindotte (Gemma o Qwen) |
| T5 | JPEG originale | Immagini | Trasferite da Qwen a Gemma |

Il T2 non utilizza un prompt neutro: le istruzioni originali contengono già criteri definiti manualmente. Gli esperimenti con regole aggiungono una libreria allo stesso system prompt. T1 e T2 differiscono anche per la modalità degli esempi. Le quattro classi sono `Fascicolo Cause`, `Fascicolo Immobili`, `Fattura` e `Lettera`; il problema binario utilizza le ultime due. Le etichette dei fascicoli indicano l'appartenenza archivistica, non necessariamente il genere della singola pagina.

### Dimensioni dei dataset

| Test | Quattro classi | Due classi (esteso) |
| --- | ---: | ---: |
| T0 (testo) / T1 | 3.708 | 1.881 |
| T0 (immagine) / T2 | 3.743 | 1.891 |
| T3–T5 | 3.711 | 1.875 |

## Architettura del codice

Il progetto è strutturato in moduli dedicati alla preparazione dei dati, alla trascrizione HTR, alla classificazione documentale, all'induzione delle regole e alla valutazione. Tutti gli esperimenti utilizzano modelli preaddestrati tramite Ollama, senza fine-tuning.

### Moduli principali

| File | Funzionalità |
| --- | --- |
| [`europeana.py`](src/europeana.py) | Estrazione e normalizzazione dei metadati Europeana. |
| [`prepare_dataset.py`](src/prepare_dataset.py) | Preparazione del dataset deduplicato e dei campioni sperimentali. |
| [`transcribe.py`](src/transcribe.py) | Trascrizione automatica HTR delle scansioni. |
| [`prepare_htr_benchmarks.py`](src/prepare_htr_benchmarks.py) | Preparazione dei benchmark LAM e Leopardi. |
| [`evaluate_htr.py`](src/evaluate_htr.py) | Calcolo di CER, WER e Word F1. |
| [`open_text.py`](src/open_text.py), [`open_image.py`](src/open_image.py) | Classificazione esplorativa open-label. |
| [`common.py`](src/common.py) | Selezione dei target, verifica SHA-256, caricamento delle immagini e comunicazione HTTP. |
| [`classify.py`](src/classify.py) | Runner unificato degli esperimenti T0–T5. |
| [`induce_rules.py`](src/induce_rules.py) | Induzione, verifica e raffinamento delle regole discriminative. |
| [`evaluate.py`](src/evaluate.py) | Calcolo delle metriche e confronto degli esperimenti. |

### Flusso di classificazione

```mermaid
flowchart LR
    A["Dataset e configurazioni"] --> B["Selezione target"]
    B --> C["Prompt + few-shot + regole"]
    C --> D["Inferenza Ollama"]
    D --> E["Validazione JSON"]
    E --> F["Predizioni CSV"]
    F --> G["Valutazione"]
```

Il modulo `classify.py` gestisce l'intero processo attraverso le funzioni `run()` (orchestrazione), `template()` (costruzione del prompt), `payload()` (preparazione dell'input) e `parse_response()` (validazione dell'output).

### Implementazione degli esperimenti

| Test | Input | Few-shot | Regole |
| --- | --- | --- | --- |
| T0 | HTR / Immagine | — | — |
| T1 | HTR | Testuali nel system prompt | — |
| T2 | Immagine | Visivi, coppie user/assistant | — |
| T3 | Immagine | Visivi | Indotte da GPT |
| T4 | Immagine | Visivi | Autoindotte dal classificatore |
| T5 | Immagine | Visivi | Trasferite da Qwen a Gemma |

Gli esperimenti condividono lo stesso runner, modificando la configurazione, il prompt e l'eventuale libreria di regole.

### Induzione delle regole

`induce_rules.py` automatizza il seguente processo:

**Osservazione cieca → Analisi comparativa → Ipotesi → Verifica → Raffinamento → Seconda verifica → Sintesi delle regole.**

La funzione `run_model()` coordina l'induzione, `task()` gestisce i problemi binario e multiclasse, mentre `audit_rules()` identifica supporti e controesempi confrontando i riscontri del modello con le etichette archivistiche.

### Configurazioni e risorse

- [`configs/`](configs/): dataset congelato, parametri sperimentali e selezione dei campioni.
- [`prompts/`](prompts/): prompt di trascrizione, classificazione e induzione.
- [`rules/`](rules/): librerie discriminative generate da GPT, Gemma e Qwen.
- [`tests/`](tests/): controlli automatici del protocollo.
- [`docs/`](docs/): documentazione sulla riproducibilità.

## 1. Installazione

Utilizzare Linux (o WSL), Python 3.10+ e un server Ollama sulla stessa macchina. Il server impiegato nelle campagne originali di classificazione era Ollama 0.40.6 sulla porta 11435. La classificazione utilizza esclusivamente la libreria standard di Python; gli script ausiliari per i benchmark HTR e l'induzione richiedono alcune dipendenze aggiuntive.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Installare i modelli necessari alle configurazioni da eseguire, ad esempio:

```bash
export OLLAMA_HOST=127.0.0.1:11435
ollama pull gemma4:31b-it-q4_K_M
ollama pull qwen3.5:35b-a3b-q4_K_M
ollama pull qwen3.5:9b-q4_K_M
ollama pull gpt-oss:20b
ollama list
```

## 2. Acquisizione e preparazione dei dati

Acquisire i JPEG originali dall'Archivio Magnani / Europeana (collezione 1011), rispettando i diritti associati ai record di origine. L'indirizzo del dump XML originale utilizzato dal parser è `https://download.europeana.eu/download/XML/1011.zip`. Il sito dell'archivio è https://archiviomagnani.museodellacarta.org/.

Il parser originale dei metadati permette di ripetere la normalizzazione delle etichette a partire da un archivio XML locale e dalle scansioni:

```bash
python src/europeana.py --xml-zip /path/to/1011.zip \
  --images-dir /path/to/original-jpgs --out data/metadata --hash-duplicates
```

Il dataset sperimentale esatto è già definito nel manifest. Identificare i file tramite hash, anche se i nomi differiscono, senza copiare o ridimensionare le immagini:

```bash
python src/prepare_dataset.py --images /path/to/original-jpgs \
  --output data/prepared --induction data/induction
```

Il comando produce `manifest.csv` (3.763 immagini canoniche uniche), `targets.csv` (3.743 target inizialmente riservati alla valutazione) e lo ZIP anonimo per l'induzione, con le etichette separate. Non ripete la selezione manuale degli esempi: ricostruisce i 20 documenti originariamente riservati dalla selezione fissata. Tutti i 52 hash complessivi di induzione e few-shot sono esclusi da T3–T5.

## 3. Trascrizione automatica (HTR)

Il runner HTR generico originale è `src/transcribe.py`. Supporta input CSV, tag dei modelli, prompt espliciti, parametri di generazione e ripresa delle esecuzioni. Per T1 sono necessari i file HTR originali, denominati `<attachment_id>.txt`. Il runner verifica l'hash del testo normalizzato (UTF-8, BOM e spazi esterni rimossi). Rigenerando l'HTR, i testi potrebbero differire. L'opzione `--allow-regenerated-htr` consente una variante di riproduzione esplicitamente contrassegnata, da salvare in una directory di risultati separata. Non modifica la selezione storica dei target.

La configurazione recuperata `qwen35_moe_en_v2` utilizza il prompt inglese per pagine intere (verificato byte per byte), Qwen3.5 35B MoE, thinking OFF, contesto 8192, output massimo 4096, temperatura 0 e seed 42. Il corpus originale completo utilizzava il dataset dei metadati; per riprodurre T1 è sufficiente il manifest verificato dei target:

```bash
python src/transcribe.py --input data/prepared/targets.csv \
  --model qwen3.5:35b-a3b-q4_K_M \
  --prompt-file prompts/htr/page_transcription_en_v2.txt \
  --output-dir data/htr --ollama-url http://127.0.0.1:11435 \
  --num-ctx 8192 --num-predict 4096 --temperature 0 --seed 42 \
  --no-think --resume
```

Il runner originale produceva la cartella `transcripts/` nella directory di output. `configs/htr.json` documenta le nove configurazioni recuperate, inclusi i successivi tentativi di recupero con parametri distinti. Sono conservate per tracciabilità e non vengono combinate automaticamente: non sono stati recuperati l'assegnazione esatta degli output di recupero ai singoli documenti e tutti i file delle trascrizioni originali. Una nuova esecuzione HTR non garantisce quindi testi identici agli input storici di T1. Utilizzare `--allow-regenerated-htr` durante la classificazione soltanto per una variante identificata separatamente.

### Valutazione HTR su benchmark esterni a livello di riga (opzionale)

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

Ripetere con `leopardi` e il checkpoint storico desiderato. Utilizzare lo split ufficiale LAM basic test e lo split corrente di Leopardi. Il prompt per le righe e i parametri sono stati verificati rispetto alla configurazione di smoke test Gemma recuperata; non sono disponibili tutti i manifest storici delle campagne esterne. I file dei benchmark pubblici non sono inclusi nella repository.

### Pilot di classificazione aperta (opzionale)

`configs/open_sample.csv` conserva i 100 identificativi originali, il loro ordine e gli hash dei testi, senza percorsi personali. Con le trascrizioni HTR originali disponibili:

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

Lo script testuale verifica gli hash storici e utilizza il prompt open-label originale. Il runner visivo conserva il prompt incorporato e il preprocessing originale delle immagini; i parametri esatti della campagna visiva non sono stati recuperati. Il pilot open-label contiene scansioni duplicate ed è distinto dal benchmark a classi chiuse. Per riprodurre l'intero campione aperto occorre l'HTR del corpus completo, non soltanto il sottoinsieme deduplicato di T1. Il sottocomando opzionale `sample` genera un nuovo campione e non è necessario per riprodurre quello fissato.

## 4. Esecuzione degli esperimenti di classificazione

```bash
python src/classify.py --list
```

Ogni configurazione identifica il checkpoint, i parametri di generazione, il problema, la modalità di input e la fonte delle regole. Esempi su IRIS:

```bash
# T0: baseline visiva zero-shot, quattro classi
python src/classify.py --experiment 4classi_t0_t2_gemma4_off \
  --images ~/project_pescia/data/pescia/images

# T1: classificazione testuale, quattro classi
python src/classify.py --experiment 4classi_t1_gemma4_off \
  --htr-dir ~/project_pescia/pipeline/runs/pescia/qwen35_moe_en_v2/transcripts

# T2: few-shot visivo, quattro classi
python src/classify.py --experiment 4classi_t2_gemma4_off \
  --images ~/project_pescia/data/pescia/images

# T3: regole GPT, quattro classi
python src/classify.py --experiment 4classi_t3_gemma4_off \
  --images ~/project_pescia/data/pescia/images

# T4: Qwen con le proprie regole, problema binario
python src/classify.py --experiment 2classi_t4_qwen35_on \
  --images ~/project_pescia/data/pescia/images

# T5: trasferimento Qwen -> Gemma, problema binario
python src/classify.py --experiment 2classi_t5_gemma4_off_regole_qwen35 \
  --images ~/project_pescia/data/pescia/images
```

Per T0 le chiavi testuali contengono `_t0_t1_` e quelle visive `_t0_t2_`: fornire entrambe le directory di input quando si eseguono tutte le configurazioni T0 di un problema. Per tutte le configurazioni di un test utilizzare, ad esempio, `--test T3 --classes 4` con gli input appropriati. L'opzione `--check` verifica gli input e il server senza inferenze. `--limit 2 --output results/smoke` consente un piccolo test diagnostico, da non considerare un benchmark. `--scope balanced` esegue soltanto il sottoinsieme binario fissato; `--scope outside-pilot` esclude il pilot; `--scope full` (predefinito) esegue il dataset esteso completo. Usare `--url` per una porta locale differente.

Le predizioni vengono salvate individualmente in SQLite ed esportate in CSV. Ripetendo lo stesso comando si riprende la campagna. Modifiche a input, richiesta, versione del codice o modello non possono condividere silenziosamente lo stesso checkpoint. Per esecuzioni lunghe su IRIS utilizzare una sessione `tmux` separata. Il runner riorganizzato conserva la costruzione delle richieste e i criteri storici di validazione delle risposte, ma non replica la sequenza originale dei test preliminari e dei tentativi di recupero; gli errori di trasporto interrompono la campagna consentendone la ripresa. Esegue direttamente il dataset binario esteso, senza ripetere la sequenza storica bilanciato/estensione. Ordine di esecuzione, cache e tempi possono quindi differire.

## 5. Induzione delle regole (opzionale)

Le sei librerie in `rules/` sono gli input originali fissati per gli esperimenti riportati. Il classificatore le utilizza direttamente: non è necessario rigenerarle per riprodurre le condizioni di inferenza.

Per ripetere la procedura di induzione locale, esportare prima `data/induction` come indicato nella sezione 2, poi eseguire:

```bash
python src/induce_rules.py --export data/induction --output results/induction --verifica
python src/induce_rules.py --export data/induction --output results/induction
```

Lo script conserva la logica storica a sei fasi, incluso lo schema JSON esplicito per Qwen. Il controllo preliminare richiede entrambi i checkpoint registrati. La procedura analizza 40 immagini senza etichette, rivela le classi soltanto dopo le osservazioni, induce regole separatamente per il problema binario e multiclasse, verifica le ipotesi sulle immagini pertinenti, le raffina, le verifica nuovamente e sintetizza le librerie finali. Le osservazioni, gli audit intermedi e le nuove librerie sono salvati nella directory di output indicata. Le regole rigenerate possono differire dalle originali. Lo script non sovrascrive le librerie fissate né le sostituisce automaticamente: per valutare nuove regole occorre una nuova configurazione registrata con la relativa impronta della richiesta.

Per l'induzione GPT, seguire `prompts/induction_gpt/PROMPT_01_WORK_ANALISI_CIECA.md` fornendo soltanto lo ZIP anonimo. Successivamente utilizzare `PROMPT_02_WORK_INDUZIONE_REGOLE.md` e il CSV separato delle etichette, conservando le osservazioni precedenti. La versione esatta del backend GPT e il livello di ragionamento originali non sono stati registrati. Non fornire al modello che induce le regole il dataset di valutazione della classificazione.

## 6. Valutazione dei risultati

```bash
# Singola campagna, fuori dal pilot originale
python src/evaluate.py results/2classi_t5_gemma4_off_regole_qwen35/full

# Confronto appaiato con T4 sugli stessi identificativi comuni
python src/evaluate.py results/2classi_t5_gemma4_off_regole_qwen35/full \
  --compare results/2classi_t4_gemma4_off/full \
  --scope outside-pilot --output results/t5_binary_comparison.json
```

Lo script calcola accuracy, macro-F1, balanced accuracy, precision, recall e F1 per classe, oltre alle matrici di confusione. Le generazioni fallite sono conteggiate come errori. Una campagna incompleta viene segnalata e non trattata come definitiva. I confronti appaiati richiedono predizioni complete su un sottoinsieme comune non vuoto e utilizzano il test esatto di McNemar. Usare `--scope common-htr` per confronti che includono T1 e `--scope balanced` per il controllo binario. Applicare una correzione per confronti multipli quando si riporta una famiglia di test: i p-value prodotti sono esplorativi, non corretti e assumono l'indipendenza delle scansioni. La stessa unità archivistica può contribuire con più scansioni.

## Struttura della repository

```text
src/
  common.py                 # Input fissati, SHA-256 e funzioni API
  prepare_dataset.py        # Identificazione scansioni ed export anonimo
  classify.py               # Motore unico T0–T5
  induce_rules.py           # Induzione locale con percorsi configurabili
  evaluate.py               # Valutazione della classificazione
  europeana.py              # Parser originale dei metadati XML
  transcribe.py             # Motore HTR originale
  prepare_htr_benchmarks.py  # Estrazione LAM e Leopardi
  evaluate_htr.py            # CER, WER e Word F1
  open_text.py / open_image.py # Pilot esplorativi originali
configs/                    # Manifest, selezioni e digest dei modelli
prompts/                    # Prompt originali di classificazione e induzione
rules/                      # Sei librerie originali
tests/                     # Test di regressione offline
docs/                      # Note dettagliate sulla riproducibilità
```
