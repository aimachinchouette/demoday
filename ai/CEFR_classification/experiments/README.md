# My other CEFR experiments

[Version française](README.fr.md)

I tried several models before choosing HistGradientBoosting for LingoRank. I kept this code in a separate experiments folder so that anyone who wants to repeat the experiments can do so without adding PyTorch, Transformers or the research tools to the main application.

This is the original research code from my training repository, with a few changes to let it read the original data split and cleaning manifests from the group's shared MLflow experiment. I have kept the feature extraction, training and validation calculations. The scripts use the `research` package name, so please run them from `ai/CEFR_classification/experiments` in the group repository. They are separate from the smaller `histgb` training package and do not replace the group's models or change the registered champion.

## What is included

| Experiment | Script | What I tried |
|---|---|---|
| M0 | `research/sentence_baseline.py` | Readability scores + logistic regression |
| M1a | same | TF-IDF + logistic regression, cleaning and class balancing |
| M1b | same | Linguistic features + HistGradientBoosting |
| M2 | `research/document_baseline.py` | Whole-document logistic regression and HistGradientBoosting |
| M3a / M3b | same | Sentence predictions and combined sentence/document features |
| M4s | `research/sentence_baseline.py` | PyTorch MLP on sentences |
| M4a / M4b | `research/document_baseline.py` | PyTorch MLP on document and combined features |
| M5a | `research/transformer_baseline.py` / [Kaggle notebook](notebooks/M5_distilbert_experiments.ipynb) | Frozen DistilBERT + logistic regression |
| M5b | [Kaggle notebook](notebooks/M5_distilbert_experiments.ipynb) | Fine-tuning DistilBERT |
| M5c | [Kaggle notebook](notebooks/M5_distilbert_experiments.ipynb) and `research/transformer_document.py` | Sentence transformer predictions, with or without document features |
| M6 | `research/llm_evaluator.py` | Zero-shot classification with local LLMs, not training |

I have also included the dataset loading and checking functions needed by these experiments, and the code I used to export the development sentences for private remote research. M5c needs the family-excluded sentence models that I trained separately. I have included my original Kaggle notebook, cleaned up and with explanations added, for the M5a, M5b and M5c sentence-model training steps.

## Where to start

- To train just the final calibrated HistGradientBoosting model, use the [HistGradientBoosting README](../cefr_models/histgb/README.md).
- To compare earlier models using the same development split, follow the setup and classical-model commands below.
- To repeat my DistilBERT experiments, follow the transformer section and open the [Kaggle notebook](notebooks/M5_distilbert_experiments.ipynb).
- To see the results of my original experiments without running anything, open `lingorank-cefr-classification` (experiment 5) in the shared MLflow server. The M0–M6 run names identify the approaches described here.

Nothing in this directory is required to run the backend. Training or evaluating another model does not automatically make it the model used by the group.

## What the files do

I have kept the `research` package name and the original module structure so that the imports still work. Not every file needs to be run directly. Some files contain functions used by several experiments.

### Training and model code

| File (inside `research/`) | What I use it for |
|---|---|
| `sentence_baseline.py` | Runs M0, M1a, M1b and M4s. Selects the features, balancing method and classifier, trains it and calculates validation scores. |
| `document_baseline.py` | Runs M2, M3a, M3b, M4a and M4b. Selects the algorithm and whether to use document features, sentence predictions or both. |
| `linguistic_features.py` | Counts words, estimates syllables and calculates other basic features from the text. |
| `document_features.py` | Builds whole-document features and the document classifier pipeline. |
| `hybrid_features.py` | Turns sentence-level probabilities into document-level features. It trains sentence models while excluding the relevant document families to avoid leaking related text into the features. |
| `neural_classifier.py` | Implements my small PyTorch neural network (MLP) as a classifier that can be used by the training scripts. |
| `transformer_features.py` | Loads the pretrained DistilBERT checkpoint and creates embeddings without updating its weights. |
| `transformer_audit.py` | Checks how long the texts are after tokenization before training the transformer models. |
| `transformer_baseline.py` | Trains the M5a classifier using frozen DistilBERT embeddings. |
| `transformer_document.py` | Trains and evaluates the M5c document classifiers using the sentence models prepared in the notebook, with or without the document features. |
| `llm_evaluator.py` | Sends a CEFR prompt to a local LLM and checks the answers against the validation labels (M6). It does not train the LLM. |

### Dataset code (`research/datasets/`)

| File | What I use it for |
|---|---|
| `catalogue.json` | Records the sources, exact dataset files, licences and checksums. |
| `frozen_partition.json` | Records which original split I used and how to verify the membership file. |
| `loader.py` | Loads the original JSON snapshots and checks that they match the catalogue. |
| `schema.py` | Converts source records into a common format, with a record ID, text, CEFR level and other information. |
| `normalization.py` | Makes text comparisons consistent and identifies identical or conflicting texts. |
| `audit.py` | Summarises the original datasets, their labels, lengths and duplicates (D00). |
| `fuzzy.py` | Finds candidate near-duplicate sentences for further review. |
| `fuzzy_audit.py` | Runs and records the near-duplicate checks (D02). |
| `families.py` | Groups related records into families so that they can stay together during splitting. |
| `title_audit.py` | Compares the content-based groups with groups that also use matching document titles. |
| `partitioning.py` | Contains the grouped splitting algorithm, which tries to keep the distribution of CEFR levels across sets. |
| `partition_audit.py` | Creates and examines candidate splits and provides a helper for reading their MLflow artifacts. |
| `frozen.py` | Loads the existing split, verifies checksums and membership, and gives training scripts access to the development data. |
| `balancing.py` | Implements the different ways I changed the training class distribution, including weights, oversampling and undersampling. |
| `__init__.py` | Defines the dataset package. |

The dataset scripts are useful for understanding how I prepared the data. To repeat my model training, use the **original saved split and cleaning manifests** instead of running the splitting scripts again. This folder does not include every original data-review or final-test script; the recorded manifests are still needed.

### Shared research tools

| File | What I use it for |
|---|---|
| `research/replay.py` | Finds the original partition and cleaning runs in the group's MLflow, even though their run IDs changed when I transferred them. It only reads those source runs. |
| `research/tracking.py` | Records Git information, dependency versions, input file checksums and run details in MLflow. |
| `research/runner.py` | Provides the shared experiment framework and measures the different phases of a run. |
| `research/greenops.py` | Uses CodeCarbon to estimate energy consumption and emissions. |
| `research/export_documents.py` | Creates local train and validation document files for M5c and M6. |
| `research/remote/export_development.py` | Exports the development sentences and manifests for private remote training, excluding the reserved test set. |
| `research/environment-snapshot.json` | Records the Python libraries installed in my original research environment. |
| `research/__init__.py`, `research/remote/__init__.py` | Define Python packages used by the imports. |
| `requirements.txt` | Lists the main Python dependencies. |
| `requirements-transformers.txt` | Lists the extra dependencies for the transformer experiments. PyTorch is installed separately for the machine in use. |
| `.gitattributes` | Preserves the original line endings of the dataset catalogue and frozen split file so their checksums stay valid. |
| `.gitignore` | Keeps Python bytecode, cache folders and the local `.venv` out of Git. Other outputs should be saved outside the repository. |
| `notebooks/M5_distilbert_experiments.ipynb` | My cleaned Kaggle notebook, including M5a, M5b and the sentence-model part of M5c, plus the local MLflow export. |
| `README.md` | This guide. |

## Setup

I used Python 3.11.17. I recommend a separate environment for these experiments. `requirements.txt` contains the main dependencies; `research/environment-snapshot.json` records the versions from my research environment. The snapshot is not a complete portable lockfile. PyTorch is optional for the classical models, but required for M4 and M5. Install the CPU or CUDA build that matches your own machine. My recorded PyTorch version was 2.15.0. For M5, also install `requirements-transformers.txt`.

Example with PowerShell (from the group repository root):

```powershell
Set-Location ai/CEFR_classification/experiments
conda create -n lingorank-experiments python=3.11.17 -y
conda activate lingorank-experiments
python -m pip install -r requirements.txt
```

If you already have a compatible research environment, use it instead. For M4 install PyTorch; for M5, after installing PyTorch:

```powershell
python -m pip install -r requirements-transformers.txt
```

The training scripts check that the Git working tree is clean so that I can link each MLflow run to the code that was used. This check covers the whole group repository, not just this folder. Commit your changes and keep unrelated local files outside Git or locally ignored before running a tracked experiment. There is no need to create a separate Git repository or make a separate remote.

Keep raw data, checkpoints and all training outputs outside this source folder. The original catalogue and partition lock have their original byte contents; do not reformat them or change line endings. Commit any source changes before rerunning a tracked experiment.

## Get the original data

I used four exact JSON snapshots. See `research/datasets/catalogue.json` for filenames, versions, access conditions and checksums. Obtain authorised copies of these snapshots. I have not included any text datasets in this folder. In particular, do not upload the snapshots or exports to a public repository or remote training service without checking the source licences and access conditions.

The scripts use the same frozen F2 train/validation partition as the selected model. They do not train on the reserved test set. D03a/D03b change the training data only. The original frozen membership and the cleaning manifests are in the shared MLflow research experiment.

Set the paths and the source MLflow address (the group's usual local port is 5001; change it to 5011 if that is your port):

```powershell
$env:LINGORANK_RESEARCH_ROOT = Join-Path $env:USERPROFILE 'lingorank-other-experiments-data'
$RawDir = Join-Path $env:LINGORANK_RESEARCH_ROOT 'raw'
New-Item -ItemType Directory -Force -Path $RawDir | Out-Null
$env:LINGORANK_SOURCE_TRACKING_URI = 'http://127.0.0.1:5001'
$env:LINGORANK_SOURCE_EXPERIMENT_ID = '5'
```

Place the four original files in `$RawDir`. Check that the input runs can be found:

```powershell
python -m research.replay
```

I originally used different run IDs on my own MLflow server. The helper looks for the completed frozen partition and D03 training-cleaning run, checks the partition membership hash and keeps the original parent IDs for the original checks. It does not change those runs. If there is more than one candidate, specify the correct imported run IDs in `LINGORANK_PARTITION_RUN_ID` and `LINGORANK_CLEANING_RUN_ID`; these are the actual IDs in the shared experiment, not the old local IDs. The partition artifact must match `1f412904625a61a34da8109a96ebe9289b8ef6effe3ee47477313a831f53a643`. The original cleaning run was `D03-training-cleaning-variants` and referred to partition `4b5625fa6e89498b9925ab12ebdd30a2`.

## Record new experiments separately

I recommend writing new experiment results to your own MLflow server first. For example, from a separate terminal with the research environment active, create a local data directory and start a server:

```powershell
$RunDir = Join-Path $env:USERPROFILE 'lingorank-other-experiments-data'
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $RunDir
mlflow server --backend-store-uri sqlite:///replay.db --host 127.0.0.1 --port 5002
```

In the original training terminal (still in the experiments folder):

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5002'
```

New tracked runs use `lingorank-cefr-reproduction`. The input MLflow URI is independent of the output URI. If the group agrees and dataset conditions allow, you can instead point the output URI to the shared tracking server; the experiment name is still separate. This does not register or promote any model. The classical and neural training scripts log metrics, parameters, predictions, reports and trained model artifacts to the chosen tracking server. Check the dataset and artifact-sharing permissions before using a shared server. The M5c document script writes local reports rather than logging runs directly. CodeCarbon's original country setting is France and measurements are machine-level estimates.

## Run the classical and neural models

These commands use the original command-line options. You can try different algorithms or balancing settings; `--help` lists the options. Start with one experiment, not all of them at once.

```powershell
# M0 - readability baseline
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation readability --balancing natural
# M1a - TF-IDF, oversampling
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation tfidf --balancing oversample --seed 42
# M1b - linguistic features
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation linguistic --balancing natural
# M2 - logistic regression on documents
python -m research.document_baseline --raw-dir "$RawDir" --algorithm logistic --balancing weighted --mode document
# M2 - my selected classifier before calibration
python -m research.document_baseline --raw-dir "$RawDir" --algorithm histgb --balancing weighted --mode document
# M3a - sentence predictions only
python -m research.document_baseline --raw-dir "$RawDir" --algorithm histgb --balancing weighted --mode sentence
# M3b - combined features
python -m research.document_baseline --raw-dir "$RawDir" --algorithm histgb --balancing weighted --mode hybrid
# M4s - neural sentence classifier
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation neural --balancing weighted
# M4a - neural document classifier
python -m research.document_baseline --raw-dir "$RawDir" --algorithm mlp --balancing weighted --mode document
# M4b - neural hybrid classifier
python -m research.document_baseline --raw-dir "$RawDir" --algorithm mlp --balancing weighted --mode hybrid
```

For sentence experiments, try `--variant D01`, `D03a` or `D03b` and `--balancing natural`, `weighted`, `strict`, `cap2`, `cap4`, `oversample` or `size_matched`. Some combinations of options are intentionally rejected. Use `--family-weighting` with natural TF-IDF and `--unique-vocabulary` with oversampled TF-IDF to repeat the respective controls. The original source reports and MLflow run parameters show which combinations I actually used. Do not compare sentence and document scores as if they were from the same validation set.

## Try the transformer models

### M5a: Frozen DistilBERT

The script needs a local copy of `distilbert/distilbert-base-uncased` in a folder named after its exact 40-character checkpoint revision. Use the original revision recorded in the M5a run in MLflow if reproducing my results. This includes the original safetensors weights, tokenizer files, licence and `provenance.json` (fields: `model_id`, `revision`, `checkpoint_type: pretrained_base`, `previous_lingorank_weights: false`, `licence: apache-2.0`). The script checks this information and fingerprints the files. It does not use or download my old LingoRank weights.

```powershell
# Set $ModelDir to the authorised pretrained snapshot folder first.
python -m research.transformer_audit --raw-dir "$RawDir" --model-dir "$ModelDir"
python -m research.transformer_baseline --raw-dir "$RawDir" --model-dir "$ModelDir" --variant D01 --balancing natural --device cpu
```

The audit checks token lengths. Use `--device cuda` only if a compatible GPU is available. The other cleaning and balancing options are available with `--help`. This trains the logistic regression classifier, not the pretrained transformer.

### M5b: Fine-tuning DistilBERT

I ran these experiments on Kaggle. My original notebook is now in [notebooks/M5_distilbert_experiments.ipynb](notebooks/M5_distilbert_experiments.ipynb). It includes the six M5a frozen-embedding experiments, the three M5b fine-tuning experiments, the M5c sentence-model training and my MLflow export.

I kept the same DistilBERT checkpoint revision, seed, batch sizes, training settings and validation rules. I removed the temporary troubleshooting cells and made the input path configurable. The notebook requires a GPU with CUDA.

#### Prepare the Kaggle input

First, prepare the original development sentence files for D01, D03a and D03b. I used the private remote research export script. Only use this procedure if you have the necessary permission to process the source datasets on Kaggle. The approval flag is not a substitute for checking the dataset terms. Do not export the reserved test set.

Run from the experiments directory, after following the earlier setup instructions:

```powershell
$SentenceExport = Join-Path $env:LINGORANK_RESEARCH_ROOT 'development-sentences'
python -m research.remote.export_development --raw-dir "$RawDir" --output-dir "$SentenceExport" --confirm-private-research
```

The export script requires a clean Git working tree. Use fresh output directories for both exports. These files contain development text, so keep them out of Git.

For M5c, I also need the family IDs of the training and validation documents. Prepare the local document data first:

```powershell
$Documents = Join-Path $env:LINGORANK_RESEARCH_ROOT 'development-documents'
python -m research.export_documents --raw-dir "$RawDir" --output "$Documents"
```

I keep the document texts locally. The notebook only needs their record and family IDs. The following code checks that the two exports use the same frozen partition and creates `document_families.json` without including document text.

```powershell
@'
import hashlib
import json
import sys
from pathlib import Path

sentences, documents = map(Path, sys.argv[1:])
sentence_manifest = json.loads((sentences / "manifest.json").read_text(encoding="utf-8"))
document_manifest = json.loads((documents / "document_manifest.json").read_text(encoding="utf-8"))
assert sentence_manifest["test_included"] is False
assert document_manifest["test_included"] is False
assert sentence_manifest["partition_manifest_sha256"] == document_manifest["partition_manifest_sha256"]

families = {}
for name, count in (("train", 471), ("validation", 157)):
    metadata = document_manifest["files"][name]
    payload = (documents / metadata["filename"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == metadata["sha256"]
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    assert len(rows) == count
    families[name] = [
        {"record_id": row["record_id"], "family_id": row["family_id"]}
        for row in rows
    ]
    assert len({row["record_id"] for row in families[name]}) == count

assert not (
    {row["family_id"] for row in families["train"]}
    & {row["family_id"] for row in families["validation"]}
)
(sentences / "document_families.json").write_text(
    json.dumps(families, indent=2), encoding="utf-8"
)
'@ | python - "$SentenceExport" "$Documents"
```

Include the research source package with the private input:

```powershell
New-Item -ItemType Directory -Force "$SentenceExport\\research-code" | Out-Null
Copy-Item -Recurse -Path ".\\research" -Destination "$SentenceExport\\research-code\\research"
```

The notebook can also use the research package from another mounted directory by setting `LINGORANK_RESEARCH_SOURCE`. Check the input folder before uploading. It should contain the sentence development export, the document family metadata and the research source code, not the document texts, model weights, credentials or reserved test data. Keep the input private and follow the source licence terms.

Open the notebook on Kaggle and attach this input. Enable a GPU and internet access to install any missing packages and download the pinned DistilBERT checkpoint. The notebook detects the sentence export from its manifest, or you can set `LINGORANK_KAGGLE_DATA` to the input directory yourself. Run the sections in order in a fresh session.

The results are saved locally on Kaggle, including `lingorank-m5a-results.zip`, `lingorank-m5b-results.zip`, `lingorank-m5c-encoders.zip` and `lingorank-mlflow-transfer.zip`. The notebook does not register a model or write to the group's shared MLflow server.

### M5c: Transformer document classifiers

I used sentence models that exclude the training document families. The Kaggle notebook trains these models if needed, or reuses the corresponding M5b checkpoint if there is no overlap.

Extract `lingorank-m5c-encoders.zip` outside the repository. The encoder directory should contain `sentence_dataset_manifest.json`, `document_families.json`, and both `M5c-D01-natural/` and `M5c-D03a-weighted/`, each with `sentence_model/` and `sentence_model_report.json`.

Use the local document export prepared above. Set `$Encoders` to the extracted encoder package directory:

```powershell
$Output = Join-Path $env:LINGORANK_RESEARCH_ROOT 'm5c-reproduction'
python -m research.transformer_document --documents "$Documents" --encoders "$Encoders" --output "$Output" --device cpu
```

This fits the document classifiers and writes local validation reports. The source checks family membership and whether required retraining took place. I have not included the original checkpoints in Git; these need to be generated by the notebook or obtained from the original authorised research artifacts.

## M6: Try local LLMs

This was an evaluation, not training. I tested Qwen2.5 1.5B Instruct, SmolLM2 1.7B Instruct and Qwen3 4B Instruct 2507 using quantized GGUF checkpoints. The original prompt and evaluation code are in `research/llm_evaluator.py`. It expects a compatible local llama.cpp server listening at `http://127.0.0.1:8081` with the original model and matching runtime settings. The model and runtime provenance JSON files must contain the original identifiers, revisions, checksums and runtime details (see the M6 MLflow artifacts and source). Prepare `$Documents` as above; then set `$ModelProvenance`, `$RuntimeProvenance` and a new `$Output` outside the source folder:

```powershell
python -m research.llm_evaluator --documents "$Documents" --model-provenance "$ModelProvenance" --runtime-provenance "$RuntimeProvenance" --output "$Output"
```

## Checks and limitations

The smaller [HistGradientBoosting training package](../cefr_models/histgb/README.md) is still the recommended way to reproduce the final calibrated model. The source here is for exploring my earlier experiments. I have kept the original model code and frozen dataset checks, and separated the source and output tracking addresses. I checked the Python syntax, imports and original catalogue checksum when preparing this code for the group. I also tested the lookup of the imported MLflow runs using simulated responses. I have not rerun these experiments against the group's live MLflow server or the original data using this code. Exact results may differ if dependency or checkpoint versions differ. The Kaggle notebook is based on my original notebook. The training cells were preserved, and the code cells were checked for valid Python syntax. I have not rerun it on a GPU since cleaning it up. The original data and generated checkpoints are still needed to reproduce the transformer results. No raw texts or model binaries are included here.
