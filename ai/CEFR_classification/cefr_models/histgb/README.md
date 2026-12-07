# HistGradientBoosting CEFR classifier

[Version française](README.fr.md)

## Why I chose this model

I wanted to build a model that could estimate the reading difficulty of English articles for LingoRank. The model predicts one of the six CEFR levels: A1, A2, B1, B2, C1 or C2.

One of my main goals was to keep the model small and fast enough to run on a CPU, without needing a GPU or a paid AI service.

I tried several approaches during my research, including readability scores, TF-IDF, models based on linguistic features, neural networks, transformers, combinations of sentence and document features, and LLMs.

In the end, I chose `M2-D01-histgb-weighted`, a HistGradientBoosting model trained on 32 features extracted from whole documents. It did not have the highest validation score of all the models I tested, but it gave me a better balance between accuracy on news articles, the size of its prediction errors and the resources needed to run it.

I have kept the code needed to reproduce this model in this folder. The code for my earlier models is in the [experiments folder](../../experiments/README.md), and the original results are in MLflow. The two folders are separate so that reproducing the selected model does not require PyTorch or Transformers.

## What each file does

If you only want to use the current classifier in LingoRank, you do not need to train it again. The backend already loads it from MLflow. If you want to understand the model or repeat my training, this is where to look:

| File | Why I included it |
|---|---|
| `train.py` | The main training script. It loads the original split, fits the classifier, calibrates the probabilities on the validation set and saves the results. It also has a command for retrieving the original split from MLflow. |
| `prepare_data.py` | Reads the source datasets, checks the labels and file checksums, identifies duplicates and verifies the saved split. I combined the relevant data preparation functions here so this package can run on its own. |
| `linguistic_features.py` | Calculates the 26 basic features from the text, including word lengths, estimated syllables, vocabulary and punctuation. |
| `document_features.py` | Adds six sentence-length features, adjusts the readability scores for whole documents and creates the scikit-learn pipeline. |
| `catalogue.json` | Lists the four original dataset sources, filenames, versions, licences and checksums. It contains information about the datasets, not the texts themselves. |
| `frozen_partition.json` | Records the original F2 split and the checksum and MLflow location of the full membership file. It is not the membership file itself. |
| `requirements.txt` | Lists the Python libraries and versions needed for this smaller training package. |
| `test_histgb.py` | Contains nine checks using example texts and synthetic data, covering features, model training, calibration and data checks. |
| `__init__.py` | Makes this folder a Python package so the scripts can be run with `python -m cefr_models.histgb.train`. |
| `.gitattributes` | Tells Git not to change the line endings of the two JSON configuration files, because that would change their checksums. |
| `README.md` | Explains what I did, the results and how to repeat the training. |

I kept this version of the training code separate from my earlier experiments. Some feature and data preparation functions therefore appear in both folders. The selected model's calculations are based on the original code, but the smaller script combines training and calibration into one command. It does not run the entire original research process or publish a new model.

## 1. Data preparation

I used four English datasets available through UniversalCEFR.

| Dataset | Type of text | Number of records | Reported licence |
|---|---|---:|---|
| CEFR-SP | Sentences | 10,004 | CC BY-NC-SA 4.0 |
| ReadMe++ | Sentences | 2,822 | CC BY-NC-SA 4.0 |
| ELG-CEFR-EN | Documents | 712 | CC BY-NC 4.0 |
| Cambridge Exams | Documents | 331 | CC BY-NC-SA 4.0 |
| **Total** | | **13,869** | |

### Cleaning the data

Before training any models, I checked the datasets and made sure that they used the same six CEFR labels.

For duplicate detection, I standardised the way characters are stored (for example, two different computer representations of é) and removed differences in whitespace. I kept differences in upper and lower case and did not change the original text used for training.

I removed:

- 114 records with intermediate or non-standard CEFR labels;
- 144 duplicate copies;
- 2 records involved in conflicting labels;
- 1 record because of a problem with its structure.

When identical texts had different CEFR labels, I excluded the conflicting group rather than trying to decide which label was correct.

This left me with 13,608 records: 12,821 sentences and 787 documents. I called this cleaned version of the dataset `D01`.

### Train, validation and test split

I wanted to avoid data leakage between the three sets. A random split of individual records could put very similar texts, or extracts from the same document, in both the training and test sets.

To reduce this risk, I grouped related records into families. If two records were connected through other related records, they belonged to the same family. I also grouped documents from the same source when their titles matched after normalization. I called this grouping method `F2`.

I assigned whole families to a single set, using a seed of 42, and saved the final split before training the models.

| Set | Sentences | Documents | Document families |
|---|---:|---:|---:|
| Training | 7,694 | 471 | 196 |
| Validation | 2,563 | 157 | 61 |
| Test | 2,564 | 159 | 70 |
| **Total** | **12,821** | **787** | **327** |

For the selected model, I only trained on the 471 documents. The sentences were used in other experiments, but are still included in the checks on the original split.

I used the 157 validation documents to compare models and calibrate the probabilities. I kept the 159 test documents separate until I had chosen and frozen the final model and defined the checks it needed to pass.

### Where to find the data

I have not included the raw datasets in the repository. `catalogue.json` contains their sources, exact versions, download links, licences and SHA-256 checksums (used to check that the files have not changed).

The `frozen_partition.json` file describes the original split. The full list of records and the set they belong to is stored in MLflow. The instructions below explain how to retrieve it.

`prepare_data.py` checks the original files, repeats the cleaning rules and verifies the saved split, including the number of records and that families do not overlap between sets. It uses my existing split rather than creating a new one.

The datasets were approved in my catalogue for local academic research. Before downloading, sharing or using them for another purpose, the licences and source conditions need to be checked, particularly the Cambridge publisher conditions and the difference in licence information for ELG. The code does not automatically download any of the datasets.

## 2. Feature engineering

Instead of giving the model the raw text directly as numerical input, I extract information about each document. For example, an article with longer sentences, more complex words and a wider range of vocabulary may be more difficult to read.

I used regular expressions, word counts and small lists of words to calculate the features. This means I do not need a pretrained language model to extract them.

| Features | What they measure |
|---|---|
| `word_count`, `character_count` | Length of the text |
| `mean_word_length`, `word_length_std`, `maximum_word_length`, `long_word_ratio` | Average, variation and maximum word length, and proportion of words with at least 7 characters |
| `syllables_per_word`, `polysyllabic_word_ratio` | Estimated number of syllables per word and proportion of words with at least 3 syllables |
| `flesch_reading_ease`, `flesch_kincaid_grade` | Readability scores based on sentence length and estimated syllables |
| `unique_word_count`, `type_token_ratio`, `hapax_ratio` | Vocabulary variety, including the proportion of words that appear only once |
| `connective_ratio`, `subordinator_ratio`, `pronoun_ratio`, `modal_ratio`, `suffix_ratio` | Use of connecting words, words introducing subordinate clauses, pronouns, modal verbs and selected word endings |
| `comma_count`, `semicolon_count`, `colon_count`, `parenthesis_count`, `quotation_count`, `question_mark_count`, `exclamation_mark_count` | Use of punctuation |
| `digit_ratio` | Proportion of characters that are digits |
| `sentence_count`, `mean_sentence_words`, `sentence_length_std`, `maximum_sentence_words`, `p90_sentence_words`, `long_sentence_ratio` | Number and length of sentences, including the 90th percentile and proportion of sentences with at least 20 words |

`linguistic_features.py` calculates the 26 basic features. `document_features.py` adjusts the readability scores for whole documents and adds 6 features based on sentence lengths, giving a total of 32 features.

The order of the features is fixed in `DOCUMENT_FEATURES`. Empty or invalid numerical inputs are rejected. The word, syllable and sentence counts are estimates, so these features are useful indicators of difficulty, not a complete analysis of English grammar or vocabulary.

## 3. Other models I tried

I did not start with HistGradientBoosting on whole articles. I worked through a number of models, starting with simple baselines and gradually trying more complex approaches. I wanted to see whether a more complex model would actually improve the predictions enough to justify the extra resources it needed.

I used MLflow to keep track of the experiments. The codes M0 to M6 below are the names I used for the different stages of model development. M7 to M9 cover the later comparison, performance tests, calibration and final test.

### From readability scores to sentence classification (M0, M1a and M1b)

- **M0 — Readability:** I started with readability features and logistic regression. This gave me a simple baseline based on the length of words and sentences and the estimated number of syllables. I tested both the original class distribution and class weighting.
- **M1a — TF-IDF and logistic regression:** I wanted to see whether the words and groups of words in a sentence were enough to predict its level. I also used this model to compare different ways of cleaning and balancing the training data. I tried class weights, undersampling, oversampling and controls on the size of the training set and vocabulary. I repeated some runs with different random seeds (42, 43 and 44).
- **M1b — Linguistic features and HistGradientBoosting:** Instead of focusing on which words appeared, I used 26 features describing the sentence itself. I tested the original class distribution, class weighting and oversampling. This helped me see whether the features I had created could be useful for CEFR classification.

These are some of my recorded results from the earlier experiment comparisons on the sentence validation set (2,563 sentences). They are representative configurations, not every combination of cleaning method, class balancing and seed that I tried.

| Experiment | Model / training configuration | Accuracy | Macro F1 |
|---|---|---:|---:|
| M0 | Readability + logistic regression, natural | 48.77% | 31.67% |
| M0 | Readability + logistic regression, weighted | 34.49% | 30.88% |
| M1a | TF-IDF + logistic regression, D09 oversampling, seed 42 | 46.86% | 39.92% |
| M1a | TF-IDF + logistic regression, D09 oversampling, seed 44 | — | 39.95% |
| M1b | Linguistic features + HistGradientBoosting, natural | 48.38% | 40.38% |
| M1b | Linguistic features + HistGradientBoosting, weighted | 42.37% | 38.68% |
| M1b | Linguistic features + HistGradientBoosting, oversampled | 43.15% | 38.70% |

I found that changing the way I balanced the classes did not always improve the results. For example, class weighting reduced the accuracy and macro F1 of M1b compared with the original class distribution. This was one reason I kept testing different approaches rather than assuming that a balanced dataset would always give me a better model.

### Moving from sentences to whole documents (M2 and M3)

LingoRank is intended to classify articles, so I wanted to test whether I could get better results by using information from the entire text.

- **M2 — Whole documents:** I added six sentence-length features to the original 26 linguistic features and adjusted the readability calculations for whole documents. I tested logistic regression and HistGradientBoosting, with and without balanced class weights.
- **M3a — Sentence predictions:** I split a document into sentences, predicted a probability for each CEFR level for each sentence, and summarized those predictions into 14 features. A second model then predicted the level of the whole document.
- **M3b — Combination of sentence and document features:** I combined the 14 features from M3a with the 32 document features from M2. I wanted to see if the distribution of easy and difficult sentences added useful information. When preparing the sentence predictions used for training, I kept related texts out of the sentence model's training data to reduce leakage.

### Neural networks (M4)

I also tried a small neural network (MLP) using PyTorch. I wanted to compare a neural network with the traditional machine learning models using similar inputs, rather than changing both the input features and the learning algorithm at the same time.

I trained three versions:

- **M4s:** a sentence classifier using the linguistic features, with the original class distribution and class weighting;
- **M4a:** a neural network using the whole-document features;
- **M4b:** a neural network using the combined sentence and document features.

The sentence model reached 48.73% accuracy and 34.71% macro F1 with the original class distribution. With class weighting, it reached 41.40% accuracy and 37.94% macro F1. The document results are shown in the table further down. Neither document MLP improved on my best HistGradientBoosting model.

### Transformers (M5a, M5b and M5c)

I then wanted to compare the features I had created myself with features learned by a pretrained language model. I used DistilBERT and tested three different ways of using it.

- **M5a — Frozen DistilBERT:** I used the pretrained model to convert each sentence into an embedding (a vector representing the text). I kept DistilBERT's weights unchanged and trained a logistic regression classifier on those embeddings. I compared the original training data (`D01`) with two additional cleaning versions (`D03a` and `D03b`), with and without class weights.
- **M5b — Fine-tuned DistilBERT:** Instead of keeping the pretrained weights unchanged, I trained the transformer for the CEFR classification task. I ran these experiments on Kaggle and compared natural and weighted training configurations.
- **M5c — Transformer hybrid:** I used sentence-level transformer predictions to build features for whole documents, both on their own and together with the original document features. I tested logistic regression and HistGradientBoosting as the final document classifier, using the D01 and D03a training configurations. I also kept related families separate when generating the sentence predictions used during training.

Here are the main DistilBERT sentence validation results:

| Experiment | Training configuration | Accuracy | Macro F1 |
|---|---|---:|---:|
| M5a | D01 natural | 56.85% | 49.87% |
| M5a | D03a natural | 56.73% | 50.29% |
| M5a | D03b natural | 56.46% | 49.86% |
| M5b | D01 natural | **61.92%** | 55.16% |
| M5b | D03a natural | 61.84% | 53.15% |
| M5b | D03a weighted | 58.60% | **57.15%** |

Fine-tuning improved the sentence classification results compared with using frozen embeddings. The weighted fine-tuned model had the highest macro F1 in this table, even though its accuracy was lower than the natural D01 model. This illustrates why I looked at both metrics.

### Comparing the document models

The following models were evaluated on the same 157 validation documents. Some used only the document training data, while others also used sentence training data. I kept the document validation set fixed so that I could compare their predictions on the same texts.

| Experiment | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Baseline | Always predict the most common training class | 23.57% | 6.36% |
| M2 | Logistic regression, natural | 66.24% | 67.68% |
| M2 | Logistic regression, weighted | 62.42% | 63.62% |
| M2 | HistGradientBoosting, natural | 66.88% | 64.85% |
| **M2** | **HistGradientBoosting, weighted (selected)** | **69.43%** | **70.08%** |
| M3a | Sentence prediction features + HistGradientBoosting | 47.13% | 39.24% |
| M3b | Combined sentence and document features + HistGradientBoosting | 71.97% | 70.52% |
| M4a | Neural network, document features | 54.78% | 55.67% |
| M4b | Neural network, combined features | 61.15% | 63.57% |
| M5c | Transformer hybrid + weighted HistGradientBoosting, D01 natural | 73.89% | 72.45% |
| M5c | Transformer hybrid + weighted HistGradientBoosting, D03a weighted | **74.52%** | **74.90%** |

The M3a results showed that summarizing sentence predictions alone was not enough. Adding the whole-document features in M3b gave much better results. The best M5c model improved the validation macro F1 by about 4.82 percentage points compared with M2, but also needed DistilBERT to make its predictions.

I did not compare the sentence validation scores directly with the document validation scores because they measure performance on different types of text. I also did not run the reserved test set on all these models: I kept it for the model I selected at the end.

### LLMs (M6)

I also wanted to see if I could use an LLM directly to classify an article, without training a separate classifier. I tested three small, quantized instruction models with a prompt asking them to return a CEFR level (zero-shot classification):

| Model tested | MLflow run prefix |
|---|---|
| Qwen2.5 1.5B Instruct | `M6-Qwen2.5-1.5B-Instruct-GGUF-Q4_K_M-zero-shot` |
| SmolLM2 1.7B Instruct | `M6-SmolLM2-1.7B-Instruct-GGUF-Q4_K_M-zero-shot` |
| Qwen3 4B Instruct 2507 | `M6-Qwen_Qwen3-4B-Instruct-2507-GGUF-Q4_K_M-zero-shot` |

Quantization reduces the memory needed to store a model. Even with smaller models, an LLM introduces different runtime requirements and requires checking that its response contains a valid CEFR level. I also included Qwen3 in the historical news experiments, along with a constant B2 baseline and the older LingoRank C2 model.

I have not included numerical LLM scores or scores for every individual training variant in this README; the corresponding runs are available in the shared MLflow research experiment (experiment 5). A dash in a results table means I have not included a confirmed value for that metric here, not that it was zero.

### How I narrowed down the choice (M7 to M9)

By this point I had three main supervised candidates for article classification: M2, M3b and M5c. I did not just want to select the model with the highest validation F1 score.

I compared inference time, model size and estimated energy consumption on my machine (M7 and M7b). I then tested the candidates on the same 30 historical news articles (M8). M2 correctly classified 17 of the articles, while M3b and M5c each correctly classified 14. M2 also had lower average CEFR-level error on those articles. This is a small sample, but it was closer to the type of text that LingoRank would actually process.

I chose M2 because it offered a good compromise between the predictions on news articles, the size of the mistakes and the cost of running the model. I then calibrated its probabilities (M9a), checked for overlap between the historical news and development data (M9b), saved the final model and its configuration (M9c), and evaluated it on the reserved test set (M9d).

### Trying the other models

I have included the code and instructions for the earlier experiments in the [experiments folder](../../experiments/README.md), including my [Kaggle notebook](../../experiments/notebooks/M5_distilbert_experiments.ipynb) for DistilBERT. The following sections explain the selected M2 model in more detail.

## 4. Model training

I used a scikit-learn Pipeline with two steps:

1. `DocumentFeatures` converts each text into the 32 numerical features.
2. `HistGradientBoostingClassifier` learns to predict the CEFR level.

HistGradientBoosting is a boosting algorithm based on decision trees. I did not need to scale the features for this model. I also kept the documents in a consistent order using their original record IDs.

The training data was not evenly distributed across the six classes:

| CEFR level | Training documents |
|---|---:|
| A1 | 14 |
| A2 | 77 |
| B1 | 109 |
| B2 | 97 |
| C1 | 94 |
| C2 | 80 |
| **Total** | **471** |

Rather than oversampling the smaller classes, I used `class_weight="balanced"` so that examples from less common classes had more weight during training.

These are the hyperparameters I selected:

| Parameter | Value |
|---|---|
| `learning_rate` | 0.1 |
| `max_iter` | 100 |
| `max_leaf_nodes` | 15 |
| `min_samples_leaf` | 10 |
| `l2_regularization` | 1.0 |
| `early_stopping` | False |
| `class_weight` | balanced |
| `random_state` | 42 |

## 5. Calibrating the probabilities

The model returns a probability for each CEFR level. I wanted these probabilities to give a more realistic idea of how confident the model was in its predictions.

I compared the original probabilities, temperature scaling and logistic calibration using 5-fold cross-validation on the validation set. I kept related documents in the same fold and tried to maintain the class distribution across folds.

I chose temperature scaling because it improved the probabilities without changing the predicted CEFR levels. After comparing the methods, I fitted the final temperature using all 157 validation documents. The temperature was `1.7156277842013357`.

For anyone interested in the implementation, the formula is:

```python
softmax(log(clip(p, 1e-12, 1)) / T)
```

Here `p` represents the original class probabilities and `T` is the temperature. I searched for a temperature between 0.05 and 20 by minimizing the negative log-likelihood on the log-temperature scale. The predicted class is still the class with the highest probability.

I did not use the test set for calibration. I also did not set a confidence threshold that would automatically prevent the model from returning a prediction.

The training script in this folder repeats the selected temperature-scaling method, including the five folds and final fit on the validation set. It does not repeat the logistic calibration experiment.

## 6. Results

These are the results of my original experiments in MLflow. They are not results from a new training run using the code in this folder.

| Metric | Validation (157 documents) | Test (159 documents) | Historical news (30 articles) |
|---|---:|---:|---:|
| Accuracy | 69.43% | 76.73% | 56.67% |
| Balanced accuracy | 71.12% | 76.80% | 65.52% |
| Macro F1 (all 6 classes) | 70.08% | 76.48% | 40.95% |
| MAE in CEFR levels | 0.3694 | 0.2704 | 0.4667 |
| Within one CEFR level | 93.63% | 97.48% | 96.67% |
| Quadratic weighted kappa | 0.8723 | 0.9066 | 0.5041 |

I used several metrics because accuracy alone does not tell the whole story:

- **Accuracy:** percentage of predictions that match the expected level exactly.
- **Balanced accuracy:** average recall across the classes present in the reference labels, so the most common classes do not dominate the score.
- **Macro F1:** average F1 score, giving each of the six classes the same importance.
- **MAE (Mean Absolute Error):** average number of CEFR levels between the prediction and the expected level. Predicting B2 instead of B1 gives an error of 1.
- **Within one level:** percentage of predictions that are correct or only one level away from the correct answer.
- **Quadratic weighted kappa:** a measure of agreement that takes chance into account and penalizes larger mistakes more heavily.

For this project, I consider the size of the error important. For example, predicting B1 instead of B2 is less of a problem for a reader than predicting A1 instead of C2.

### Why I selected HistGradientBoosting

I tested the main candidate models on the same collection of 30 historical news articles, since articles are what LingoRank is intended to classify.

| Model | News accuracy | Macro F1 (reference levels present) | MAE in CEFR levels |
|---|---:|---:|---:|
| M2 — HistGradientBoosting (selected model) | 56.67% | 61.43% | 0.4667 |
| M3b — Combination of sentence and document features | 46.67% | 54.68% | 0.5667 |
| M5c — Transformer hybrid | 46.67% | 55.22% | 0.5667 |

The best transformer hybrid had better development validation results, but M2 performed better on this news collection and required fewer resources to run.

For M2, the macro F1 on the CEFR classes present in the news reference labels was 61.43%, compared with 40.95% when including all six classes. These two scores use different calculations and should not be compared directly.

I also checked the news articles against the development data and did not find any text overlap using my chosen checks. However, 30 articles is a small sample, and the way the articles were labelled by reviewers also limits what I can conclude from these results.

### Final test and calibration results

The selected model passed all 14 checks I had defined before running the final test, and returned a prediction for every test document. I did not use these results to change the model or the calibration.

| Calibration metric on the test set (lower is better) | Before | After |
|---|---:|---:|
| Negative log-likelihood | 0.7738 | 0.7037 |
| Brier score | 0.3794 | 0.3696 |
| Expected calibration error (5 bins) | 0.0944 | 0.0781 |

The first two metrics measure the quality of the predicted probabilities. Expected calibration error compares the confidence of the model with how often it is correct. All three improved, and none of the predicted CEFR levels changed.

### Results on the group's datasets

After registering my model in the shared MLflow, I also ran the group's existing evaluation script on two of the group's test datasets.

| Dataset | Accuracy | Macro F1 |
|---|---:|---:|
| Basic | 20.20% | 16.79% |
| Near-duplicate filtered | Not available in the console output I recorded | 15.21% |

These results were much lower than my original document-level results. Most texts in these datasets are short, whereas I trained my model on whole documents. I think text length could be part of the explanation, but differences in the sources and CEFR labels could also play a role.

I have kept these results in MLflow. I have not checked whether the group test sets overlap with my original training data, and I would not use these results alone to claim that my model is better than the other group models. I would need to compare them on the same representative article dataset.

## 7. Performance and GreenOps

One advantage of this model is that it is small and does not require a GPU for predictions.

| Measurement | Result |
|---|---:|
| Saved classifier file size (excluding dependencies) | 342,230 bytes (about 334 KiB) |
| Average prediction time in 3 sustained CPU tests | 7.86 ms per document |
| Average throughput in those CPU tests | About 127 documents/second |
| Average prediction time on the reserved test set | 9.93 ms |
| 95th percentile prediction time on the reserved test set | 15.34 ms |

These values were measured on my original test machine and will vary with the hardware and the documents being processed.

I used CodeCarbon to estimate energy consumption and CO2 emissions during my experiments. The two evaluations on the group's datasets each recorded around 8.79–8.80 mg of CO2 equivalent. CodeCarbon measures or estimates resource use on the machine, not just the energy used by this particular model. I did not measure energy used by remote AI providers.

I have not included the full original energy measurement framework in this folder. The detailed measurements are still available in the original MLflow runs.

## 8. How to reproduce the training

I used Python 3.11.17. The main dependencies and their versions are listed in `requirements.txt`. This is not a complete lockfile for every indirect dependency, so I recommend using a separate Python environment rather than changing the group's backend environment.

### Install the dependencies and run the checks

From `ai/CEFR_classification` in the group repository, with Python 3.11.17:

```powershell
python -m pip install -r cefr_models/histgb/requirements.txt
python -m unittest cefr_models.histgb.test_histgb -v
```

### Prepare the data

Obtain the four original JSON dataset files listed in `catalogue.json`, once their access and use are authorized. Put them in a directory outside Git. Do not use the group's preprocessed CSV files or newer dataset versions if the aim is to reproduce my original results.

The following example uses PowerShell and keeps the datasets and training outputs outside the repository. Place the four snapshots in `$RawDir` before training.

```powershell
$ResearchDir = Join-Path $env:USERPROFILE 'lingorank-histgb-reproduction'
$RawDir = Join-Path $ResearchDir 'raw'
$Membership = Join-Path $ResearchDir 'membership.json'
New-Item -ItemType Directory -Force -Path $RawDir | Out-Null
```

Retrieve the original list of records in each set from the shared MLflow experiment. This command looks for the matching file using its SHA-256 checksum, rather than relying on the old local run ID.

```powershell
python -m cefr_models.histgb.train fetch-membership --tracking-uri http://127.0.0.1:5001 --experiment-id 5 --output "$Membership"
```

Change the MLflow address if necessary. The group's default is port 5001, but I used port 5011 on my machine.

If the command cannot find the file, the original artifact is `partition_audit/membership.json`. Its expected SHA-256 checksum is:

```text
1f412904625a61a34da8109a96ebe9289b8ef6effe3ee47477313a831f53a643
```

Obtain an authorized copy of that file instead of generating a new split.

### Train and calibrate the model

```powershell
python -m cefr_models.histgb.train train --raw-dir "$RawDir" --membership "$Membership" --output "$ResearchDir/m2-reproduction"
```

The output directory must not already exist. The script checks the files and data split, trains the model, fits the calibrator and saves three files:

| Output | What it contains |
|---|---|
| `document_model.joblib` | The trained scikit-learn pipeline, including feature extraction and HistGradientBoosting. |
| `temperature_calibrator.json` | The temperature calculated using the validation documents, the CEFR class order and other calibration settings. |
| `training_report.json` | The results and information needed to compare a new run with my original training. |

Keep these files outside Git. They are new training outputs, not replacements for the model currently used by the group. The report includes validation metrics, results from the calibration folds, per-class scores, confusion matrices, parameters, dependency versions and file checksums.

To also log the results to MLflow, add the following options to the training command:

```text
--tracking-uri http://127.0.0.1:5001 --experiment-id 5
```

This creates a new run called `M2-HistGB-reproduction` without replacing the original research results. It logs the training report, parameters and metrics, not the newly trained model file. Leave out the MLflow options if you only want local results.

The original validation scores and temperature are my reference values for checking the reproduced model. The saved model file does not have to be identical byte for byte, because the package name and software versions can affect how the file is saved.

I have run nine automated checks using synthetic data on this smaller training package. I have not rerun training on the full original dataset with this package yet. The code also does not repeat the original final test or the separate source verification procedure. Those results are available in the research history. The training command does not allow access to the reserved test set.

## 9. MLflow and the group project

The version of the model currently used by the group is:

```text
models:/english-cefr-classifier-histgb/2
```

The group uses the `champion` alias, which pointed to version 2 when I prepared this handover:

```text
models:/english-cefr-classifier-histgb@champion
```

Version 2 fixes a Windows-specific file path in the first MLflow package. I did not retrain the model or change the features or calibration. The evaluator version is still 1.0.0.

The original classifier file has the following SHA-256 checksum:

```text
25e02e43d3c3d17e11c444f4bacdd5709c36ceb490f652ada2973a264d3bdc43
```

The registered model takes a Pandas DataFrame with a `text` column and returns `cefr_level` along with the six `probability_<level>` columns.

The registered model uses the original `research` Python package. The training code here uses `cefr_models.histgb`. A new model trained with this code would need to be packaged and registered separately; its files should not directly replace those of the existing registered model. There is no need to change the group's model factory to use the current MLflow model.

### Where to find my experiments

I transferred 110 original research runs into the shared MLflow experiment `lingorank-cefr-classification` (experiment 5). I also created a summary run in the group's `CEFR_classification` experiment (experiment 4), so the main results are available alongside the other group models.

| Experiment | Run | Run ID |
|---|---|---|
| 5 | M2 training | `05546f192d3f412eacf951fe10e69d30` |
| 5 | M8 news evaluation | `5a387cb0f96a48079394704f6bb891ab` |
| 5 | M9a calibration | `941274f736b84402b229d6ce756687dc` |
| 5 | M9a news calibration | `63dc5ff87a3e487393b81cf245bd30ee` |
| 5 | M9d final test | `7f27f626b4104678ad09903c23aa3358` |
| 5 | Version 2 publication | `df2eac7136c446859fb5613a52beb25b` |
| 4 | Final research summary | `aff5c63295644767a27eb0358536bf18` |
| 4 | Group basic evaluation | `6e9fb3a3b1bc48569a55b69c06b0b706` |
| 4 | Group near-duplicate-filtered evaluation | `c830e5e63f6e46c7b75431f81ca48928` |

The original MLflow runs also contain more information about the other models I tried, the data preparation, the final test checks and GreenOps. The [experiments README](../../experiments/README.md) explains how to rerun the other approaches. This smaller package focuses on reproducing the selected training method.

## 10. Limitations and possible improvements

The model estimates the reading difficulty of a text. It does not assess a person's actual English level.

I would like to test it on a larger set of news articles, as well as short texts and articles that have been adapted for different CEFR levels. The results on the group's datasets show that the model does not perform equally well on all types of text.

Even with calibration, the model can still be confident about an incorrect prediction, especially on texts that are very different from its training data. Finally, the test results and the `champion` alias do not replace the checks needed before production use, including a review of the dataset licences.
