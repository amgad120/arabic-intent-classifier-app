# 🧭 Arabic Question Intent Classification

Classify the **intent** of an Arabic question (definition, reason, explanation, comparison, suggestion, …) using a pretrained LLM with **dynamic few-shot prompting**. No model training is involved.

**Live demo:** _add your Streamlit link here_

| Method (Test set, 696 questions) | Accuracy | Macro-F1 |
|---|---|---|
| Zero-shot (Gemini) | 0.816 | 0.777 |
| **Dynamic few-shot, k=8 (Gemini)** | **0.931** | **0.923** |

95% bootstrap confidence intervals for the final system: Accuracy **[0.912, 0.950]**, Macro-F1 **[0.823, 0.947]**.

---

## How it works

For every input question the system:

1. **Embeds** the question with `intfloat/multilingual-e5-base` (computed locally).
2. **Retrieves** the 8 most similar labeled questions from a pool, using a hybrid score: semantic similarity + character n-gram TF-IDF similarity (the mixing weight was chosen on the validation set, without any LLM calls).
3. **Prompts** Gemini (`gemini-3.5-flash-lite`) with the intent definitions plus the retrieved examples, and asks for structured JSON containing a short Arabic explanation and one intent from the 14 labels.
4. *(Optional, off by default)* Generates an answer shaped by the predicted intent (steps for a procedure, a table for a comparison, …). This is a **separate** model call and never affects the classification.

**Why dynamic few-shot?** AAFAQ labels follow dataset-specific conventions that do not always match the literal meaning of a question (for example, some questions starting with "إلامَ" are labeled as planning). Retrieving the nearest labeled examples lets the model pick up those conventions without training.

Only `QuestionText` is given to the model. Other columns (`Answer`, `AnswerType`, …) are never used as inputs, to avoid label leakage.

---

## Dataset

[AAFAQ Arabic Question Classification Dataset](https://datadryad.org/dataset/doi:10.5061/dryad.9w0vt4brx): 5,009 Modern Standard Arabic questions. Target label: `Intent` (14 classes).

Preparation:
- Removed 11 rows belonging to 5 questions that carried conflicting intent labels → **4,640** clean questions.
- Stratified split **70 / 15 / 15**: Train 3,248 · Validation 696 · Test 696, with zero question overlap between splits.
- Train and Validation were used as the retrieval pool; **the Test set was run once** at the end with the configuration chosen on validation.

> The dataset is not redistributed in this repository. Please download it from the link above and check its license terms.

---

## Results

### Experiments

| Experiment | Split | Accuracy | Macro-F1 |
|---|---|---|---|
| kNN voting (no LLM) | Validation | 0.828 | 0.763 |
| Zero-shot | Validation | 0.816 | 0.761 |
| Dynamic few-shot k=8 | Validation | 0.938 | 0.935 |
| Dynamic few-shot k=16 | Validation | 0.944 | 0.915 |
| Dynamic few-shot k=24 | Validation | 0.938 | 0.900 |
| Zero-shot | **Test** | 0.816 | 0.777 |
| **Dynamic few-shot k=8** | **Test** | **0.931** | **0.923** |

k=8 was selected because it had the best Macro-F1 and is the cheapest to run. Accuracy differences between k=8, 16 and 24 are within the statistical margin of error.

### Per-class results (Test, k=8)

| Intent | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| إعراب | 1.00 | 1.00 | 1.00 | 6 |
| اختيار | 0.92 | 1.00 | 0.96 | 23 |
| استدلال | 0.80 | 1.00 | 0.89 | 4 |
| اقتراح | 0.85 | 0.96 | 0.90 | 47 |
| تخطيط | 0.93 | 1.00 | 0.97 | 14 |
| ترتيب | 0.83 | 1.00 | 0.91 | 5 |
| تعريف | 0.82 | 0.60 | 0.69 | 15 |
| تفسير | 0.99 | 0.98 | 0.98 | 125 |
| تنبؤ | 1.00 | 1.00 | 1.00 | 1 |
| حساب | 1.00 | 1.00 | 1.00 | 15 |
| رأي | 0.85 | 0.94 | 0.89 | 49 |
| شرح | 0.88 | 0.82 | 0.85 | 80 |
| معلوماتي | 0.95 | 0.93 | 0.94 | 288 |
| مقارنة | 0.92 | 0.96 | 0.94 | 24 |

### Error analysis: label ambiguity in the data

Most remaining errors are not misunderstandings. The same question form carries different labels in the dataset itself:

| Question opening | n | Label distribution |
|---|---|---|
| ماذا تعني | 15 | تعريف 8 · رأي 7 |
| ماذا يحدث | 19 | شرح 11 · معلوماتي 8 |
| ماذا يعني | 26 | تعريف 16 · شرح 5 · رأي 4 · معلوماتي 1 |
| فيم تكمن | 52 | اقتراح 40 · معلوماتي 12 |
| كيف يمكن | 111 | اقتراح 84 · شرح 23 · رأي 4 |

This means the realistic ceiling for this task is below 100%, and the weakest classes (تعريف, شرح) are exactly the ones affected.

---

## Repository structure

```
├── app.py                 # Streamlit app
├── intent_core.py         # Shared prompt, schema and retriever (used by notebook and app)
├── config.json            # Model, k, alpha, system prompt
├── pool.csv               # Labeled retrieval pool (Train + Validation)
├── pool_emb.npy           # Pool embeddings
├── requirements.txt
├── notebooks/
│   └── Arabic_Intent_Classification_Gemini.ipynb   # Full experiments
└── results/               # Experiment table and confusion matrices
```

---

## Run it yourself

### The app locally

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"      # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
streamlit run app.py
```

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (never commit your API key).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) with main file `app.py`.
3. Under *Advanced settings → Secrets* add:
   ```
   GEMINI_API_KEY = "your-key"
   ```

### Reproduce the experiments

Open the notebook in Google Colab, mount Drive, add your Gemini key as a Colab secret, and run the cells in order. LLM responses are cached, so interrupted runs (for example when the free daily quota ends) resume from where they stopped.

---

## Limitations

- The Macro-F1 confidence interval is wide because some classes are very small in the Test set (`تنبؤ` has a single question; `استدلال` has four).
- Label ambiguity in AAFAQ limits attainable accuracy (see error analysis).
- The deployed app uses a pool of Train + Validation, which is larger than the pool used during validation experiments; the Test result above used the same Train + Validation pool.
- Results depend on one LLM version (`gemini-3.5-flash-lite`) and on free-tier availability, which can change.
- The optional answer-generation feature was not evaluated; only intent classification was measured.
- A public demo shares one API key's free quota across all visitors and may stop responding when it is used up.

---

## Tech stack

Python · Google Gemini API (`google-genai`) · Sentence-Transformers · scikit-learn · Streamlit · pandas · NumPy

## License

_Add your license here._ The AAFAQ dataset has its own terms; see its Dryad page.
