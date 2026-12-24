# Clinical infection classifier

A small machine learning pipeline built for a software engineering lab: data generation, training, evaluation, a Streamlit interface, tests and continuous integration.

> **Not a medical tool.** All patients are synthetic. The label comes from a fixed rule, described below.

## How it works

| Step | Code |
|---|---|
| Generate or load the data | `core/dataset.py` |
| Train a random forest (`rf`) or a tuned logistic regression (`lr`) | `core/model.py`, `pipeline/train.py` |
| Compute accuracy, precision, recall, F1 and ROC AUC | `utils/metrics.py`, `pipeline/evaluate.py` |
| Diagnose one patient | `utils/processing.py` |
| Web interface | `app/app.py` |

Each patient has four values: age, temperature, symptom score (0–10) and fatigue (0 or 1).

## Run it

```bash
git clone https://github.com/ASSIAbouamir/TP_GL.git
cd TP_GL
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python pipeline/train.py --type rf   # or: --type lr
python pipeline/evaluate.py
streamlit run app/app.py
```

`python test_diagnostic.py` runs the same diagnosis in the console.

## Reading the scores

The random forest gets a perfect score on the test set. This says nothing about real patients: a patient is labelled infected exactly when temperature is above 38 °C **and** the symptom score is above 5, and the forest recovers that rule. The project shows an engineering workflow, not a clinical result.

## Tests

```bash
pytest
```

The tests check that the saved model loads, that clear cases get the right answer, and that the diagnosis matches the underlying model for both model types.

## Repository layout

```
app/         Streamlit interface
core/        dataset and model classes
pipeline/    training and evaluation scripts
utils/       metrics, preprocessing, data generation
tests/       automated tests
unrelated/   files from other coursework, kept but not used here
```

## License

[MIT](LICENSE)
