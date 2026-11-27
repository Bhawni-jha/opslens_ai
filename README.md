# OpsLens AI

OpsLens AI is a Streamlit dashboard for classifying IT support incidents as **Low**, **Medium**, or **High** priority. It provides class probabilities, prediction history, CSV export, model evaluation details, and light/dark appearance modes.

## Run the application

The project is configured for Python 3.11 or newer. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard loads `models/opslens_v2.pkl`. To run a sample prediction in the terminal:

```powershell
python src\predict.py
```

## Model behavior

The dashboard uses a Logistic Regression TF-IDF pipeline and a recall-focused **0.35 LOW probability cutoff**. If the estimated LOW probability is at least 35%, the ticket is labeled LOW even when another class has a higher probability. Otherwise, the highest-probability non-LOW class is selected.

On the stratified held-out evaluation split, this decision rule achieved:

| Metric | Result |
| --- | ---: |
| Accuracy | 57.66% |
| Weighted F1 | 57.92% |
| Macro F1 | 57.07% |
| LOW recall | 63.49% |
| LOW precision | 44.50% |

The lower cutoff catches more LOW tickets but also increases false LOW predictions. Treat results as decision support and have a person review priorities before taking action.

The V3–V5 scripts and model files are retained for experimentation; the dashboard does not automatically switch to those models when they are trained.

## Data and training

The repository includes the source CSV and the cleaned dataset. To rebuild the cleaned data and train a model:

```powershell
python src\preprocess.py
python src\train_v2.py
```

Other training and analysis scripts are in `src/`. They write model artifacts to `models/` and evaluation charts or metrics to `outputs/`.

Run the inference regression tests with:

```powershell
python -m unittest discover -s tests -v
```

## Repository layout

```text
app.py                  Streamlit dashboard
data/raw/               Source ticket dataset
data/processed/         Cleaned training data
models/                 Saved model artifacts
outputs/                Evaluation charts and metrics
src/                    Preprocessing, inference, training, and EDA
tests/                  Inference regression tests
requirements.txt        Python dependencies
```

## Dataset attribution

The ticket dataset is from [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) and is licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). This project includes a processed derivative: English rows are selected, missing and duplicate records are removed, subject and body are combined, and text is normalized. The dataset and its derivatives are for non-commercial use under the dataset's license.
