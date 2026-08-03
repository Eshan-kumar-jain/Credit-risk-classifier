# Credit Card Approval Prediction

Machine learning system that flags credit card applications likely to be rejected, served through a FastAPI backend and a Streamlit interface.

**\*\*Live demo:\*\* https://credit-risk-classifiergit.streamlit.app · \*\*API docs:\*\* https://credit-approval-api-cv2n.onrender.com/docs**

\---

## The problem worth talking about

The first version of this project reported **91% accuracy across seven different models** and looked finished.

It wasn't. The dataset splits 89% approved / 11% rejected, so a model that answers *"approved"* to every application scores 89.3% without learning anything. Every model had converged on exactly that, with a confusion matrix of:

```
             predicted
             0     1
actual  0  \[272    0]
        1  \[ 28    0]     <- caught 0 of 28 rejections
```

Recall on the class the system exists to detect was **zero**. The headline number was measuring the class ratio, not the model.

### What fixed it

|Change|Why|
|-|-|
|`class\_weight="balanced"` / `scale\_pos\_weight=8.35`|Makes a missed rejection cost \~8.4× a false alarm in the loss, so the majority-class shortcut stops being optimal|
|`scoring="f1"` on every grid search|`GridSearchCV` optimises accuracy by default, which actively selects the all-approve strategy|
|**Restored all 16 features**|An earlier version kept only 4 columns, which dropped ROC-AUC to \~0.55 — indistinguishable from random|
|Stratified split + `random\_state`|With only 40 rejections in the test set, an unstratified split makes scores unreproducible|

**Result:** ROC-AUC \~0.55 → **\~0.77**, F1 on the rejection class \~0.21 → **\~0.49**.

Accuracy *fell* slightly. That was the point.

### An honest limitation

A threshold sweep from 0.2 to 0.9 showed F1 peaking at the default 0.5 — lowering the cutoff bought almost no extra recall while precision collapsed. Recall plateaus near 0.40 because of what these features contain, not because of tuning. The model catches clear-cut rejections and misses marginal ones, so it is a **triage signal for human review**, not an automated decision.

\---

## Architecture

```
┌─────────────────┐      POST /predict      ┌──────────────────┐
│  Streamlit UI   │ ──────────────────────► │  FastAPI service │
│  (form + score) │ ◄────────────────────── │  (model serving) │
└─────────────────┘    {probability, ...}   └──────────────────┘
         │                                            │
         └──────── falls back to local model ─────────┤
                   if the API is unreachable          │
                                                      ▼
                                            ┌──────────────────┐
                                            │ credit\_model.pkl │
                                            │ model · scaler   │
                                            │ encoders · order │
                                            └──────────────────┘
```

The pickle carries four objects, not one. The **scaler**, the **label encoders** and the **column order** are as essential as the estimator — without them, user input gets transformed differently than the training data was, and the model returns confident nonsense rather than an error. `common.py` holds the single preprocessing path both services share, so the contract can't drift between them.

\---

## Running locally

```bash
git clone https://github.com/<you>/credit-approval-prediction.git
cd credit-approval-prediction
python -m venv .venv \&\& source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt -r api/requirements.txt
```

Generate `credit\_model.pkl` by running `notebooks/credit\_card\_analysis.ipynb` to the end, then copy it to the project root.

**Streamlit only** (no backend needed):

```bash
streamlit run streamlit\_app.py
```

**Both services:**

```bash
uvicorn api.main:app --reload --port 8000   # terminal 1  → http://localhost:8000/docs
API\_URL=http://localhost:8000 streamlit run streamlit\_app.py   # terminal 2
```

\---

## API

|Endpoint|Method|Purpose|
|-|-|-|
|`/health`|GET|Liveness + whether the model loaded|
|`/schema`|GET|Valid category values and feature order|
|`/predict`|POST|Score one application (`?threshold=` adjustable)|
|`/predict/batch`|POST|Score up to 500 at once|

```bash
curl -X POST http://localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"GENDER":"M","age\_years":42,"employed\_years":8,"Annual\_income":225000,
       "Type\_Income":"Working","EDUCATION":"Higher education",
       "Marital\_status":"Married","Housing\_type":"House / apartment",
       "Car\_Owner":"Y","Propert\_Owner":"Y","CHILDREN":1,"Family\_Members":3,
       "Work\_Phone":1,"Phone":1,"EMAIL\_ID":0,"currently\_employed":true}'
```

```json
{
  "prediction": 0,
  "verdict": "Likely approved",
  "rejection\_probability": 0.0092,
  "threshold": 0.5,
  "confidence": "high",
  "warnings": \[]
}
```

The UI collects **age and years employed**; the API converts them to the encodings the training data actually uses (`Birthday\_count` as negative days, `Employed\_days` with the `365243` pensioner sentinel). Inputs outside the training ranges return a `warnings` array rather than a silent extrapolation.

\---

## Deployment

### API → Render

1. Push the repo to GitHub, `credit\_model.pkl` **included** (it's small, and the build needs it)
2. Render → **New → Blueprint** → select the repo (`render.yaml` is already configured)
3. Copy the resulting URL, e.g. `https://credit-approval-api.onrender.com`

The free tier sleeps after \~15 minutes idle, so the first request afterwards takes up to a minute. The Streamlit app handles this by falling back to its local model.

### UI → Streamlit Community Cloud

1. [share.streamlit.io](https://share.streamlit.io) → **New app** → select the repo
2. Main file: `streamlit\_app.py`
3. **Advanced settings → Secrets:**

```toml
   API\_URL = "https://credit-approval-api.onrender.com"
   ```

Both tiers are free and neither requires a card.

\---

## Project structure

```
├── streamlit\_app.py       # UI
├── common.py              # shared schema + preprocessing (single source of truth)
├── credit\_model.pkl       # model · scaler · encoders · feature order
├── requirements.txt
├── render.yaml            # Render blueprint for the API
├── api/
│   ├── main.py            # FastAPI service
│   └── requirements.txt
└── notebooks/
    └── credit\_card\_analysis.ipynb   # EDA, 7 models, evaluation
```

\---

## Model

Seven classifiers were grid-searched and compared on F1 for the rejection class: Logistic Regression, KNN, SVM, Decision Tree, Random Forest, AdaBoost, XGBoost. KNN and AdaBoost expose no class-weight parameter and collapsed onto the majority class — kept in the comparison as evidence that the weighting on the others is doing real work.

Full comparison table, 5-fold cross-validation, feature importances and the threshold sweep are in the notebook.

**Dataset:** 1,548 applications → 1,496 after dropping `Type\_Occupation` (\~33% missing) and remaining nulls. 16 features, target `label` (0 = approved, 1 = rejected).

\---

## Known limitations

* Only \~160 rejection examples, so every estimate carries wide error bars
* Label encoding imposes a false ordering on nominal columns such as `Housing\_type`; tree models are largely robust to this, but one-hot would be cleaner
* `Employed\_days` uses `365243` as a pensioner sentinel, treated as a raw number rather than split into a flag
* No temporal validation — applicant behaviour drifts and a production model would need scheduled retraining
* Not audited for fairness. `GENDER` is a model input, which would require justification and disparate-impact testing before any real lending use

## Possible extensions

One-hot encoding for nominal features · engineered features (income per family member, employment flag) · SMOTE as an alternative to class weighting · SHAP explanations for adverse-action notices · cost-sensitive thresholding once the true cost ratio is known

