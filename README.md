# Loan Application Fraud Risk Checker

**Predictive Modelling of Loan Application Fraud Using Behavioural and Financial Risk Indicators**

A machine-learning system plus a small web app that helps a (simulated) bank loan officer decide, **before money is disbursed**, whether a loan application deserves extra verification. Every score comes with plain-English reasons (via SHAP) and a recommended next action.

> **Research question:** Can we identify loan applications with a high probability of being fraudulent *before* a bank approves and disburses the loan?

---

## 1. Why this project is different from "loan default prediction"

Credit default and application fraud are **different problems**:

| | Credit default | Application fraud |
|---|---|---|
| Who | Genuine borrower who later cannot repay | Person who lies or uses a fake / stolen identity *at application time* |
| Signal | Income, credit history, debt burden | Inconsistencies, application bursts, device/identity reuse, suspicious form behaviour |
| Label | "Did not repay" | "Confirmed fraud" |

Public credit-risk datasets only contain default labels. So this project:

1. Uses a **real-style application-fraud benchmark** (Bank Account Fraud dataset, NeurIPS 2022) to validate the methodology.
2. Uses a **semi-synthetic loan-application generator** (built by us) for the Rs 10 lakh loan scenario, injecting explicit fraud patterns on top of realistic normal borrowers.
3. Clearly documents which results come from which data. See [Limitations](#10-limitations--ethics).

---

## 2. What the app does

1. The user opens the **Loan Fraud Check** screen and either picks a preset (e.g. *Normal Rs 10 Lakh Applicant*, *Suspicious Income Case*, *Fast Multiple-Applications Case*) or types in their own values.
2. They click **Assess Application**.
3. The app shows:
   - a **risk score** (0-100) and a colour badge (Low / Medium / High),
   - **3-4 plain-English reasons** ("Declared income is unusually high for this profile"),
   - a **recommended action** ("Ask for bank statements and extra ID verification before disbursement"),
   - a **what-if** panel: change one field and see the score change.

### Input (what the officer enters)

| Group | Fields |
|---|---|
| Loan & money | loan amount, tenure, declared monthly income, existing EMIs, employment type, months at current job, age |
| Application behaviour | applications in last 24h / 7d / 30d, form-fill time, income field pasted?, number of edits |
| Device & identity | device seen on other applicants?, IP/location mismatch?, phone/email/address shared with other applications? |

### Output

```json
{
  "fraud_risk_score": 0.82,
  "risk_tier": "High",
  "top_reasons": [
    "Declared income is unusually high for this profile",
    "Loan amount is very large compared to stated income",
    "Too many applications submitted recently"
  ],
  "recommended_action": "Hold: request bank statements + extra ID verification before disbursement"
}
```

---

## 3. How it works (architecture)

```mermaid
flowchart LR
    A[Raw application\n(form input)] --> B[Feature engineering\nratios, velocity, device signals]
    B --> C[Preprocessing pipeline\nsaved with joblib]
    C --> D[Model\nLogReg / Tree / RF / XGBoost]
    D --> E[Risk score]
    D --> F[SHAP explainer]
    F --> G[Reason codes\nplain English]
    E --> H[Triage policy\nscore + loan size]
    G --> H
    H --> I[Streamlit UI\nscore, reasons, action]
```

**Key rule:** training and the web app use the *same* `assess()` function and the *same* saved pipeline, so a number typed in the UI is processed exactly like training data.

---

## 4. Features we engineer

- **Consistency / discrepancy:** `loan_to_income`, `emi_to_income`, `debt_to_income`, `income_gap` (declared vs expected for the profile).
- **Velocity:** applications in the last 1h / 24h / 7d / 30d.
- **Behavioural:** form-fill time, copy-paste on income/ID fields, repeated edits, late-night submission.
- **Device & identity:** device reuse across applicants, IP/location mismatch, shared phone/email/address count.

---

## 5. Models and evaluation

Models: Logistic Regression (baseline), Decision Tree, Random Forest, XGBoost.

Because fraud is rare (about 3-8% in our data), **accuracy is not used**. We report:

- **PR-AUC** (average precision)
- **Recall at fixed precision** (e.g. recall when precision >= 80%)
- ROC-AUC (secondary)
- Confusion matrix at the chosen threshold

Good-practice rules we follow:

- **Time-based split** (train on earlier applications, test on later ones) and **entity-grouped** splits (same device/applicant never in both train and test).
- Class imbalance handled with `class_weight` / `scale_pos_weight` (no oversampling outside training folds).
- The test set is used **once**, at the end.

---

## 6. Explainability and decision policy

- **SHAP** (`TreeExplainer` for tree models, `LinearExplainer` for Logistic Regression) gives per-applicant feature contributions.
- A **reason-code map** turns top SHAP drivers into plain-English sentences.
- **Triage tiers** combine risk score and loan size:

| Tier | Meaning | Action |
|---|---|---|
| Low | Score below the "step-up" threshold | Auto-approve |
| Medium | Between thresholds | Step-up verification (bank statement, video KYC, OTP/device check) |
| High | Above the "hold" threshold | Hold for fraud analyst review |

Thresholds are chosen on the **validation set** (e.g. "hold" threshold = where precision reaches 80%), not guessed.

> SHAP shows what the **model** relied on, not proof that someone committed fraud. Final decisions stay with a human reviewer.

---

## 7. Project structure

```
loan-fraud-risk/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                 # downloaded datasets (not committed if large)
│   ├── processed/           # generated train / val / test files
│   ├── sample_applications.csv
│   └── README.md            # data dictionary + fraud archetypes
├── src/
│   ├── data_generator.py    # semi-synthetic applicants + fraud archetypes
│   ├── split.py             # time-based / grouped splits
│   ├── features.py          # ratios, velocity, behavioural features
│   ├── pipeline.py          # sklearn Pipeline + ColumnTransformer
│   ├── train.py             # trains and compares the 4 models
│   ├── evaluate.py          # PR-AUC, recall@precision, thresholds, calibration
│   ├── explain.py           # SHAP + reason codes
│   ├── triage.py            # tier / action policy + what-if
│   └── inference.py         # assess(application_dict) -> output JSON
├── models/                  # saved pipeline + model (joblib)
├── app/
│   └── streamlit_app.py     # the web app
├── notebooks/               # EDA, experiments, figures
├── reports/                 # figures, model card, final report
└── tests/                   # small unit tests (features, metrics, inference)
```

---

## 8. Setup and run

```bash
# 1. clone and enter the project
git clone <repo-url>
cd loan-fraud-risk

# 2. create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. generate data, train models, save artifacts
python -m src.data_generator
python -m src.train

# 5. launch the app
streamlit run app/streamlit_app.py
```

Suggested `requirements.txt`: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `plotly`, `joblib`, `streamlit`, `pytest`.

---

## 9. Team and responsibilities

| Member | Name | Domain | Main deliverables |
|---|---|---|---|
| 1 | _TBD_ | Data, fraud simulation, stress and fairness tests | Datasets, generator, splits, data dictionary, stress-test and fairness results |
| 2 | _TBD_ | Feature engineering and pipeline | `features.py`, saved preprocessing pipeline, leakage / correlation checks, repo and integration owner |
| 3 | _TBD_ | Modeling and evaluation | Trained models, metrics, threshold tuning, calibration, model card |
| 4 | _TBD_ | Explainability and risk policy | SHAP module, reason codes, triage tiers, what-if function |
| 5 | _TBD_ | Web app, integration and demo | Streamlit app, UI/UX, final report assembly, demo script and slides |

The full week-by-week plan (14 Dec to first week of March, with learning goals per member) is in `Work_Schedule.pdf`.

---

## 10. Limitations and ethics

- **Synthetic data:** fraud patterns in our generated data are *our assumptions*. A model that scores well on it has learned our simulation, not real-world fraud. Results should be read as a **proof of concept** of the methodology, validated against the public BAF benchmark.
- **Score is not a literal probability** on simulated data. We call it a *risk score* unless calibrated against real prevalence.
- **Fairness:** features such as region, age, employment type or device type can act as proxies and unfairly flag genuine applicants (e.g. gig workers). We report false-positive rates by segment and keep a human in the loop for every High-risk case.
- **Adaptive fraudsters:** real fraudsters change behaviour once they learn the rules. We include a simple stress test, but this is not a full adversarial evaluation.
- This is an academic project, not a production fraud system.

---

## 11. Roadmap and status

- [ ] Schema + sample data frozen
- [ ] Data generator v1 and baseline model
- [ ] End-to-end skeleton (form -> score -> reasons -> action)
- [ ] Full features, 4 models tuned, SHAP reasons, triage tiers
- [ ] Calibration, what-if, fairness and stress tests
- [ ] Final report, demo, viva preparation

---

## 12. References and datasets

- Bank Account Fraud (BAF) Dataset Suite, Feedzai, NeurIPS 2022 (Kaggle) - application-fraud benchmark
- Credit Risk Dataset (Kaggle) - used only as a baseline for realistic normal borrower profiles
- SHAP documentation: https://shap.readthedocs.io
- scikit-learn user guide: https://scikit-learn.org
- Streamlit documentation: https://docs.streamlit.io

## License

Academic project. Add your institution's / team's preferred license here.
