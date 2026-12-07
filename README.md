# Multi-Agent Employee Attrition Risk Prediction & Retention ROI System
![Employee view](Doc/docs/employee.png)
![Team dashboard](Doc/docs/team.png)SS

Predicts which employees are likely to leave, explains why, recommends retention actions,
and estimates the ROI of each action under explicit, editable assumptions.

> **Data and results caveat:** built on the IBM HR Analytics dataset, which is **synthetic**.
> All cost and intervention-effectiveness numbers are **illustrative assumptions** (see `config.yaml`),
> so ROI figures are scenario estimates, not forecasts.

## Architecture

```mermaid
flowchart LR
    E[Employee record] --> R[Risk Agent<br/>calibrated probability]
    R --> X[Explainer Agent<br/>SHAP top-3 drivers]
    X --> I[Intervention Agent<br/>drivers → actions]
    I --> M[ROI Agent<br/>cost, savings, ROI]
    M --> O[Orchestrator<br/>HR report]
```

Agents are orchestrated with **LangGraph**. All numerical work (model, SHAP, ROI) is plain,
unit-tested Python; no LLM is used for calculations.

| Agent | Job |
|---|---|
| Risk | Employee → calibrated probability of leaving + risk level |
| Explainer | SHAP values, grouped back to original features, → top-3 drivers in plain language |
| Intervention | Maps risk-increasing drivers to candidate actions (mapping in `config.yaml`) |
| ROI | `savings = P(leave) × replacement cost × success rate`; `ROI = (savings − cost) / cost` |
| Orchestrator | Runs the graph and assembles the final recommendation |

## Results (held-out test set, n = 294, 47 leavers)

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| **Logistic regression (selected, calibrated)** | 0.612 | 0.562 | 0.803 | 0.447 | 0.525 | 0.483 |
| Random forest | 0.553 | 0.445 | 0.788 | 0.596 | 0.438 | 0.505 |
| XGBoost | 0.595 | 0.492 | 0.767 | 0.383 | 0.429 | 0.405 |

- Selected by cross-validated PR-AUC. Thresholds are tuned on out-of-fold predictions, never on the test set.
- Probabilities are calibrated (sigmoid) because the ROI step needs trustworthy probabilities.
  Isotonic calibration was tried first and produced exact 100% risks on small data, so it was replaced.
- A simple model beating tree ensembles is expected on ~1,500 synthetic rows.
- Top overall drivers (mean |SHAP|): OverTime, JobRole, TotalWorkingYears, JobLevel, YearsWithCurrManager.

## Fairness check (`python -m src.fairness`, `python -m src.fairness_ablation`)

| Attribute | Finding on test set |
|---|---|
| Gender | Close: flag rates 12.9% (F) vs 14.0% (M); recall 0.50 vs 0.42 |
| Age | Large gap: flagged 25% of under-30s vs 3% of 50+ |
| Marital status | Large gap: flagged 30% of single vs 6% of married |

Age and marital status partly reflect real differences in this dataset, but using them as model
inputs is a legal and ethical risk in real HR decisions. **Ablation:** removing Gender, Age and
MaritalStatus lowers ROC-AUC from 0.803 to 0.783 and narrows the age and marital-status gaps
(flag-rate ratio 0.12 → 0.37 and 0.16 → 0.25) but does **not** remove them, because other
features (job level, tenure, total working years) act as proxies. Gender recall gap got larger
(0.08 → 0.17), likely noise from small groups. Group sizes are small (some under 70 people),
so these are indicators, not proof.

## Run it

```bash
pip install -r requirements.txt
python -m src.train                          # trains, calibrates, saves models/
python -m src.explain                        # SHAP reports
python -m src.fairness                       # fairness by group
python -m src.fairness_ablation              # with vs without protected attributes
python -m src.agents.orchestrator --employee 0
python -m pytest -q tests                    # 10 tests
streamlit run app/streamlit_app.py           # web app
```

The app has an Employee view (risk, drivers, ROI table, sensitivity grid, live sliders for the
replacement-cost and effectiveness assumptions) and a Team dashboard.

## Assumptions (all in `config.yaml`)

- Replacement cost = 1.0 × annual salary (commonly cited range is roughly 0.5×–2×; justify your choice with a source).
- Intervention costs (% of salary) and success rates (relative reduction in leaving probability) are assumed, not measured.
- Interventions are treated as independent single actions; no combined effects.

## Limitations

- Synthetic data; real attrition has more signal (manager changes, pay vs market, exit surveys) and more noise.
- The model finds correlation, not causation. A flagged driver is not proof that fixing it will keep the person.
- ROI depends entirely on assumed effectiveness. Use the sensitivity grid, not a single number.
- Small test set; metrics have wide uncertainty.
- Protected attributes are used by the current model (see Fairness). Do not use this for real employment decisions.

## Possible next steps

Drop protected attributes and proxies from the production model; add confidence intervals via
bootstrapping; calibrate against real intervention outcomes; add an LLM layer for writing
HR-friendly summaries (kept separate from the numbers).
