# Telecom Churn: From Risk Scores to Retention Dollars

A churn model ranks customers by risk. Whether acting on that ranking makes money depends on three things the model does not know: the margin on a saved customer, the cost of the offer, and the share of offered churners who actually stay (the save rate). This project builds a clean churn model, then judges it by net value under explicit business assumptions, shows which conclusions survive when those assumptions change, and sizes the randomized test needed to measure the save rate.

![Net value vs recall](outputs/plots/net_value_vs_recall.png)

*Net value on test as the probability threshold moves (line), against offering only where expected value is positive (marker). At the same recall, the expected-value rule earns more than any single cutoff, because it picks the higher-value churners.*

## Key findings

1. **The save rate and the offer cost decide whether a retention program should exist.** At a 10% save rate, no targeting rule beats doing nothing. At a 20% save rate, a $50 offer is worth about 10 times a $100 offer ($709K vs $70K per 100K customers). Offering to everyone loses money in every scenario tested.
2. **How you target matters more than which model you use.** Logistic regression and three XGBoost variants tie on ranking (ROC AUC 0.854 to 0.857) and on dollars. Offering only where expected value is positive (EV > 0) beat the best single probability threshold in every scenario where targeting paid, and with the same 10% budget it earned 47% more than ranking by churn probability.
3. **The value is concentrated.** Fiber Optic customers are 43% of the base and 88% of net value. They churn at 34% and are worth about 50% more per customer than DSL customers. The model is not better at spotting them (within-cohort AUC 0.80); the gain comes from value and base churn rate, which the EV rule rewards.

## Model comparison and why logistic regression

Four models went through the same preprocessing, the same 5 cross-validation folds on train, and one score on the validation set (1,198 customers, 254 churners):

- **Logistic (L2):** `LogisticRegressionCV`, with the penalty strength picked on log loss.
- **XGBoost:** a 20-iteration random search over depth, learning rate, number of trees, row sampling and column sampling, scored on PR AUC.
- **XGB + sigmoid** and **XGB + isotonic:** the tuned XGBoost with its probabilities recalibrated, using 5-fold `CalibratedClassifierCV`.

| Model | ROC AUC | PR AUC | Brier | Top-decile lift | Net value, best threshold | Net value, EV > 0 |
|---|---|---|---|---|---|---|
| **Logistic (L2)** | 0.854 | 0.582 | 0.118 | 3.18 | $3,418 | $4,218 |
| XGBoost | 0.854 | 0.597 | 0.117 | 3.30 | $3,425 | $4,221 |
| XGB + sigmoid | 0.857 | 0.600 | 0.117 | 3.34 | $3,502 | $4,144 |
| XGB + isotonic | 0.856 | 0.600 | 0.117 | 3.30 | $3,389 | $4,209 |

*Validation set. Net value uses a 45% margin, 25% save rate and $100 offer. Lower Brier is better.*

**Why logistic regression:**

1. **The models tie where it counts.** ROC AUC is within 0.003 across all four. Net value under the EV rule is within $77. XGBoost's PR AUC edge (0.60 vs 0.58) is small enough to be noise with 254 churners.
2. **The winner changes with the assumptions.** Across 15 combinations of save rate and margin, the best-to-worst gap between models was $25 to $2.3K, and a different model won from one combination to the next. When the ranking flips that easily, it's noise, not a real advantage.
3. **It's calibrated without a wrapper.** The EV rule multiplies the predicted probability by dollars, so the probabilities have to be honest. Logistic regression gets there directly. Its Brier score is in line with the others, and its reliability curve tracks the diagonal.
4. **It can be explained and maintained.** Coefficients tell a retention team why a customer was flagged. Scoring is a single matrix multiply, and there are no tree hyperparameters to re-tune when the data shifts.
5. **The trade-off is stated.** XGBoost would be the first thing to revisit with a larger customer base or new features where interactions matter. The pipeline is built so swapping the model is a one-line change.

![Calibration](outputs/plots/calibration_val.png)

On calibration: raw XGBoost was already well calibrated, because it trains on log loss. Isotonic calibration changed almost nothing. Sigmoid made the low end worse: it never predicts below about 5%, while the true churn rate in the bottom deciles is near 1%.

## Results on the held-out test set

The final model is L2 logistic regression with EV > 0 targeting, chosen on the validation set and scored on test once.

| Metric | Validation | Test |
|---|---|---|
| ROC AUC | 0.854 | 0.865 |
| PR AUC | 0.582 | 0.619 |
| Brier score | 0.118 | 0.116 |
| Customers offered | 14.3% | 13.8% |
| Precision / recall of offers | 0.63 / 0.42 | 0.64 / 0.41 |
| Net value (1,199 customers) | $4.2K | $3.6K |

Recall of 41% is deliberate: under these assumptions the remaining churners are not worth a $100 offer.

**Scaled to 100,000 customers** (45% margin, 25% save rate, $100 offer):

| Step | Value |
|---|---|
| Offers sent | 13,761 |
| Would have churned | 8,757 |
| Saved (25% save rate) | 2,189 |
| Saved 12-month margin | $1.43M |
| Offer spend | $1.13M |
| **Net value** | **$303K** (95% bootstrap CI $180K to $430K) |

The notebook has the full grid of save rate (10% to 40%) by offer cost ($50, $100, $150), each with its interval. The bootstrap covers sampling noise only; the save rate is still an assumption.

## Assumptions

All values are illustrative and live in `src/config.py`.

| Assumption | Value |
|---|---|
| Horizon | 12 months |
| Margin | 35%, 45%, 55% (45% in the main scenario) |
| Offer cost | $100 per redeemed offer |
| Redemption | 100% of churners who get the offer; 50% of non-churners |
| Save rate | 10% to 40% flat, plus a by-churn-reason scenario |
| Value of a saved customer | monthly revenue x margin x 12 |

## How the targeting rule treats different customers

A churn probability alone doesn't say whether to send an offer. The EV rule asks, for each customer: if we send the offer, what do we expect to gain after costs?

```
EV = p x (s V - c)  -  (1 - p) x r c
     if they churn       if they would have stayed
```

- **p:** churn probability from the model.
- **s:** save rate.
- **V:** value of the customer if saved (monthly revenue x margin x 12).
- **c:** offer cost.
- **r:** redemption rate among customers who would have stayed.

If the customer would have churned, the offer saves them with probability s and costs the full offer. If they would have stayed, the offer is wasted, and half of them redeem it anyway. Send the offer only when EV > 0.

**Three customers** (45% margin, 25% save rate, $100 offer, 50% redemption):

| | Customer A | Customer B | Customer C |
|---|---|---|---|
| Monthly revenue | $120 | $60 | $120 |
| Churn probability (p) | 0.60 | **0.80** | 0.30 |
| Value if saved (V) | $648 | $324 | $648 |
| Expected save (s x V) | $162 | **$81** | $162 |
| If they churn: s V - c | +$62 | **-$19** | +$62 |
| Weighted by p | +$37.20 | -$15.20 | +$18.60 |
| If they stay: (1 - p) x r c | -$20.00 | -$10.00 | -$35.00 |
| **Expected value** | **+$17.20: offer** | **-$25.20: skip** | **-$16.40: skip** |

- **Customer B is the riskiest and still gets no offer.** Their expected save ($81) is less than the $100 offer, so the offer loses money even if they are certain to churn. A plain "probability above 0.5" rule would send it anyway.
- **Customers A and C are worth the same but differ in risk.** For a $648 customer the break-even probability is `r c / (s V - c + r c) = 50 / (162 - 100 + 50) = 0.45`. A clears it and C does not.
- **Every customer gets their own threshold.** High-value customers qualify at lower risk, and customers whose expected save is below the offer cost (`s V < c`) never qualify. That's why low save rates rule out most customers, and why this rule beat every single probability threshold.
- **The rule needs honest probabilities.** If the model said 0.60 when the true rate was 0.40, customer A's EV would be overstated and the business would overspend. This is why calibration (Brier score) was checked alongside AUC.

## Test design to measure the save rate

The save rate is a treatment effect, so it has to come from a randomized test.

- **Population:** the top 2 score deciles (59% churn).
- **Arms:** offer vs no offer, randomized within each score decile. A third $50 arm is worth adding, since offer cost moves net value as much as the save rate.
- **Primary metric:** 90-day churn rate difference. Save rate = that difference / control churn rate.
- **Secondary:** save rate by decile and by internet type, to check whether the riskiest customers and fiber customers actually respond.
- **Size:** the decision is whether the save rate clears break-even (about 20%). About 300 customers per arm gives 85% power for that, in both a bootstrap simulation and the analytic formula. This customer base supports about 600 per arm: enough to decide, not enough to measure a 10% save rate.
- **Feedback:** the measured save rate replaces the assumption in `src/config.py`, and the cost analysis reruns.

![Simulated power](outputs/plots/power_curve.png)

## Data and modeling choices

- **Data:** the Kaggle telecom churn dataset, from [IBM's telco customer churn sample](https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113): 7,043 customers of a fictional California telco, one snapshot row each, 26 columns (`Data/`, with a data dictionary). This is the expanded version with customer status (Stayed, Churned, Joined) and churn reasons. The data is simulated, so the dollar figures show the method, not a real business case.
- **Population:** established customers only (tenure 4+ months, 5,992 rows, 21% churn). In this data "Joined" means tenure 1 to 3 and "Stayed" starts at 4, so after dropping Joined every remaining customer under 4 months is a churner. Keeping them would let tenure learn the label rule.
- **Missing values** are structural: every internet field is blank exactly when there is no internet service, and every phone field exactly when there is no phone service. They are filled with "No service" and 0, not the mode.
- **Features:** cumulative totals are converted to per-month rates, because totals are roughly tenure times a rate. Churn category and reason are never used as features: they only exist after a customer churns.
- **Validation:** stratified 60/20/20 split, done once. Every model is a full scikit-learn Pipeline scored on the same 5 folds. Models and targeting rules were chosen on validation; test was touched once.
- **Left out on purpose:** resampling (21% churn needs none), feature selection, and large search grids. A prior ablation on an earlier feature set found KMeans cluster features added at most +0.004 ROC AUC to logistic regression and nothing to gradient boosting.

## Repository structure

```
Telcom Churn/
  churn_model.ipynb      main notebook: short narrative, one call per step
  src/
    config.py            paths, feature lists, all business assumptions
    data_prep.py         load, clean, structural fill, features, split
    modeling.py          shared preprocessor, logistic, XGBoost search, calibration
    evaluation.py        metrics, CV scoring, classification report
    economics.py         net value, threshold and EV targeting, sensitivity, bootstrap impact
    cohorts.py           leakage audit, cohort screen, per-cohort performance and value
    test_design.py       sample size and simulated power
    plots.py             all charts
  outputs/plots/         saved charts
  Data/                  raw data and data dictionary
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook churn_model.ipynb
```

Run all cells from the project root. The notebook runs top to bottom in under a minute, with `random_state=42` throughout.
