
# Gear Safety Classifier

Predict whether a spur gear design is **Safer** or **High Risk** from seven design inputs, and give the probability of High Risk. Built for the **Avishkar Hackathon 2026** (AIML Club).

**Team Members:** _Chaman, Ishaan Roy, Saksham_

## Problem

In early gear design, a full strength calculation for every design takes time. This project is a quick first check: given a gear's design inputs, a machine learning model says "probably safe" or "probably risky" so that engineers know which designs need the full calculation.

- **Inputs (7):** module, number of teeth, face width, torque, speed (rpm), tensile strength, operating temperature
- **Target:** `high_risk` (1 = High Risk, 0 = Safer)
- **Labels** come from a bending-stress Safety Index: `allowable stress / effective stress`. Below 1 means High Risk.
- **Data:** 600 gears (480 in `train.xlsx`, 120 in `test.xlsx`)

## Approach

1. **Log features.** The Safety Index is built only from products and divisions of the inputs. Taking the natural log of every input turns it into sums and differences, so the High Risk rule becomes close to a straight-line boundary that Logistic Regression can learn.
2. **Two models, same split, same features:**
   - Logistic Regression
   - Random Forest (`random_state=42`)
3. **Split:** `train.xlsx` is split 80/20 (384 train, 96 held out) with `random_state=42` and `stratify=y`.
4. **Validation:** accuracy, precision, recall, F1 and confusion matrix on the held-out gears, plus stratified 5-fold cross-validation on the 384 training gears.
5. **Threshold:** a missed risky gear is the worst error, so thresholds 0.5, 0.4, 0.3 and 0.2 are compared on the separate 120-gear test file. We chose **0.4**.
6. **Checks:** Gear A and Gear B Safety Index by formula against the model, and an error analysis of where the model and the formula disagree.

## Results

### 96 held-out gears (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | 5-fold CV accuracy |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.969 | 0.956 | 0.977 | 0.966 | 0.917 (std 0.018) |
| Random Forest | 0.885 | 0.902 | 0.841 | 0.871 | 0.836 (std 0.044) |

Precision, recall and F1 are for the High Risk class.

### Separate 120-gear test file (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.925 | 0.925 | 0.907 | 0.916 |
| Random Forest | 0.842 | 0.830 | 0.815 | 0.822 |

**Logistic Regression is the final model:** better on every metric, more stable across folds, and explainable.

### Threshold choice (Logistic Regression, 120 test gears, measured against the formula class)

| Threshold | Missed High Risk | False alarms |
|---|---|---|
| 0.5 | 3 | 1 |
| **0.4** | **0** | **6** |
| 0.3 | 0 | 19 |
| 0.2 | 0 | 30 |

**0.4 is chosen:** it is the first threshold with no missed risky gear, and going lower only adds false alarms.

### Gear B (m = 2.5, z = 24, b = 20, T = 150 N·m, 2000 rpm, Sut = 500 MPa, 90 °C)

- By hand: Safety Index = **0.201**, so **High Risk**
- Logistic Regression: probability of High Risk **0.968**; Random Forest: **0.960**
- The model and the formula agree. The code also reproduces Gear A (Safety Index 4.94, Safer).

### Error analysis (120 test gears, threshold 0.4)

- **7 odd labels:** labels that contradict the formula (5.8%).
- **5 model errors:** false alarms on gears with Safety Index just above 1 (1.003 to 1.171), where any model is least certain.
- In total, 12 of the 120 gears (10%) are error cases: 7 odd labels + 5 model errors.

## Which inputs matter

Logistic Regression coefficients on the log inputs (`model_logReg.coef_`; negative lowers risk): module -4.29, tensile strength -2.68, teeth -2.47, torque +2.41, face width -2.08, temperature +0.19, speed +0.07.

- **Torque** raises tooth load in direct proportion, so stress and risk rise with it.
- **Module** appears squared in the bending stress, which makes it the strongest lever.

## Repository contents

| File | Purpose |
|---|---|
| `gear_safety_final.py` | Full pipeline: data loading, Safety Index function, both models, metrics, cross-validation, threshold table, Gear A/B, error analysis |
| `train.xlsx` | 480 labelled gears |
| `test.xlsx` | 120 labelled gears |
| `README.md` | This file |

## How to run

```bash
pip install pandas numpy scikit-learn openpyxl matplotlib
python gear_safety_final.py
```

Keep `train.xlsx` and `test.xlsx` in the same folder as the script. The script prints the metrics, cross-validation scores, threshold table and error analysis, then opens two confusion-matrix windows (close them to finish).

## Limitations

- Small held-out and test sets, so a difference of one or two gears changes a metric noticeably.
- About 5.8% of labels contradict the formula, which caps the achievable accuracy.
- Only a quick bending check: wear, pitting, dynamic loads and AGMA/ISO corrections are not included. Use this as a screening step before a full strength calculation.

## AI usage disclosure

AI tools were used for guidance and code review, as allowed by the hackathon rules. All results come from running the code in this repository.
