# Predicting Term Deposit Subscription for Right Clients

A machine-learning project that predicts which bank clients are most likely to subscribe to a term deposit, so a marketing team can spend its phone calls on the right people.

**Headline result:** ranking clients with a Random Forest and calling only the top 20% reaches about **66% of all subscribers** (random calling would reach 20%).

![Cumulative gains and lift by decile](images/gains.png)

## Business question

Phone campaigns are expensive and most clients say no: only about **11%** subscribe. Which clients should the bank call first?

## Dataset

- **Bank Marketing** dataset (`bank-additional-full.csv`): 41,188 phone calls made by a Portuguese bank, with client details, call history, economic indicators and the outcome (subscribed or not).
- Source: UCI Machine Learning Repository (copy used from Kaggle). Please cite: Moro, Cortez and Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems.
- The CSV is included in `dataset/bank-additional-full.csv`.

![Target distribution](images/target.png)

## What I did

1. **Cleaning:** removed 12 duplicate rows; kept `"unknown"` as its own category, because not answering can be informative.
2. **Feature fixes:** `pdays = 999` means "never contacted", so I turned it into a `previously_contacted` flag.
3. **Leakage control:** dropped `duration` (call length), which is only known after the call, when the outcome is already known.
4. **Exploratory analysis:** subscription rates by client group, month and previous outcome.
5. **Modelling:** four models (KNN, Logistic Regression, Decision Tree, Random Forest) in scikit-learn pipelines with scaling and one-hot encoding. Stratified 80/20 train/test split; hyper-parameters tuned with 3-fold cross-validation scored by ROC-AUC; balanced class weights where the model supports them.
6. **Evaluation:** ROC-AUC, F1, recall, precision and accuracy on the unseen test set, plus a fit check (train vs test), a gains analysis and error analysis.

## Key findings from the data

These are associations in past data, not proven causes.

- Clients who subscribed in an earlier campaign convert far more often than anyone else.
- Cellular contact converts better than landline.
- May has the most calls but a low success rate. March, September, October and December have fewer calls but higher rates.
- Repeated calls to the same client do not improve success.

![Age and previous outcome](images/age_prev_outcome.png)
![Calls and success rate by month](images/monthly.png)

## Results (test set, random seed 42)

| Model | ROC-AUC | F1 | Recall | Precision | Accuracy |
|---|---|---|---|---|---|
| **Random Forest** | **0.814** | **0.506** | 0.638 | 0.419 | 0.860 |
| Logistic Regression | 0.800 | 0.460 | 0.646 | 0.357 | 0.829 |
| Decision Tree | 0.799 | 0.484 | 0.632 | 0.392 | 0.848 |
| K-Nearest Neighbors | 0.791 | 0.331 | 0.222 | 0.650 | 0.899 |

KNN has the highest accuracy but finds only 22% of real subscribers, which shows why accuracy is misleading when only about 11% of clients say yes.

![Model comparison](images/metrics.png)
![ROC and precision-recall curves](images/roc_pr.png)

**Fit check:** no model overfits. Random Forest has a train AUC of 0.860 against 0.814 on test, a small gap.

![Train vs test](images/train_vs_test.png)

**Business value:** calling the top 10% of clients ranked by the model reaches 47% of all subscribers, and the top 20% reaches 66%. The top decile converts at 53% against 11% overall.

**Threshold:** moving the cut-off from 0.50 to 0.64 raises Random Forest's F1 from 0.506 to 0.530. A bank could choose its own cut-off depending on the cost of a wasted call versus a missed customer.

**Leakage demo:** adding `duration` pushes ROC-AUC to about 0.95, which looks impressive but cannot be used to decide whom to call.

## Limitations

- The data is from one Portuguese bank, roughly 2008 to 2010, so the numbers show that the method works, not that they would hold today.
- Scores are rankings, not true probabilities, because of the balanced class weights.
- Economic indicators describe the period of the call, not the client. A random split mixes periods, so a time-based split would be a stricter test.
- Using personal attributes (age, job, marital status) for targeting raises fairness and privacy questions that a real deployment would need to review.
- Associations only: the analysis cannot say why clients subscribe.

## Possible next steps

- Time-based train/test split.
- Gradient-boosted models.
- Cost-based choice of the decision threshold.

## How to run

The notebook was written for Google Colab and uploads the CSV with `google.colab.files.upload()`.

- **Colab:** open `term_deposit_prediction.ipynb`, run all cells, and upload `bank-additional-full.csv` when asked.
- **Locally:** install the packages in `requirements.txt` (pinning your versions with `pip freeze` is recommended), then replace the upload cell with `df = pd.read_csv("bank-additional-full.csv", sep=";")`.

## Project structure

```
term_deposit_prediction.ipynb   # full analysis
dataset/
  bank-additional-full.csv      # bank marketing data
  bank-additional-names.txt     # data dictionary
images/                         # charts used in this README
requirements.txt
README.md
```
