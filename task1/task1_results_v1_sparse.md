# Task 1 results - Data Audit and Model Evaluation

## 1. Audit
### Before cleaning (tickets_raw.csv)
Rows: 46

% missing per column:

| column | % missing |
|---|---|
| ticket_id | 0.0 |
| text | 4.3 |
| category | 4.3 |
| priority | 6.5 |

- missing_cells: 7
- rows_with_missing_text_or_category: 3
- exact_duplicate_rows (ignoring ticket_id): 1
- duplicates after normalising case/space: 5
- distinct category spellings: 9

Category values as written (shows the inconsistent casing):

| category | count |
|---|---|
| Billing | 13 |
| Technical | 12 |
| Account | 8 |
| billing | 3 |
| ACCOUNT | 2 |
| technical | 2 |
| account | 2 |
| <missing> | 2 |
| BILLING | 1 |
| TECHNICAL | 1 |

### After cleaning (tickets_clean.csv)
Rows: 38

% missing per column:

| column | % missing |
|---|---|
| ticket_id | 0.0 |
| text | 0.0 |
| category | 0.0 |
| priority | 0.0 |

- missing_cells: 0
- rows_with_missing_text_or_category: 0
- exact_duplicate_rows (ignoring ticket_id): 0
- duplicates after normalising case/space: 0
- distinct category spellings: 3

Category values as written (shows the inconsistent casing):

| category | count |
|---|---|
| Billing | 14 |
| Technical | 13 |
| Account | 11 |

## 2. Before / after summary

| metric | before | after |
|---|---|---|
| rows | 46 | 38 |
| missing_cells | 7 | 0 |
| rows_with_missing_text_or_category | 3 | 0 |
| exact_duplicate_rows (ignoring ticket_id) | 1 | 0 |
| duplicates after normalising case/space | 5 | 0 |
| distinct category spellings | 9 | 3 |

**Rows 46 -> 38 after cleaning**

Category balance after cleaning: Billing 36.8% (14), Technical 34.2% (13), Account 28.9% (11)

## 3. Baseline vs model

80/20 stratified split (random_state=42): 30 train, 8 test

Baseline always predicts the most common training category: 'Billing'

**Baseline (most frequent)**: accuracy 0.38 | macro F1 0.18

|  | pred Account | pred Billing | pred Technical |
|---|---|---|---|
| true Account | 0 | 2 | 0 |
| true Billing | 0 | 3 | 0 |
| true Technical | 0 | 3 | 0 |

**TF-IDF + LogisticRegression**: accuracy 0.62 | macro F1 0.63

|  | pred Account | pred Billing | pred Technical |
|---|---|---|---|
| true Account | 1 | 0 | 1 |
| true Billing | 0 | 2 | 1 |
| true Technical | 0 | 1 | 2 |

**Baseline accuracy 0.38 | Model accuracy 0.62, F1 0.63**

Sanity check with 5-fold cross-validation on all 38 tickets (every ticket is predicted once by a model that never saw it):

- Baseline: accuracy 0.37, macro F1 0.18
- Model: accuracy 0.61, macro F1 0.61

## 4. Misclassified tickets

| ticket | true | predicted | found in | auto reason |
|---|---|---|---|---|
| The page shows an error when I try to download my invoice | Technical | Billing | test split | words the model knows: shows, error, invoice; these point to Billing more than Technical |
| Two-factor authentication code is not arriving on my phone | Account | Technical | test split | none of its words appeared in training, so the model falls back to its prior |
| How do I get a refund for the annual plan | Billing | Technical | test split | none of its words appeared in training, so the model falls back to its prior |

## 5. KMeans (k=3) on the same TF-IDF vectors, no labels

| cluster | Account | Billing | Technical |
|---|---|---|---|
| 0 | 0 | 5 | 0 |
| 1 | 6 | 8 | 12 |
| 2 | 5 | 1 | 1 |

Cluster purity 0.58 | adjusted Rand index 0.09 (1 = perfect, 0 = random)

- cluster 0 top words: payment, card, coupon, applied, discount, renewal
- cluster 1 top words: update, email, error, address, charge, billing
- cluster 2 top words: account, new, company, owner, colleague, data

