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

**TF-IDF + LogisticRegression**: accuracy 0.88 | macro F1 0.84

|  | pred Account | pred Billing | pred Technical |
|---|---|---|---|
| true Account | 1 | 1 | 0 |
| true Billing | 0 | 3 | 0 |
| true Technical | 0 | 0 | 3 |

**Baseline accuracy 0.38 | Model accuracy 0.88, F1 0.84**

Sanity check with 5-fold cross-validation on all 38 tickets (every ticket is predicted once by a model that never saw it):

- Baseline: accuracy 0.37, macro F1 0.18
- Model: accuracy 0.89, macro F1 0.89

## 4. Misclassified tickets

| ticket | true | predicted | found in | evidence |
|---|---|---|---|---|
| Two-factor authentication code is not arriving on my phone | Account | Billing | test split | no word was seen in other tickets (factor, authentication, code, arriving, phone), so the model falls back to the most common class |
| The Slack integration keeps crashing and disconnecting | Technical | Billing | cross-validation | no word was seen in other tickets (slack, integration, keeps, crashing, disconnecting), so the model falls back to the most common class |
| How can I update my username and password | Account | Technical | cross-validation | unseen words: username; the known word 'update' points to Technical more than Account |

## 5. KMeans (k=3) on the same TF-IDF vectors, no labels

| cluster | Account | Billing | Technical |
|---|---|---|---|
| 0 | 4 | 7 | 13 |
| 1 | 7 | 1 | 0 |
| 2 | 0 | 6 | 0 |

Cluster purity 0.68 | adjusted Rand index 0.23 (1 = perfect, 0 = random)

- cluster 0 top words: page, payment, error, update, app, working
- cluster 1 top words: account, change, email, log, correct, delete
- cluster 2 top words: invoice, charge, bank, card, march, send

**Clusters vs real categories (3 lines):**

1. Cluster 0 (24 tickets) is a mixed Technical group: 13 of 24 tickets (54%) are Technical.
2. Cluster 1 (8 tickets) is a clean Account group: 7 of 8 tickets (88%) are Account.
3. Cluster 2 (6 tickets) is a clean Billing group: 6 of 6 tickets (100%) are Billing.

KMeans groups tickets by shared words, not by which team should handle them, so only the clusters with very distinctive words (invoice/charge, account/log in) line up with a category. The labels in the supervised model are what make the split useful.

