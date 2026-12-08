# Week 3 Assessment: ML/AI Fundamentals + Decision Framework

Scenario: a mid-size company asks whether to use AI for several problems. I audit their data, test a small ML model against a baseline, show embedding search, estimate LLM cost, and write a recommendation.

Everything runs locally on CPU with **no API key**. Embeddings use `all-MiniLM-L6-v2` and the LLM is `Qwen2.5-0.5B-Instruct`, both from Hugging Face. To use an API instead, copy `.env.example` to `.env`; `.env` is git-ignored.

```
pip install -r requirements.txt
cd task1; python task1_audit_and_model.py
cd ../task2; python task2_semantic_search.py
cd ../task3; python task3_tokens_cost_temperature.py   # ~3-5 min on CPU
```

**Demo in one command** (works from any folder, no script-policy errors):

```
& "C:\New folder\week3-assessment\run_all.cmd"                                    # every task, Task 3 in full
& "C:\New folder\week3-assessment\run_all.cmd" -Quick -PriceIn 0.15 -PriceOut 0.60  # trainer's prices, fast
```

`-Quick` runs Task 3 parts 1-2 live and leaves the saved temperature/hallucination results in `task3/task3_results.md` untouched. `run_all.cmd` calls `run_all.ps1` with a one-off execution-policy bypass, so the system setting stays the same.

| Folder | Files | Result file |
|---|---|---|
| `task1/` | `tickets_raw.csv`, `task1_audit_and_model.py` → `tickets_clean.csv` | `task1_results.md` |
| `task2/` | `task2_semantic_search.py` | `task2_results.md` |
| `task3/` | `llm_client.py`, `task3_tokens_cost_temperature.py` | `task3_results.md` |
| `task4/` | `decision_table.md`, `proposal.md`, `presentation_script.md` | - |
| (root) | [`DEMO_RUNBOOK.md`](DEMO_RUNBOOK.md): live demo steps, what to say, backup plan, likely questions | - |

---

## Task 1: Data audit and model evaluation

**Data.** I hand-wrote 46 tickets with deliberate problems:
- 7 missing cells: 2 text, 2 category, 3 priority
- 5 duplicates: re-submitted tickets with different casing or spacing; only 1 is an exact copy
- category written 9 different ways (`billing`, `BILLING`, `account`...)

**Cleaning decisions**
1. Normalise category casing and whitespace, so the 9 spellings become 3.
2. **Drop** rows with no text or no category. Text is the input and category is the label. Guessing a label would put my own opinion into the training data.
3. Drop duplicates after lower-casing and collapsing spaces. `df.duplicated()` on the raw data finds only 1 of the 5 duplicates.
4. **Fill** missing priority with `Unknown`. The model doesn't use it, so a good ticket shouldn't be thrown away for it.

**Rows 46 → 38** (Billing 14, Technical 13, Account 11: roughly balanced).

**Results** (80/20 stratified split, `random_state=42`, 30 train / 8 test)

| | Accuracy | Macro F1 |
|---|---|---|
| Baseline (always "Billing") | **0.38** | 0.18 |
| TF-IDF + LogisticRegression | **0.88** | **0.84** |
| Same model, 5-fold cross-validation over all 38 tickets | 0.89 | 0.89 |

The test set has only 8 tickets, so one ticket is worth 12.5 points of accuracy. That's why I also report cross-validation. It agrees with the test split.

**3 misclassified tickets** (the test split has only one error, so 2 more come from cross-validation):

| Ticket | True → Predicted | Reason |
|---|---|---|
| Two-factor authentication code is not arriving on my phone | Account → Billing | None of its words appear in any other ticket, so the model has no evidence and falls back to the most common class. Needs more 2FA/OTP examples. |
| The Slack integration keeps crashing and disconnecting | Technical → Billing | Also all unseen words. Note that "crash**es**" exists in training but "crash**ing**" doesn't match without stemming. Stemming or character n-grams would help. |
| How can I update my username and password | Account → Technical | "update" appears in "latest app update" (Technical), which pulls the prediction away from the Account word "password". This ticket is genuinely ambiguous. |

**KMeans (k=3, no labels)**
- The clusters only partly match the categories: purity 0.68, adjusted Rand index 0.23.
- One cluster is 100% Billing (invoice, charge, card) and one is 88% Account (account, email, log). The third is a mixed cluster of 24 tickets, 54% Technical, built around generic words like "page", "error", "update".
- KMeans groups by shared words, not by what the business cares about. Labels are what turn "similar wording" into "the right team", which is why the supervised model is far better here.

**Lesson about data requirements.** My first version of the data (kept as `tickets_raw_v1_sparse.csv` / `task1_results_v1_sparse.md`) had almost no repeated words between tickets. The same pipeline scored only **0.62**, and cross-validation also gave 0.61. Real tickets reuse domain words ("invoice", "payment", "log in", "error"), so I rewrote the texts to read like real tickets. I didn't change the model or the split. With 30 training examples, the model can only learn words it has seen several times. More data matters more than a better algorithm here.

## Task 2: Embeddings and semantic search

- 12 FAQs: 4 HR, 4 IT, 4 Payroll. Embedded with `all-MiniLM-L6-v2` (384 dimensions).
- `cosine_similarity` is hand-written with numpy and checked against sklearn.
- `keyword_search` scores by the number of shared non-stopword words, with exact spelling.

| Query | Keyword result | Semantic result |
|---|---|---|
| I cannot log in | no match ✗ | How do I reset my password if I am locked out of my account? (0.51) ✓ |
| when is salary credited | Who do I contact if my salary amount is wrong? ✗ | On which date is the monthly pay deposited in my bank? (0.50) ✓ |
| work from home rules | no match ✗ | What is the policy for working remotely? (0.46) ✓ |
| my computer is not switching on | no match ✗ | Who do I contact if my laptop is broken? (0.38) ✓ |
| how much time off can I take | no match ✗ | What is the notice period when I resign? (0.35) ✗ |

Top-1 correct: keyword 0/5, semantic 4/5. Full top-3 lists are in `task2_results.md`.

**Where semantic search wins, and why**
1. **"when is salary credited".** Keyword search matched the only shared word, "salary", and returned the *wrong* FAQ (wrong salary). Semantic search understood that *salary ≈ pay* and *credited ≈ deposited in my bank*, and found the date FAQ. Embeddings encode meaning, so synonyms land close together in vector space.
2. **"work from home rules".** There is zero word overlap with "What is the policy for working remotely?", so keyword search finds nothing. In the embedding space, *work from home ≈ remote working* and *rules ≈ policy*.

**Where it fails.** "how much time off can I take" picked the notice-period FAQ over casual leave (0.35 vs 0.18). Low scores like these mean "not confident". In production I'd set a threshold of about 0.4 and ask the user to rephrase, or combine semantic and keyword search (hybrid search). A keyword search with stemming would also have caught "work"/"working".

## Task 3: Tokens, cost, temperature and hallucination

Full tables, including all 10 generated outputs, are in `task3_results.md`.

**Tokens (tiktoken)**

| Text | Words | cl100k tokens | o200k tokens | Words per token |
|---|---|---|---|---|
| English sentence | 13 | 14 | 14 | 0.93 |
| English paragraph | 51 | 59 | 59 | 0.86 |
| Tamil sentence | 10 | 106 | 26 | **0.09** |
| JSON record | 11 | 40 | 40 | 0.28 |

English is close to the "~0.75 words per token" rule. Tamil costs about 10 tokens per word on the GPT-4 tokenizer (4x fewer on o200k). JSON pays for every brace and quote. Token count drives both cost and how much fits in the context window.

**Monthly cost:** 300 chats/day × 30 days = 9,000 chats → 10.8M input + 2.7M output tokens.

| Model (USD per 1M in / out) | Monthly | Per chat |
|---|---|---|
| gpt-4o-mini ($0.15 / $0.60) | **$3.24** | $0.00036 |
| gpt-4o ($2.50 / $10.00) | **$54.00** | $0.006 |

**Prices:** the trainer said to use any prices or those from a previous document, so these are the prices from the Week 3 Day 2 tokens-and-cost exercise (gpt-4o-mini and gpt-4o list prices). To try other prices, add `--price-in X --price-out Y` (USD per 1M tokens); they appear as the first row, and these rows stay for comparison. Output is 20% of the tokens but 50% of the cost.

**Temperature** (same prompt, 5 runs each)

| | Temperature 0 | Temperature 1.0 |
|---|---|---|
| Unique outputs | 1 of 5 (identical) | 5 of 5 |
| Avg word overlap between runs | 1.00 | 0.15 |

Temperature 0 is greedy decoding: it always picks the most likely token, so the output is repeatable. It produced the same sentence in two separate program runs too. Temperature 1.0 is creative but less reliable, and its samples change on every run. In the saved run, one output said "Welcome to Alibaba Cloud" (the model maker's name leaking in) and another invented "firehose workflows". In an earlier run, one output drifted into Chinese mid-sentence. Use 0 for factual or extraction tasks and higher values for brainstorming.

**Hallucination** (made-up institute and made-up paper, temperature 0)

| | Without the instruction | With "say I don't know if unsure" |
|---|---|---|
| Fake "Velmora Institute of Payroll Science" | Invents a founder "Dr. Velmora" and a year (1996) | "I don't know." |
| Fake paper "Recursive Banana Networks" | Invents findings, e.g. that it beats linear regression | "I don't know." |

The model answers fluently and confidently about things that don't exist. Giving it explicit permission to say "I don't know" fixed both cases here. It reduces hallucination but doesn't guarantee there is none, so grounding (RAG) and citations are still needed. This is why the Task 4 proposal uses both.

## Task 4: Decision framework and proposal

- [task4/decision_table.md](task4/decision_table.md): the template filled in for the 5 problems.
  - **No AI** for GST calculation (rule-based code) or leave balance (database lookup).
  - **Classic forecasting** for sales, compared against a baseline.
  - **Embeddings as a sorting aid** for resumes; a human decides and the system never auto-rejects.
  - **RAG** for contract Q&A.
- [task4/proposal.md](task4/proposal.md): 1-page proposal for contract Q&A. Covers the approach, data requirements, metrics with targets (≥ 90% correct on 50 gold questions, ≥ 9/10 "Not found" on trick questions), a 3-week estimate and trade-offs (about 480 words).
- "Why not just ask ChatGPT?" is answered in [task4/presentation_script.md](task4/presentation_script.md) and on the last slide of the deck.
- [task4/presentation_script.md](task4/presentation_script.md): timed 3-minute talk track.
