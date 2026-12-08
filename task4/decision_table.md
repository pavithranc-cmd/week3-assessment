# Task 4a - Solution Decision Framework: 5 problems

Template: **Input type + Output type + Constraints (latency, cost, explainability) -> Tool choice**

Key: 🧑 = a human must review · ⛔ = AI/ML should NOT be used for this part

| # | Problem | Input type | Output type | Latency | Cost | Explainability | Tool choice | Human review / where AI must NOT be used |
|---|---|---|---|---|---|---|---|---|
| 1 | GST calculation on invoices | Structured: amount, HSN/SAC code, supplier and buyer state | Exact number (CGST+SGST or IGST) | Milliseconds, every invoice | Near zero | **Must be exact and auditable** (tax law) | **Rule-based code**: a rate table keyed by HSN code plus intra- or inter-state logic, with unit tests. *Optional:* OCR/ML only to *extract* fields from scanned invoices | ⛔ **No AI for the calculation.** It is a fixed formula, and a model that is right 99% of the time is still wrong on tax. 🧑 Finance approves rate-table changes and checks OCR extractions with low confidence |
| 2 | Current leave balance of an employee | Employee ID (structured) | One number from the HR system | < 1 s | Near zero | Must match the HRMS exactly | **Database query / HRMS API** (`SELECT balance ... WHERE emp_id = ?`). A chatbot may sit in front, but it must call the API (tool call) and never generate the number | ⛔ **No AI to produce the value.** An LLM would make up a plausible number. 🧑 HR handles disputes only |
| 3 | Ranking resumes for a role | Unstructured: resume PDFs + job description | Ranked shortlist with a reason for each | Minutes (batch) is fine | Low | **High**: legal and fairness risk, so candidates and auditors need to know why | **Rule filters** (must-have skills, years) + **embedding similarity** between JD and resume to *sort*. Hide name, gender, age and photo before scoring. Show the matched skills as the reason | 🧑 **A recruiter makes every shortlist/reject decision.** ⛔ **AI must NOT auto-reject or make the final hiring decision.** Audit for bias regularly (selection rate by group) |
| 4 | Answering questions from a 60-page contract | Unstructured: long PDF (~40k tokens) + natural-language question | Short answer **with the clause cited** | A few seconds | Low to medium per question | **High**: every answer must point to its source clause | **RAG**: chunk by clause, embed, retrieve the top 5 (hybrid with keyword search for clause numbers), then an LLM at temperature 0 that answers only from the retrieved text, cites the clause and says "I don't know" otherwise. See [proposal.md](proposal.md) | 🧑 **A lawyer reviews before any answer is used for a decision** (signing, dispute, payment). ⛔ The AI does not give legal advice or interpret clauses that are not in the text |
| 5 | Forecasting next month's sales | Structured time series: past monthly sales, promotions, seasonality | Number + range (prediction interval) | Batch, once a month | Low | Medium to high: managers need to trust it | **Classical forecasting**: start with a baseline (same month last year / 3-month moving average), then ETS/ARIMA or gradient boosting with calendar and promotion features. Use it only if it beats the baseline on back-tests (MAPE) | 🧑 The sales manager reviews and adjusts for events the data cannot know (new product, lost client). ⛔ **No LLM for the number.** LLMs do not forecast numeric series reliably |

## Summary of the decisions

* **Don't use ML for 1 and 2.** These are deterministic: a formula and a lookup. Code is faster, free, exact and auditable.
* **Use classic ML for 5** (structured numbers), and only if it beats a simple baseline. That is the same discipline as Task 1.
* **Use embeddings for 3** to sort candidates. A human makes the decision, because the cost of an unfair error is high.
* **Use an LLM + retrieval for 4.** It is the only problem where the input is long unstructured text and the output is natural language. Even here, it cites sources and a human signs off on anything that matters.
