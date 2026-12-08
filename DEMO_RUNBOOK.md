# Live demo runbook (about 10 minutes + 3-minute presentation)

Everything you need on the day, in order. **Commands** are what you type; **Say** is a short line to say while the output appears.

## Before the trainer arrives (5 minutes)

1. Open **PowerShell**, go to the project, and set up this window. The `$py` line points to the venv's Python; the system `python` lacks the packages. The other lines keep the output clean and offline.
   ```powershell
   cd "C:\New folder\week3-assessment"
   $py = "C:\New folder\venv\Scripts\python.exe"
   $env:HF_HUB_OFFLINE = "1"; $env:HF_HUB_VERBOSITY = "error"; $env:TRANSFORMERS_VERBOSITY = "error"; $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
   ```
   If you open a new window, run these 4 lines again.
2. Warm-up run. This loads the models into the disk cache so the real demo is fast. Swap in your trainer's prices:
   ```powershell
   .\run_all.cmd -Quick -PriceIn 0.15 -PriceOut 0.60
   ```
   It must end with **"All tasks ran OK."**
3. Open these in VS Code or a browser tab, ready to switch to:
   - `README.md` (results summary)
   - `task3\task3_results.md` (temperature and hallucination tables)
   - `task4\decision_table.md`
4. Open the slide deck (link in your chat with Claude). Press **Present**, then go back to slide 1.
5. Have the GitHub repo open: https://github.com/pavithranc-cmd/week3-assessment

---

## Task 1 - Data audit and model (about 3 min)

```powershell
cd task1; & $py task1_audit_and_model.py; cd ..
```

| Point at | Say |
|---|---|
| "% missing" and "Category values as written" | "I put in 7 missing cells, 5 duplicates and 9 spellings of 3 categories." |
| Before / after table | "I dropped rows with no text or no label, because guessing a label would put my opinion into the training data. I filled missing priority because the model doesn't use it. **46 rows to 38.**" |
| "Baseline accuracy 0.38" | "The baseline always says Billing and gets 38%. Any model has to beat that." |
| Model 0.88 + cross-validation 0.89 | "TF-IDF plus logistic regression gets 88%. The test set is only 8 tickets, so I checked with 5-fold cross-validation and it agrees: 89%." |
| Misclassified tickets | "The 2FA ticket has no words the model has seen. 'crashing' doesn't match 'crashes' without stemming. 'update' pulls the username ticket towards Technical." |
| KMeans table | "Without labels, KMeans groups by shared words, not by team. One cluster is pure Billing, but one big cluster mixes everything. Labels are what make it useful." |

**Extra point if there's time:** "My first dataset had almost no repeated words and scored 0.62. Real tickets reuse words like invoice and login. Data matters more than the algorithm here."

## Task 2 - Semantic search (about 2 min)

```powershell
cd task2; & $py task2_semantic_search.py; cd ..
```

| Point at | Say |
|---|---|
| "I cannot log in" → reset password | "Keyword search finds nothing, because there are no shared words. Embeddings know that 'can't log in' means 'locked out'." |
| "when is salary credited" | "Keyword search matched only 'salary' and returned the **wrong** FAQ. Semantic search knows salary = pay and credited = deposited." |
| "how much time off" | "It's not perfect: this one failed at a low score of 0.35. In production I'd set a threshold and ask the user to rephrase." |
| "Top-1 correct: keyword 0/5, semantic 4/5" | "Cosine similarity is my own numpy function, checked against sklearn." |

## Task 3 - Tokens, cost, temperature (about 2 min)

```powershell
cd task3; & $py task3_tokens_cost_temperature.py --skip-llm --price-in 0.15 --price-out 0.60 --model "trainer price"; cd ..
```
Then open `task3\task3_results.md` for parts 3 and 4. The full run takes 3-5 minutes, too slow to run live.

| Point at | Say |
|---|---|
| Token table | "English is about 0.9 words per token. Tamil is 0.09: ten times more expensive per word. JSON pays for every brace." |
| Cost table | "300 chats a day is 10.8 million input and 2.7 million output tokens a month. Output is 20% of tokens but half the bill." |
| Temperature table (results file) | "At temperature 0 all 5 runs were identical. At 1.0 all 5 differed, and one even said 'Welcome to Alibaba Cloud'." |
| Hallucination table | "I asked about an institute and a paper that don't exist. Without the instruction it invented a founder and a year. With 'say I don't know' it said 'I don't know' both times." |

## Task 4 - Decision table (about 1 min), then the presentation (3 min)

Open `task4\decision_table.md`.
**Say:** "Two of the five problems should **not** use AI at all. GST is a formula and leave balance is a database lookup. Sales forecasting is classic time-series against a baseline. Resumes use embeddings to sort, but a recruiter decides. Only the contract Q&A needs an LLM, and that's my proposal."

Then switch to the deck and present. The speaker notes on each slide have the timed script; it's also in `task4\presentation_script.md`.

| Slide | Time | Key line |
|---|---|---|
| 1 Cover | 0:00 | "How we answer contract questions quickly and safely." |
| 2 Problem | 0:10 | "15 to 30 minutes per question, and no record of the source." |
| 3 Approach | 0:30 | "Retrieve the clause, answer only from it, cite it, or say Not found." |
| 4 Metrics | 1:15 | "90% correct, 9 of 10 trick questions answered with Not found." |
| 5 Plan | 1:50 | "Three weeks; it speeds up the lawyer, it doesn't replace them." |
| 6 ChatGPT | 2:20 | "Confidential, cited, measured, built for the team. ChatGPT is fine for one-off public reading." |

---

## If something goes wrong

| Problem | Fix |
|---|---|
| `run_all.cmd` "not recognized" | You are in the wrong folder. Run `cd "C:\New folder\week3-assessment"` first. |
| `ModuleNotFoundError` or `$py` empty | You opened a new window: run the 4 setup lines from "Before the trainer arrives" again. |
| A script is slow or fails | Open its saved `taskN_results.md` file. It contains the same output. |
| No internet | Everything runs offline; the models are cached. |

## Likely trainer questions

| Question | Answer |
|---|---|
| Why macro F1 and not just accuracy? | "Macro F1 averages each category equally. The baseline has 38% accuracy but 0.18 F1, because it never predicts Account or Technical. F1 exposes that." |
| Why is 0.88 trustworthy on 8 test rows? | "On its own it isn't: one ticket is 12.5 points. That's why I added 5-fold cross-validation over all 38 tickets, which gave 0.89." |
| Why did you rewrite the dataset? | "The first version had almost no shared words and scored 0.62. I kept the model and split the same and made the tickets realistic. Both versions are in the repo, so it's transparent." |
| Why cosine and not Euclidean distance? | "Cosine compares direction, i.e. meaning, and ignores vector length, so a long and a short sentence with the same meaning still match." |
| Is temperature 0 always deterministic? | "Locally, yes: greedy decoding gave identical output in two separate runs. Hosted APIs are usually but not guaranteed identical, because of batching and hardware." |
| Does "say I don't know" stop hallucination? | "It reduced it here, but it's not a guarantee. That's why the proposal adds retrieval, citations and 10 trick questions in the test set." |
| Why RAG and not the whole contract in the prompt? | "It fits in 128k, but costs about 10× more per question and long-context models miss details in the middle. I keep it as the baseline to beat." |
| Why no AI for GST? | "It's a fixed formula with legal consequences. Code is exact, instant, free and auditable. A model that's right 99% of the time is still wrong on tax." |
