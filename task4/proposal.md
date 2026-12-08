# Technical Proposal - Contract Q&A Assistant

**Problem.** Legal and procurement staff need fast, reliable answers from a 60-page supplier contract (for example: notice period for termination, liability cap, penalty for late delivery). Today someone reads the PDF manually each time, which takes 15 to 30 minutes per question.

## 1. Recommended approach: Retrieval-Augmented Generation (RAG) with citations

1. **Ingest:** extract the PDF text (OCR if scanned), keeping clause numbers and headings.
2. **Chunk** by clause (about 300 to 500 tokens, with a small overlap) and store the clause number and page with each chunk.
3. **Embed** the chunks (e.g. `bge-small-en`, or the company's approved embedding API) into a vector store (FAISS or Chroma).
4. **Retrieve** with a hybrid search: semantic search for meaning plus keyword/BM25 for exact terms such as "Clause 14.2" or defined terms. Take the top 5 chunks.
5. **Generate** with an LLM at **temperature 0**. The prompt says: answer *only* from the given clauses, cite the clause number, and say *"Not found in the contract"* if the answer is not there.
6. **Show** the answer and the exact cited clause text side by side, so the user checks the source in one click.

*Alternative considered:* the whole contract (about 40k tokens) fits in a 128k context window. That is simpler, but costs about 10 times more per question (about $0.10 vs $0.01 on gpt-4o), is slower, and long-context models miss details in the middle. We keep it as the **baseline** that RAG must match or beat.

## 2. Data requirements

| Data | Purpose | Owner |
|---|---|---|
| The contract PDF(s) and amendments, text-searchable | Knowledge source | Legal |
| **Gold test set: 50 real questions** with the correct answer and clause number, plus **10 questions whose answer is not in the contract** | Evaluation | Legal (about 1 day of effort) |
| Glossary of defined terms ("Effective Date", "Deliverables") | Better retrieval | Legal |
| Approved LLM/embedding endpoint with a no-training, data-residency agreement | Confidentiality | IT / Security |

## 3. Evaluation metrics and targets

| Metric | Target |
|---|---|
| **Answer correctness** on the 50 gold questions (judged by a lawyer) | **≥ 90%** |
| Retrieval recall@5 (correct clause is in the top 5 chunks) | ≥ 95% |
| Correct "Not found" on the 10 unanswerable questions (hallucination check) | ≥ 9 / 10 |
| Citation accuracy (cited clause actually supports the answer) | ≥ 95% |
| Latency p95 / cost per question | < 5 s / < $0.02 |

## 4. Estimated build time: about 3 weeks for 1 developer, plus about 2 days of legal time

* **Week 1:** PDF ingestion, clause chunking, embeddings, retrieval; legal writes the gold set; measure recall@5.
* **Week 2:** prompt with citations and "Not found", simple web UI, logging.
* **Week 3:** run the full evaluation, fix failure cases, pilot with 3 legal users, then a go/no-go against the targets.

## 5. Key trade-offs

| Choice | Gain | Cost / risk |
|---|---|---|
| RAG vs whole contract in context | About 10x cheaper, faster, cites a clause | Can miss an answer spread over several clauses → hybrid search, top-5, recall metric |
| Hosted LLM vs local open model | Better answer quality | Data leaves the network → enterprise agreement, or a local model if policy forbids it |
| Temperature 0 + "Not found" rule | Repeatable, fewer hallucinations | Sometimes refuses when the answer is implied rather than stated |
| Human review for decisions | Legal safety | Not fully automatic. The tool speeds up reading; it does not replace the lawyer |

**Not in scope:** legal advice, comparing against market terms, or auto-approving contracts. A human signs off on anything used for a decision.

---

### "Why not just ask ChatGPT?"

1. **Confidentiality.** Uploading a supplier contract to a consumer chatbot may break the NDA and the data policy. Our version runs on an approved endpoint with no training on our data, plus access control and an audit log.
2. **Proof, not just an answer.** ChatGPT gives a fluent answer with no guaranteed source. It can describe a *typical* termination clause instead of *this* one, which is a hallucination. Our system cites the exact clause and shows it.
3. **Measured and repeatable.** We know its accuracy (≥ 90% on 50 lawyer-checked questions) and the answer is the same every time (temperature 0). Ad-hoc chats are never tested.
4. **Scales to the real job.** It handles many contracts and versions, team-wide and integrated with the document system, at about 1 cent per question.

*Honest answer:* for one person reading one non-confidential contract once, ChatGPT is fine. This proposal is for repeated, confidential, auditable use.
