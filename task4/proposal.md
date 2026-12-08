# Technical Proposal: Contract Q&A Assistant

**Problem.** Legal and procurement staff answer questions from a 60-page supplier contract (notice period, liability cap, late-delivery penalty) by reading it by hand. That takes 15–30 minutes per question, and nobody records the source.

## 1. Recommended approach: RAG with citations
1. **Ingest** the PDF to text (OCR if scanned), keeping clause numbers and pages.
2. **Chunk** by clause (300–500 tokens) and **embed** each chunk into a vector store (e.g. FAISS).
3. **Retrieve** the top 5 clauses with hybrid search: semantic search for meaning plus keyword search for exact terms like "Clause 14.2".
4. **Answer** with an LLM at **temperature 0**, only from those clauses. It must cite the clause number, or reply *"Not found in the contract."*
5. **Show** the answer next to the cited clause text so the user can check it in one click.

**Baseline to beat:** put the whole contract (~40k tokens) into a 128k context window. That's simpler, but costs about 10× more per question (≈ $0.10 vs $0.01) and can miss details in the middle.

## 2. Data requirements
- The contract PDF and its amendments, as searchable text.
- **Gold test set from legal (about 1 day):** 50 real questions with the correct answer and clause, plus 10 questions the contract does not answer.
- An approved LLM and embedding endpoint that doesn't train on our data, to protect confidentiality.

## 3. Evaluation metrics and targets
| Metric | Target |
|---|---|
| **Answer correctness** on the 50 gold questions (judged by a lawyer) | **≥ 90%** |
| Right clause in the top 5 results (recall@5) | ≥ 95% |
| "Not found" on the 10 unanswerable questions (hallucination check) | ≥ 9 / 10 |
| Latency p95 / cost per question | < 5 s / < $0.02 |

## 4. Estimated build time: 3 weeks, 1 developer + about 2 days of legal time
**Week 1:** ingestion, chunking, retrieval; gold set; measure recall@5. **Week 2:** cited answers, "Not found" rule, simple UI, logging. **Week 3:** full evaluation, fixes, pilot with 3 lawyers, then go/no-go against the targets.

## 5. Key trade-offs
| Choice | Gain | Cost or risk |
|---|---|---|
| RAG vs whole contract in the prompt | About 10× cheaper, faster, cites a source | Can miss answers spread over clauses, so we use hybrid search and track recall@5 |
| Hosted vs local LLM | Better answers | Data leaves the network, so we need an enterprise agreement |
| Temperature 0 + "Not found" rule | Repeatable, fewer hallucinations | May refuse when the answer is only implied |
| Human review for decisions | Legal safety | Not fully automatic: it speeds up the lawyer, it doesn't replace them |

**Out of scope:** legal advice and auto-approving contracts. *"Why not just ask ChatGPT?" is answered in the presentation ([presentation_script.md](presentation_script.md), slide 6).*
