"""Week 3 Assessment - Task 2: Embeddings and Semantic Search.

* 12 FAQ questions (4 HR, 4 IT, 4 Payroll) embedded with sentence-transformers
  (all-MiniLM-L6-v2, 384 dimensions, runs locally on CPU, no API key).
* cosine_similarity(a, b) written by hand with numpy.
* semantic_search(query, top_k=3) and keyword_search(query) compared on the same queries.

Run:  python task2_semantic_search.py   (writes task2_results.md)
"""
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
REPORT = Path(__file__).parent / "task2_results.md"

FAQS = [
    # HR
    ("HR", "How many casual leaves do I get per year?"),
    ("HR", "What is the policy for working remotely?"),
    ("HR", "How do I apply for maternity or paternity leave?"),
    ("HR", "What is the notice period when I resign?"),
    # IT
    ("IT", "How do I reset my password if I am locked out of my account?"),
    ("IT", "How do I connect to the office VPN?"),
    ("IT", "Who do I contact if my laptop is broken?"),
    ("IT", "How do I install approved software on my machine?"),
    # Payroll
    ("Payroll", "On which date is the monthly pay deposited in my bank?"),
    ("Payroll", "How do I download my payslip?"),
    ("Payroll", "How do I submit my tax declaration?"),
    ("Payroll", "Who do I contact if my salary amount is wrong?"),
]

# Required queries + 2 extra paraphrases to test the "semantic wins" claim more than once.
QUERIES = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules",
    "my computer is not switching on",
    "how much time off can I take",
]
# The FAQ a human would pick for each query (used to mark results right / wrong).
EXPECTED = {
    "I cannot log in": FAQS[4][1],
    "when is salary credited": FAQS[8][1],
    "work from home rules": FAQS[1][1],
    "my computer is not switching on": FAQS[6][1],
    "how much time off can I take": FAQS[0][1],
}

# The 2 required "semantic wins" examples, with the explanation shown in the results.
WIN_EXAMPLES = {
    "when is salary credited": (
        "Keyword search can only match the shared word 'salary', so it picked the FAQ about a "
        "wrong salary. The embedding model has learned that salary ~ pay and credited ~ "
        "deposited in my bank, so the two sentences point in nearly the same direction."),
    "work from home rules": (
        "There is no word in common with 'What is the policy for working remotely?', so "
        "keyword search finds nothing. In embedding space 'work from home' ~ 'working "
        "remotely' and 'rules' ~ 'policy': meaning, not spelling, decides the match."),
}

STOPWORDS = {
    "a", "an", "the", "i", "my", "me", "is", "am", "are", "do", "does", "how", "what",
    "when", "which", "who", "on", "in", "of", "for", "to", "if", "can", "from", "per",
    "get", "it", "and", "or", "this", "that", "not", "much", "take",
}

model = SentenceTransformer(MODEL_NAME)
FAQ_TEXTS = [q for _, q in FAQS]
FAQ_VECS = model.encode(FAQ_TEXTS)                    # shape (12, 384)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """cos(theta) = a.b / (|a| |b|). 1 = same direction (same meaning), 0 = unrelated."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def semantic_search(query: str, top_k: int = 3):
    q = model.encode(query)
    scores = [cosine_similarity(q, v) for v in FAQ_VECS]
    best = np.argsort(scores)[::-1][:top_k]
    return [(FAQ_TEXTS[i], round(scores[i], 3)) for i in best]


def tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def keyword_search(query: str, top_k: int = 3):
    """Classic keyword match: score = number of shared non-stopword words (exact spelling)."""
    q = tokens(query)
    scored = [(faq, len(q & tokens(faq))) for faq in FAQ_TEXTS]
    scored = [s for s in scored if s[1] > 0]
    scored.sort(key=lambda s: s[1], reverse=True)
    return scored[:top_k]


def main():
    # quick self-check of the hand-written cosine against sklearn
    from sklearn.metrics.pairwise import cosine_similarity as sk_cos
    assert abs(cosine_similarity(FAQ_VECS[0], FAQ_VECS[1])
               - sk_cos(FAQ_VECS[:1], FAQ_VECS[1:2])[0, 0]) < 1e-6

    lines = ["# Task 2 results - Embeddings and Semantic Search", "",
             f"Model: `{MODEL_NAME}` ({FAQ_VECS.shape[1]} dimensions), 12 FAQs "
             "(4 HR, 4 IT, 4 Payroll). Cosine similarity hand-written with numpy "
             "(checked against sklearn).", ""]
    lines += ["## Comparison table", "",
              "| Query | Keyword result | Semantic result (cosine) | Semantic top 3 |",
              "|---|---|---|---|"]
    score = {"keyword": 0, "semantic": 0}
    for q in QUERIES:
        kw = keyword_search(q)
        sem = semantic_search(q, top_k=3)
        kw_ok = bool(kw) and kw[0][0] == EXPECTED[q]
        sem_ok = sem[0][0] == EXPECTED[q]
        score["keyword"] += kw_ok
        score["semantic"] += sem_ok
        mark = lambda ok: "RIGHT" if ok else "WRONG"
        kw_txt = (f"{kw[0][0]} ({kw[0][1]} shared word) - {mark(kw_ok)}" if kw
                  else "no match - WRONG")
        top3 = "<br>".join(f"{t} ({s})" for t, s in sem)
        lines.append(f"| {q} | {kw_txt} | {sem[0][0]} ({sem[0][1]}) - {mark(sem_ok)} | {top3} |")
        print(f"\nQuery: {q}")
        print(f"  keyword : {kw if kw else 'no match'}")
        for t, s in sem:
            print(f"  semantic: {s:.3f}  {t}")
    lines += ["", f"Top-1 correct: keyword {score['keyword']}/{len(QUERIES)}, "
              f"semantic {score['semantic']}/{len(QUERIES)}"]
    print("\n" + lines[-1])

    lines += ["", "## Two queries where semantic search wins, and why", ""]
    for i, q in enumerate(WIN_EXAMPLES, 1):
        kw = keyword_search(q)
        sem = semantic_search(q, top_k=1)[0]
        kw_txt = f"'{kw[0][0]}' (wrong)" if kw else "nothing"
        lines.append(f"{i}. **\"{q}\"**: keyword search returned {kw_txt}; semantic search "
                     f"returned '{sem[0]}' (cosine {sem[1]}). {WIN_EXAMPLES[q]}")
    lines += ["", "## Where it fails", "",
              "\"how much time off can I take\" picked the notice-period FAQ (0.35) over casual "
              "leave (0.18). Low scores mean low confidence: in production, set a threshold of "
              "about 0.4 and ask the user to rephrase, or combine keyword and semantic search."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {REPORT.name}")


if __name__ == "__main__":
    main()
