# Task 2 results - Embeddings and Semantic Search

Model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), 12 FAQs (4 HR, 4 IT, 4 Payroll). Cosine similarity hand-written with numpy (checked against sklearn).

## Comparison table

| Query | Keyword result | Semantic result (cosine) | Semantic top 3 |
|---|---|---|---|
| I cannot log in | no match - WRONG | How do I reset my password if I am locked out of my account? (0.514) - RIGHT | How do I reset my password if I am locked out of my account? (0.514)<br>Who do I contact if my laptop is broken? (0.357)<br>How do I connect to the office VPN? (0.141) |
| when is salary credited | Who do I contact if my salary amount is wrong? (1 shared word) - WRONG | On which date is the monthly pay deposited in my bank? (0.496) - RIGHT | On which date is the monthly pay deposited in my bank? (0.496)<br>Who do I contact if my salary amount is wrong? (0.451)<br>How do I download my payslip? (0.314) |
| work from home rules | no match - WRONG | What is the policy for working remotely? (0.461) - RIGHT | What is the policy for working remotely? (0.461)<br>How do I submit my tax declaration? (0.148)<br>Who do I contact if my salary amount is wrong? (0.147) |
| my computer is not switching on | no match - WRONG | Who do I contact if my laptop is broken? (0.382) - RIGHT | Who do I contact if my laptop is broken? (0.382)<br>How do I reset my password if I am locked out of my account? (0.295)<br>Who do I contact if my salary amount is wrong? (0.124) |
| how much time off can I take | no match - WRONG | What is the notice period when I resign? (0.352) - WRONG | What is the notice period when I resign? (0.352)<br>How many casual leaves do I get per year? (0.183)<br>What is the policy for working remotely? (0.125) |

Top-1 correct: keyword 0/5, semantic 4/5

## Two queries where semantic search wins, and why

1. **"when is salary credited"**: keyword search returned 'Who do I contact if my salary amount is wrong?' (wrong); semantic search returned 'On which date is the monthly pay deposited in my bank?' (cosine 0.496). Keyword search can only match the shared word 'salary', so it picked the FAQ about a wrong salary. The embedding model has learned that salary ~ pay and credited ~ deposited in my bank, so the two sentences point in nearly the same direction.
2. **"work from home rules"**: keyword search returned nothing; semantic search returned 'What is the policy for working remotely?' (cosine 0.461). There is no word in common with 'What is the policy for working remotely?', so keyword search finds nothing. In embedding space 'work from home' ~ 'working remotely' and 'rules' ~ 'policy': meaning, not spelling, decides the match.

## Where it fails

"how much time off can I take" picked the notice-period FAQ (0.35) over casual leave (0.18). Low scores mean low confidence: in production, set a threshold of about 0.4 and ask the user to rephrase, or combine keyword and semantic search.
