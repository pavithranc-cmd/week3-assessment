# 3-minute presentation script - Contract Q&A proposal

**[0:00 - 0:25] Problem**
"Our legal and procurement teams answer questions from a 60-page supplier contract by reading it by hand: notice periods, liability caps, penalties. That takes 15 to 30 minutes per question, and it is easy to miss an amendment."

**[0:25 - 1:15] Approach**
"I recommend Retrieval-Augmented Generation with citations. We split the contract by clause, embed each clause, and for each question we retrieve the 5 most relevant clauses with semantic plus keyword search. The LLM runs at temperature 0. It may answer only from those clauses, it must cite the clause number, and it must say 'Not found' otherwise. The user sees the answer next to the exact clause text.
The whole contract would fit in a 128k context window, but that costs about ten times more per question and can miss details in the middle, so we use it as the baseline to beat."

**[1:15 - 1:50] Data and evaluation**
"Legal gives us about one day of work: 50 real questions with the correct clause, plus 10 questions that the contract does not answer. Our go/no-go targets: at least 90% correct answers, the right clause in the top 5 at least 95% of the time, and 'Not found' on at least 9 of the 10 trick questions. Under 5 seconds and under 2 cents per question."

**[1:50 - 2:20] Plan and trade-offs**
"Three weeks for one developer: retrieval and the test set in week 1, answers with citations and a UI in week 2, evaluation and a pilot with 3 lawyers in week 3. The trade-off is that it supports the lawyer, it does not replace them. Anything used to sign, pay or dispute is still reviewed by a human."

**[2:20 - 3:00] "Why not just ask ChatGPT?"**
"Four reasons. One, confidentiality: uploading a supplier contract to a consumer tool can break our NDA. Two, proof: ChatGPT can describe a *typical* clause instead of *ours*. We show the exact clause every time. Three, we have *measured* accuracy and the same answer every time, instead of a one-off chat. Four, it scales to every contract and version, for the whole team, at about a cent per question. To be honest, for one person reading one public contract once, ChatGPT is fine. This is for repeated, confidential, auditable work."
