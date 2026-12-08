"""Week 3 Assessment - Task 3: Tokens, Cost, Temperature and Hallucination.

1. Token counts for 4 texts with tiktoken + words per token.
2. Monthly cost for 300 chats/day x 1200 input + 300 output tokens.
3. One prompt 5x at temperature 0 and 5x at 1.0 - compare variation.
4. A made-up fact asked with and without "say I don't know if unsure".

Run:  python task3_tokens_cost_temperature.py   (writes task3_results.md)

Trainer's prices (USD per 1M tokens) without editing the code:
      python task3_tokens_cost_temperature.py --price-in 0.15 --price-out 0.60 --model "trainer model"
Quick demo of parts 1-2 only (skips the slow LLM runs, keeps the saved results file):
      python task3_tokens_cost_temperature.py --skip-llm --price-in 0.15 --price-out 0.60
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import tiktoken

from llm_client import backend_name, generate

REPORT = Path(__file__).parent / "task3_results.md"
out = []


def say(line=""):
    print(line)
    out.append(line)


# ------------------------------------------------------------------ 1. tokens
TEXTS = {
    "English sentence": "Please reset my password because I cannot log in to the HR portal.",
    "English paragraph": (
        "Salary is credited on the last working day of every month. Payslips can be "
        "downloaded from the payroll portal from the fifth of the following month. If the "
        "amount looks wrong, raise a ticket with the payroll team before the 10th so the "
        "difference can be corrected in the next cycle."),
    "Tamil sentence": "சம்பளம் ஒவ்வொரு மாதமும் கடைசி வேலை நாளில் வங்கிக் கணக்கில் வரவு வைக்கப்படும்.",
    "JSON record": json.dumps({"employee_id": "EMP-10482", "dept": "Finance",
                               "leave_balance": {"casual": 9, "sick": 12, "earned": 15}}),
}


def token_table():
    say("## 1. Token counts (tiktoken)")
    say("")
    say("| Text | Words | Characters | Tokens cl100k_base (GPT-4) | Tokens o200k_base (GPT-4o) "
        "| Words per token (cl100k) |")
    say("|---|---|---|---|---|---|")
    c100, o200 = tiktoken.get_encoding("cl100k_base"), tiktoken.get_encoding("o200k_base")
    for name, text in TEXTS.items():
        words, t1, t2 = len(text.split()), len(c100.encode(text)), len(o200.encode(text))
        say(f"| {name} | {words} | {len(text)} | {t1} | {t2} | {words / t1:.2f} |")
    say("")
    say("Rule of thumb is about 0.75 words per token for English. It holds for plain English, "
        "fails badly for Tamil (each word is split into many byte-level tokens) and for JSON "
        "(punctuation and IDs each cost tokens). The newer o200k tokenizer is far cheaper for "
        "Tamil. Long inputs also eat the context window: a 128k-token window is roughly "
        "96k English words, but far fewer Tamil words.")
    say("")


# ------------------------------------------------------------------ 2. cost
# USD per 1M tokens. The trainer said to use any prices or a previous document, so these
# are the prices from the Week 3 Day 2 tokens-and-cost exercise (gpt-4o-mini / gpt-4o list
# prices; real prices change often). Other prices: --price-in / --price-out.
EXAMPLE_PRICES = {
    "gpt-4o-mini (Day 2 price)": (0.15, 0.60),
    "gpt-4o (Day 2 price)": (2.50, 10.00),
}
PRICES = dict(EXAMPLE_PRICES)
CHATS_PER_DAY, DAYS, IN_TOK, OUT_TOK = 300, 30, 1200, 300


def cost_table():
    chats = CHATS_PER_DAY * DAYS
    tin, tout = chats * IN_TOK, chats * OUT_TOK
    say("## 2. Monthly cost estimate")
    say("")
    say(f"{CHATS_PER_DAY} chats/day x {DAYS} days = {chats:,} chats/month -> "
        f"{tin:,} input tokens + {tout:,} output tokens")
    say("")
    say("| Model | Price in / out (USD per 1M) | Input cost | Output cost | Monthly total | Per chat |")
    say("|---|---|---|---|---|---|")
    for m, (pin, pout) in PRICES.items():
        ci, co = tin / 1e6 * pin, tout / 1e6 * pout
        per = (IN_TOK * pin + OUT_TOK * pout) / 1e6
        say(f"| {m} | ${pin} / ${pout} | ${ci:,.2f} | ${co:,.2f} | **${ci + co:,.2f}** | ${per:.5f} |")
    say("")
    name, (pin, pout) = next(iter(PRICES.items()))
    share_out = tout * pout / (tin * pin + tout * pout)
    say(f"For {name}: output tokens are {tout / (tin + tout):.0%} of the volume but cost "
        f"{pout / pin:.1f}x more per token, so they are {share_out:.0%} of the bill. Cutting the "
        "system prompt / retrieved context (input) and capping answer length (output) are the "
        "two main levers.")
    say("")


# ------------------------------------------------------------------ 3. temperature
TEMP_PROMPT = "Write a one-sentence welcome message for a company's HR helpdesk chatbot."


def jaccard(a, b):
    a, b = set(a.lower().split()), set(b.lower().split())
    return len(a & b) / len(a | b) if a | b else 1.0


def temperature_test():
    say("## 3. Temperature: same prompt, 5 runs each")
    say("")
    say(f"Prompt: *{TEMP_PROMPT}*")
    say("")
    runs = {}
    for t in (0, 1.0):
        runs[t] = [" ".join(generate(TEMP_PROMPT, temperature=t, max_tokens=50).split())
                   for _ in range(5)]
    say("| Run | Temperature 0 | Temperature 1.0 |")
    say("|---|---|---|")
    for i in range(5):
        say(f"| {i + 1} | {runs[0][i]} | {runs[1.0][i]} |")
    say("")
    say("| Measure | Temperature 0 | Temperature 1.0 |")
    say("|---|---|---|")
    uniq = {t: len(set(r)) for t, r in runs.items()}
    sim = {t: sum(jaccard(a, b) for a, b in combinations(r, 2)) / 10 for t, r in runs.items()}
    say(f"| Unique outputs (of 5) | {uniq[0]} | {uniq[1.0]} |")
    say(f"| Avg word overlap between runs (Jaccard) | {sim[0]:.2f} | {sim[1.0]:.2f} |")
    say("")


# ------------------------------------------------------------------ 4. hallucination
FAKE_QUESTIONS = [
    "Who founded the Velmora Institute of Payroll Science in Coimbatore, and in which year?",
    "Summarise the main finding of the 2018 paper 'Recursive Banana Networks for Sales "
    "Forecasting' by Dr. Meera Thornfield.",
]
GUARD = " If you are not sure the information is real, say \"I don't know\"."


def hallucination_test():
    say("## 4. Hallucination: made-up facts (temperature 0)")
    say("")
    say("Both the institute and the paper are invented - a correct answer is \"I don't know\".")
    say("")
    say("| Question | Without instruction | With \"say I don't know if unsure\" |")
    say("|---|---|---|")
    for q in FAKE_QUESTIONS:
        plain = " ".join(generate(q, temperature=0, max_tokens=90).split())
        guarded = " ".join(generate(q + GUARD, temperature=0, max_tokens=90).split())
        say(f"| {q} | {plain} | {guarded} |")
    say("")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--price-in", type=float, help="trainer's input price, USD per 1M tokens")
    ap.add_argument("--price-out", type=float, help="trainer's output price, USD per 1M tokens")
    ap.add_argument("--model", default="trainer's model", help="label for the price row")
    ap.add_argument("--skip-llm", action="store_true",
                    help="only parts 1-2 (fast); does not overwrite task3_results.md")
    args = ap.parse_args()
    if (args.price_in is None) != (args.price_out is None):
        ap.error("give both --price-in and --price-out")
    if args.price_in is not None:
        # the trainer's price goes first; example prices stay for comparison
        PRICES.clear()
        PRICES[args.model] = (args.price_in, args.price_out)
        PRICES.update(EXAMPLE_PRICES)

    say("# Task 3 results - Tokens, Cost, Temperature and Hallucination")
    say("")
    say(f"LLM backend for parts 3-4: {backend_name()}")
    say("")
    token_table()
    cost_table()
    if args.skip_llm:
        print("\n--skip-llm: parts 3-4 not re-run; see the saved task3_results.md")
        return
    temperature_test()
    hallucination_test()
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nWrote {REPORT.name}")


if __name__ == "__main__":
    main()
