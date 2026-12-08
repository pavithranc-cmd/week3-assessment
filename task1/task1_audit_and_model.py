"""Week 3 Assessment - Task 1: Data Audit and Model Evaluation.

Steps
1. Audit tickets_raw.csv: % missing, duplicates, category balance, casing problems.
2. Clean it and write tickets_clean.csv plus a before/after summary.
3. Baseline (always predict the most common training category) vs TF-IDF + LogisticRegression,
   80/20 stratified split. Report accuracy, macro F1 and confusion matrix for both.
4. List 3 misclassified tickets with a reason.
5. KMeans (k=3) on the same TF-IDF vectors without labels; compare clusters with categories.

Run:  python task1_audit_and_model.py   (writes results to task1_results.md)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
RAW = HERE / "tickets_raw.csv"
CLEAN = HERE / "tickets_clean.csv"
REPORT = HERE / "task1_results.md"
SEED = 42
LABELS = ["Account", "Billing", "Technical"]

out = []                      # lines for the markdown report (also printed)


def say(line=""):
    print(line)
    out.append(line)


def table(df: pd.DataFrame) -> str:
    """Small markdown table without needing the optional 'tabulate' package."""
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(rows)


# --------------------------------------------------------------------------- 1. audit
def audit(df: pd.DataFrame, title: str) -> dict:
    norm_text = df["text"].str.strip().str.lower().str.split().str.join(" ")
    stats = {
        "rows": len(df),
        "missing_cells": int(df.isna().sum().sum()),
        "rows_with_missing_text_or_category": int(df[["text", "category"]].isna().any(axis=1).sum()),
        "exact_duplicate_rows (ignoring ticket_id)": int(df.drop(columns="ticket_id").duplicated().sum()),
        "duplicates after normalising case/space": int(
            pd.DataFrame({"t": norm_text, "c": df["category"].str.strip().str.title()})
            .dropna().duplicated().sum()),
        "distinct category spellings": int(df["category"].dropna().nunique()),
    }
    say(f"### {title}")
    say(f"Rows: {stats['rows']}")
    say("")
    say("% missing per column:")
    say("")
    miss = (df.isna().mean() * 100).round(1).reset_index()
    miss.columns = ["column", "% missing"]
    say(table(miss))
    say("")
    for k, v in stats.items():
        if k != "rows":
            say(f"- {k}: {v}")
    say("")
    say("Category values as written (shows the inconsistent casing):")
    say("")
    vc = df["category"].fillna("<missing>").value_counts().reset_index()
    vc.columns = ["category", "count"]
    say(table(vc))
    say("")
    return stats


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Casing / whitespace: " account ", "BILLING" -> "Account", "Billing"
    df["category"] = df["category"].str.strip().str.title()
    df["text"] = df["text"].str.strip().str.split().str.join(" ")
    # Text and category are the input and the label: a row without them is useless and
    # guessing a label would leak our own opinion into the training data -> drop.
    df = df.dropna(subset=["text", "category"])
    # Duplicates: same ticket submitted twice (different id / casing). Keep the first.
    df = df.loc[~df["text"].str.lower().duplicated()]
    # Priority is not used by the model; fill instead of dropping a good ticket.
    df["priority"] = df["priority"].fillna("Unknown")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- 3. models
def report_model(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=LABELS),
                      index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
    say(f"**{name}**: accuracy {acc:.2f} | macro F1 {f1:.2f}")
    say("")
    say(table(cm.reset_index().rename(columns={"index": ""})))
    say("")
    return acc, f1


def explain(text: str, true: str, pred: str, df: pd.DataFrame) -> str:
    """Evidence for a mistake: refit on every OTHER ticket (so the model has not seen this
    one), then show which of its words were unknown and which known words pushed it."""
    rest = df[df["text"] != text]
    m = make_pipeline(TfidfVectorizer(stop_words="english"),
                      LogisticRegression(max_iter=1000, C=10)).fit(rest["text"], rest["category"])
    vec, lr = m.named_steps["tfidfvectorizer"], m.named_steps["logisticregression"]
    words = vec.build_analyzer()(text)
    unseen = [w for w in words if w not in vec.vocabulary_]
    known = [w for w in words if w in vec.vocabulary_]
    if not known:
        return (f"no word was seen in other tickets ({', '.join(unseen)}), so the model "
                f"falls back to the most common class")
    cls = list(lr.classes_)
    push = sorted(known, key=lambda w: lr.coef_[cls.index(pred), vec.vocabulary_[w]]
                  - lr.coef_[cls.index(true), vec.vocabulary_[w]], reverse=True)
    return (f"unseen words: {', '.join(unseen) or '-'}; the known word '{push[0]}' points "
            f"to {pred} more than {true}")


def main():
    raw = pd.read_csv(RAW)
    say("# Task 1 results - Data Audit and Model Evaluation")
    say("")
    say("## 1. Audit")
    before = audit(raw, "Before cleaning (tickets_raw.csv)")

    df = clean(raw)
    df.to_csv(CLEAN, index=False)
    after = audit(df, "After cleaning (tickets_clean.csv)")

    say("## 2. Before / after summary")
    say("")
    summary = pd.DataFrame({"metric": list(before), "before": list(before.values()),
                            "after": list(after.values())})
    say(table(summary))
    say("")
    say(f"**Rows {before['rows']} -> {after['rows']} after cleaning**")
    say("")
    bal = (df["category"].value_counts(normalize=True) * 100).round(1)
    say("Category balance after cleaning: " +
        ", ".join(f"{c} {p}% ({(df['category'] == c).sum()})" for c, p in bal.items()))
    say("")

    # ----------------------------------------------------------------- split + models
    X_tr, X_te, y_tr, y_te = train_test_split(df["text"], df["category"], test_size=0.2,
                                              stratify=df["category"], random_state=SEED)
    say("## 3. Baseline vs model")
    say("")
    say(f"80/20 stratified split (random_state={SEED}): {len(X_tr)} train, {len(X_te)} test")
    say("")

    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    say(f"Baseline always predicts the most common training category: "
        f"'{baseline.predict(X_te[:1])[0]}'")
    say("")
    b_acc, b_f1 = report_model("Baseline (most frequent)", y_te, baseline.predict(X_te))

    model = make_pipeline(TfidfVectorizer(stop_words="english"),
                          LogisticRegression(max_iter=1000, C=10))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    m_acc, m_f1 = report_model("TF-IDF + LogisticRegression", y_te, pred)

    say(f"**Baseline accuracy {b_acc:.2f} | Model accuracy {m_acc:.2f}, F1 {m_f1:.2f}**")
    say("")

    # 8 test rows is tiny: one ticket = 12.5 points of accuracy. Cross-validation over all
    # 38 rows gives a steadier number and more examples of mistakes to study.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_pred = cross_val_predict(model, df["text"], df["category"], cv=cv)
    cv_base = cross_val_predict(DummyClassifier(strategy="most_frequent"), df["text"],
                                df["category"], cv=cv)
    say("Sanity check with 5-fold cross-validation on all 38 tickets (every ticket is "
        "predicted once by a model that never saw it):")
    say("")
    say(f"- Baseline: accuracy {accuracy_score(df['category'], cv_base):.2f}, macro F1 "
        f"{f1_score(df['category'], cv_base, average='macro'):.2f}")
    say(f"- Model: accuracy {accuracy_score(df['category'], cv_pred):.2f}, macro F1 "
        f"{f1_score(df['category'], cv_pred, average='macro'):.2f}")
    say("")

    # ----------------------------------------------------------------- misclassified
    say("## 4. Misclassified tickets")
    say("")
    wrong = [(t, y, p, "test split") for t, y, p in zip(X_te, y_te, pred) if y != p]
    # The test split alone has too few errors; top up from the cross-validated predictions.
    for t, y, p in zip(df["text"], df["category"], cv_pred):
        if len(wrong) >= 3:
            break
        if y != p and t not in [w[0] for w in wrong]:
            wrong.append((t, y, p, "cross-validation"))
    rows = [{"ticket": t, "true": y, "predicted": p, "found in": src,
             "evidence": explain(t, y, p, df)} for t, y, p, src in wrong[:3]]
    say(table(pd.DataFrame(rows)))
    say("")

    # ----------------------------------------------------------------- unsupervised
    say("## 5. KMeans (k=3) on the same TF-IDF vectors, no labels")
    say("")
    X_all = TfidfVectorizer(stop_words="english").fit_transform(df["text"])
    km = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(X_all)
    df["cluster"] = km.labels_
    ct = pd.crosstab(df["cluster"], df["category"])
    say(table(ct.reset_index()))
    say("")
    purity = ct.max(axis=1).sum() / len(df)
    say(f"Cluster purity {purity:.2f} | adjusted Rand index "
        f"{adjusted_rand_score(df['category'], df['cluster']):.2f} (1 = perfect, 0 = random)")
    say("")
    terms = np.array(TfidfVectorizer(stop_words="english").fit(df["text"]).get_feature_names_out())
    for c in range(3):
        top = terms[np.argsort(km.cluster_centers_[c])[::-1][:6]]
        say(f"- cluster {c} top words: {', '.join(top)}")
    say("")
    say("**Clusters vs real categories (3 lines):**")
    say("")
    for c in ct.index:
        row = ct.loc[c]
        main, share = row.idxmax(), row.max() / row.sum()
        kind = "a clean" if share >= 0.85 else ("a mostly" if share >= 0.6 else "a mixed")
        say(f"{c + 1}. Cluster {c} ({row.sum()} tickets) is {kind} {main} group: "
            f"{row.max()} of {row.sum()} tickets ({share:.0%}) are {main}.")
    say("")
    say("KMeans groups tickets by shared words, not by which team should handle them, so only "
        "the clusters with very distinctive words (invoice/charge, account/log in) line up with "
        "a category. The labels in the supervised model are what make the split useful.")
    say("")

    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nWrote {CLEAN.name} and {REPORT.name}")


if __name__ == "__main__":
    main()
