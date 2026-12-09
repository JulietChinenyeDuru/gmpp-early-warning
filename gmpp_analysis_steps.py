# I run the whole GMPP analysis: explore the panel, set the baselines and test the commentary text.
# Use inside Colab with:  %run gmpp_analysis_steps.py
from IPython.display import display

# I load the panel, uploading it first if this Colab session does not have it yet.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if not os.path.exists("gmpp_panel.csv"):
    from google.colab import files
    files.upload()   # choose gmpp_panel.csv from your computer

panel = pd.read_csv("gmpp_panel.csv", low_memory=False)
print(f"{len(panel):,} project-year rows | {panel['project_key'].nunique():,} projects | "
      f"{panel['snapshot'].nunique()} snapshots ({panel['snapshot'].min()} to {panel['snapshot'].max()})")

# I count projects, ratings and commentaries in each snapshot.
overview = panel.groupby("snapshot").agg(
    projects=("project_key", "size"),
    rated=("dca_3", lambda s: s.notna().sum()),
    green=("dca_3", lambda s: (s == 1).sum()),
    amber=("dca_3", lambda s: (s == 2).sum()),
    red=("dca_3", lambda s: (s == 3).sum()),
    with_commentary=("dca_commentary", lambda s: s.notna().sum()),
)
display(overview)

# I chart the share of Green, Amber and Red projects in each snapshot.
shares = overview[["green", "amber", "red"]].div(overview["rated"], axis=0) * 100
ax = shares.plot(kind="bar", stacked=True, figsize=(10, 4),
                 color=["#2e7d32", "#f9a825", "#c62828"], width=0.8)
ax.set_ylabel("% of rated projects")
ax.set_xlabel("Snapshot")
ax.set_title("Delivery confidence across the GMPP, 2012–2026 (3-level scale)")
ax.legend(["Green (incl. Amber/Green)", "Amber", "Red (incl. Amber/Red)"], bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig("fig1_dca_shares.png", dpi=200)
display(plt.show())

# I keep the usable transitions and show how ratings move from one snapshot to the next.
trans = panel.dropna(subset=["dca_3", "next_dca_3"])
trans = trans[(trans["next_gap_months"] <= 18) & (~trans["crosses_scale_change"].astype(bool))].copy()
print(f"Usable transitions: {len(trans):,}")
print(f"Fell: {int(trans['fell_next_3'].sum())} ({trans['fell_next_3'].mean():.1%})")

labels = {1: "Green", 2: "Amber", 3: "Red"}
matrix = pd.crosstab(trans["dca_3"].map(labels), trans["next_dca_3"].map(labels),
                     normalize="index").loc[["Green", "Amber", "Red"], ["Green", "Amber", "Red"]] * 100
display(matrix.round(1))

# I draw the transition matrix as a heatmap for the paper.
fig, ax = plt.subplots(figsize=(4.5, 3.8))
im = ax.imshow(matrix.values, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(3), matrix.columns)
ax.set_yticks(range(3), matrix.index)
ax.set_xlabel("Rating at next snapshot")
ax.set_ylabel("Rating now")
for i in range(3):
    for j in range(3):
        v = matrix.values[i, j]
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 60 else "black")
ax.set_title("Rating transitions (row %)")
plt.tight_layout()
plt.savefig("fig2_transitions.png", dpi=200)
display(plt.show())

# I restrict to projects that can fall (Green or Amber now) and show fall rates by snapshot and category.
at_risk = trans[trans["dca_3"] < 3].copy()
print(f"Projects that can fall: {len(at_risk):,} transitions | fell: {int(at_risk['fell_next_3'].sum())} "
      f"({at_risk['fell_next_3'].mean():.1%})\n")

by_snap = at_risk.groupby("snapshot")["fell_next_3"].agg(n="size", fell="sum", rate="mean")
by_snap["rate"] = (by_snap["rate"] * 100).round(1)
print(by_snap.to_string())

cat = at_risk["category"].fillna("Not recorded").str.replace(r"\s*\(.*\)", "", regex=True).str.strip()
by_cat = at_risk.groupby(cat)["fell_next_3"].agg(n="size", fell="sum", rate="mean").sort_values("n", ascending=False)
by_cat["rate"] = (by_cat["rate"] * 100).round(1)
display(by_cat)

# I measure commentary length and compare projects that later fell with those that did not.
at_risk["comment_words"] = at_risk["dca_commentary"].fillna("").str.split().str.len()
summary = at_risk.groupby("fell_next_3")["comment_words"].describe()[["count", "mean", "50%", "max"]]
summary.index = ["Did not fall", "Fell"]
display(summary.round(0))

# I list the words used more often before a fall than otherwise (a first, simple look at the text).
import re
from collections import Counter

stop = set("""the a an and or of to in on for with is are was were be been this that it its as at by from
has have had will would can could not no but which their there these those than then also into over under
project programme dca ipa sro delivery confidence assessment rating rag amber green red""".split())

def words(text):
    return [w for w in re.findall(r"[a-z]{3,}", str(text).lower()) if w not in stop]

fell_counts = Counter(w for t in at_risk.loc[at_risk.fell_next_3 == 1, "dca_commentary"] for w in set(words(t)))
stay_counts = Counter(w for t in at_risk.loc[at_risk.fell_next_3 == 0, "dca_commentary"] for w in set(words(t)))
n_fell, n_stay = (at_risk.fell_next_3 == 1).sum(), (at_risk.fell_next_3 == 0).sum()

rows = []
for w in set(fell_counts) | set(stay_counts):
    a, b = fell_counts[w], stay_counts[w]
    if a + b >= 30:
        rows.append((w, a / n_fell * 100, b / n_stay * 100, np.log(((a + 1) / (n_fell + 2)) / ((b + 1) / (n_stay + 2)))))
words_df = pd.DataFrame(rows, columns=["word", "% of fell", "% of not fell", "log ratio"]).sort_values("log ratio")
print("More common before a FALL:")
print(words_df.tail(20).iloc[::-1].round(2).to_string(index=False))
print("\nMore common when the rating did NOT fall:")
print(words_df.head(15).round(2).to_string(index=False))

# I build simple project-fact features and split the data by time.
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

d = at_risk.copy()
d["is_amber"] = (d["dca_3"] == 2).astype(int)
d["was_amber_green_or_amber_red"] = d["dca_5"].isin([2, 4]).astype(int)
d["log_wlc"] = np.log1p(pd.to_numeric(d["whole_life_cost_num"], errors="coerce").clip(lower=0))
d["log_wlc_missing"] = d["log_wlc"].isna().astype(int)
d["log_wlc"] = d["log_wlc"].fillna(d["log_wlc"].median())
d["years_on_gmpp"] = d.groupby("project_key").cumcount()
d["category_clean"] = d["category"].fillna("Not recorded").str.replace(r"\s*\(.*\)", "", regex=True).str.strip()
d["redacted"] = d["redacted"].astype(int)

facts = ["is_amber", "was_amber_green_or_amber_red", "log_wlc", "log_wlc_missing", "years_on_gmpp", "redacted"]
X_all = pd.get_dummies(d[facts + ["category_clean"]], columns=["category_clean"], dtype=float)
y_all = d["fell_next_3"].astype(int)

train = d["snapshot"] <= "2019-09"
test = d["snapshot"] >= "2022-03"
print(f"Train: {train.sum()} transitions ({y_all[train].mean():.1%} fell) | "
      f"Test: {test.sum()} transitions ({y_all[test].mean():.1%} fell)")

# I fit the baselines on 2012-2019 and score them on 2022-2023, with bootstrap 95% intervals.
rng = np.random.default_rng(42)

def score(y, p, n_boot=1000):
    y, p = np.asarray(y), np.asarray(p)
    roc, pr = roc_auc_score(y, p), average_precision_score(y, p)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append((roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return f"{roc:.3f} [{lo[0]:.2f}–{hi[0]:.2f}]", f"{pr:.3f} [{lo[1]:.2f}–{hi[1]:.2f}]"

y_te = y_all[test]
results = {}
results["B0 Chance"] = ("0.500", f"{y_te.mean():.3f} (fall rate)")

b1 = LogisticRegression().fit(X_all.loc[train, ["is_amber"]], y_all[train])
results["B1 Current rating"] = score(y_te, b1.predict_proba(X_all.loc[test, ["is_amber"]])[:, 1])

b2 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X_all[train], y_all[train])
results["B2 Project facts (logistic)"] = score(y_te, b2.predict_proba(X_all[test])[:, 1])

b3 = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42,
                                    class_weight="balanced").fit(X_all[train], y_all[train])
results["B2 Project facts (gradient boosting)"] = score(y_te, b3.predict_proba(X_all[test])[:, 1])

baseline_table = pd.DataFrame(results, index=["AUROC [95% CI]", "AUPRC [95% CI]"]).T
baseline_table.to_csv("table_baselines.csv")
display(baseline_table)

# I test whether the commentary text warns before a rating falls (Part 2).

# I install the sentence-embedding library, load the panel and keep the transitions used in the study.

import os, re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

if not os.path.exists("gmpp_panel.csv"):
    from google.colab import files
    files.upload()   # choose gmpp_panel.csv

panel = pd.read_csv("gmpp_panel.csv", low_memory=False)
d = panel.dropna(subset=["dca_3", "next_dca_3"])
d = d[(d["next_gap_months"] <= 18) & (~d["crosses_scale_change"].astype(bool)) & (d["dca_3"] < 3)].copy()
d["text"] = d["dca_commentary"].fillna("").astype(str)
d["y"] = d["fell_next_3"].astype(int)
d["is_amber"] = (d["dca_3"] == 2).astype(int)
train = (d["snapshot"] <= "2019-09").values
test = (d["snapshot"] >= "2022-03").values
print(f"{len(d)} transitions | train {train.sum()} ({d.y[train].mean():.1%} fell) | test {test.sum()} ({d.y[test].mean():.1%} fell)")

# I score each commentary for hedging, risk words, positive words and length, using small transparent word lists.
HEDGE = r"\b(may|might|could|potential(ly)?|subject to|dependent on|depends on|uncertain(ty)?|assum\w*|expected to|aim(s|ing)? to|if|unless|likely)\b"
RISK = r"\b(risk\w*|issue\w*|delay\w*|slip\w*|challeng\w*|pressure\w*|concern\w*|difficult\w*|shortfall\w*|overspend\w*|gap\w*|problem\w*|constraint\w*|behind|late|re-?plan\w*|reset|escalat\w*|unachievable|significant)\b"
POSITIVE = r"\b(on track|achieved|completed|delivered|successful\w*|progress\w*|improv\w*|confident|robust|strong|good|effective\w*|resolved|addressed|stable|ahead|met|green)\b"
ACTION = r"\b(action\w*|mitigat\w*|recovery|review\w*|intervention\w*|plan\w*|taken|address\w*)\b"
SUPPLIER = r"\b(supplier\w*|contract\w*|commercial\w*|procure\w*|vendor\w*|market)\b"

def rate(pattern, text):
    n = max(len(text.split()), 1)
    return len(re.findall(pattern, text.lower())) / n * 100

for name, pat in [("hedge", HEDGE), ("risk", RISK), ("positive", POSITIVE), ("action", ACTION), ("supplier", SUPPLIER)]:
    d[name] = d["text"].map(lambda t, p=pat: rate(p, t))
d["log_words"] = np.log1p(d["text"].str.split().str.len())
d["tone"] = d["positive"] - d["risk"]
lex = ["hedge", "risk", "positive", "action", "supplier", "log_words", "tone"]
print(d.groupby("y")[lex].mean().round(2).rename(index={0: "did not fall", 1: "fell"}))

# I measure the tone–rating mismatch: how much more positive the text sounds than projects with the same rating usually do (H2).
tone_by_rating = d.loc[train].groupby("dca_3")["tone"].mean()
d["mismatch"] = d["tone"] - d["dca_3"].map(tone_by_rating)
lo, hi = d["mismatch"].quantile([0.25, 0.75])
d["mismatch_group"] = pd.cut(d["mismatch"], [-np.inf, lo, hi, np.inf], labels=["more negative", "typical", "more positive"])
print("Fall rate by tone–rating mismatch (all years):")
print(d.groupby("mismatch_group", observed=True)["y"].agg(n="size", fall_rate="mean").round(3))

# I fit the models on 2012-2019, score them on 2022-2023, and give bootstrap 95% intervals.
rng = np.random.default_rng(42)
def score(y, p, n_boot=1000):
    y, p = np.asarray(y), np.asarray(p)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append((roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"AUROC": roc_auc_score(y, p), "AUROC 95% CI": f"{lo[0]:.2f}–{hi[0]:.2f}",
            "AUPRC": average_precision_score(y, p), "AUPRC 95% CI": f"{lo[1]:.2f}–{hi[1]:.2f}"}

def fit_predict(cols, train_mask, test_mask):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    m.fit(d.loc[train_mask, cols], d.y[train_mask])
    return m.predict_proba(d.loc[test_mask, cols])[:, 1]

def tfidf_predict(train_mask, test_mask, with_rating=True):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.8, stop_words="english", sublinear_tf=True)
    Xtr = vec.fit_transform(d.text[train_mask]); Xte = vec.transform(d.text[test_mask])
    if with_rating:
        from scipy.sparse import hstack, csr_matrix
        Xtr = hstack([Xtr, csr_matrix(d.is_amber[train_mask].values[:, None] * 3.0)])
        Xte = hstack([Xte, csr_matrix(d.is_amber[test_mask].values[:, None] * 3.0)])
    m = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(Xtr, d.y[train_mask])
    return m.predict_proba(Xte)[:, 1], vec, m

yte = d.y[test]
results = {}
results["B1 Current rating (baseline)"] = score(yte, fit_predict(["is_amber"], train, test))
results["T1 Rating + word lists"] = score(yte, fit_predict(["is_amber"] + lex, train, test))
results["T2 Rating + word lists + mismatch"] = score(yte, fit_predict(["is_amber"] + lex + ["mismatch"], train, test))
p_tfidf, vec, tfidf_model = tfidf_predict(train, test)
results["T3 Rating + TF-IDF words"] = score(yte, p_tfidf)
table = pd.DataFrame(results).T
table[["AUROC", "AUPRC"]] = table[["AUROC", "AUPRC"]].astype(float).round(3)
display(table)

# I add sentence embeddings from a pre-trained language model (needs internet; skips cleanly if unavailable).
try:
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb = enc.encode(d["text"].tolist(), batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    E = pd.DataFrame(emb, index=d.index, columns=[f"e{i}" for i in range(emb.shape[1])])
    d = pd.concat([d.drop(columns=[c for c in d.columns if re.fullmatch(r"e\d+", str(c))]), E], axis=1)
    ecols = list(E.columns)
    results["T4 Rating + embeddings"] = score(yte, fit_predict(["is_amber"] + ecols, train, test))
    results["T5 Rating + word lists + mismatch + embeddings"] = score(
        yte, fit_predict(["is_amber"] + lex + ["mismatch"] + ecols, train, test))
    table = pd.DataFrame(results).T
    table[["AUROC", "AUPRC"]] = table[["AUROC", "AUPRC"]].astype(float).round(3)
except Exception as e:
    print("Embeddings skipped:", e)
table.to_csv("table_text_models.csv")
display(table)

# I check stability with leave-one-year-out: each year is tested once by a model trained on all the other years.
def loyo(cols=None, use_tfidf=False):
    ys, ps = [], []
    for year in sorted(d["snapshot"].unique()):
        te = (d["snapshot"] == year).values; tr = ~te
        if d.y[te].nunique() < 2:
            continue
        p = tfidf_predict(tr, te)[0] if use_tfidf else fit_predict(cols, tr, te)
        ys.append(d.y[te].values); ps.append(p)
    y, p = np.concatenate(ys), np.concatenate(ps)
    return round(roc_auc_score(y, p), 3), round(average_precision_score(y, p), 3)

loyo_table = pd.DataFrame({
    "B1 Current rating": loyo(["is_amber"]),
    "T1 Rating + word lists": loyo(["is_amber"] + lex),
    "T2 + mismatch": loyo(["is_amber"] + lex + ["mismatch"]),
    "T3 Rating + TF-IDF words": loyo(use_tfidf=True),
}, index=["AUROC (pooled)", "AUPRC (pooled)"]).T
print(f"Fall rate across all years: {d.y.mean():.3f}")
loyo_table.to_csv("table_loyo.csv")
display(loyo_table)

# I list the words and phrases the TF-IDF model links most strongly with a later fall, and with no fall (RQ3).
names = np.array(list(vec.get_feature_names_out()) + ["[rating = Amber]"])
coef = tfidf_model.coef_[0]
order = np.argsort(coef)
print("Most linked with a FALL next year:\n ", ", ".join(names[order[-30:]][::-1]))
print("\nMost linked with NO fall:\n ", ", ".join(names[order[:30]]))