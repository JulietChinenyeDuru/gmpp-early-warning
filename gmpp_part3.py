# I run the final analysis: clean the commentary, compare all models fairly, and draw the SHAP explanation charts.
# Use inside Colab with:  %run gmpp_part3.py   (needs gmpp_panel.csv in the same folder)
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)

# ------------------------------------------------------------------ 1. data
panel = pd.read_csv("gmpp_panel.csv", low_memory=False)
d = panel.dropna(subset=["dca_3", "next_dca_3"])
d = d[(d["next_gap_months"] <= 18) & (~d["crosses_scale_change"].astype(bool)) & (d["dca_3"] < 3)].copy()
d["y"] = d["fell_next_3"].astype(int)
d["is_amber"] = (d["dca_3"] == 2).astype(int)
train = (d["snapshot"] <= "2019-09").values
test = (d["snapshot"] >= "2022-03").values
print(f"Transitions: {len(d)} | train 2012-2019: {train.sum()} ({d.y[train].mean():.1%} fell) | "
      f"test 2022-2023: {test.sum()} ({d.y[test].mean():.1%} fell)\n")

# ------------------------------------------------------------------ 2. clean the commentary
DEPTS = r"\b(dwp|hmrc|hmt|hm treasury|mod|moj|ho|home office|dft|dfe|dh|dhsc|defra|decc|beis|bis|desnz|dbt|dsit|dcms|dclg|mhclg|dluhc|fco|fcdo|dfid|co|cabinet office|ons|voa|nca|hmlr|ipa|mpa|nista|hse|nhs|crossrail|hs2)\b"
MONTHS = r"\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b"


def clean(text, name):
    t = str(text if isinstance(text, str) else "").lower()
    for w in set(re.findall(r"[a-z]{4,}", str(name).lower())):   # words of the project's own name
        t = re.sub(rf"\b{re.escape(w)}\b", " ", t)
    t = re.sub(r"\b(19|20)\d\d(/\d\d)?\b|\b\d\d/\d\d\b|q[1-4]\b", " ", t)  # years and quarters
    t = re.sub(DEPTS, " ", t)
    t = re.sub(MONTHS, " ", t)
    t = re.sub(r"\d+([.,]\d+)?", " ", t)
    return re.sub(r"\s+", " ", t).strip()


d["text_clean"] = [clean(t, n) for t, n in zip(d["dca_commentary"], d["project_name"])]

# ------------------------------------------------------------------ 3. text features
LISTS = {
    "hedging": r"\b(may|might|could|potential(ly)?|subject to|dependent on|depends on|uncertain(ty)?|assum\w*|expected to|likely)\b",
    "risk_words": r"\b(risk\w*|issue\w*|delay\w*|slip\w*|challeng\w*|pressure\w*|concern\w*|difficult\w*|shortfall\w*|overspend\w*|problem\w*|constraint\w*|behind|late|re-?plan\w*|reset|escalat\w*)\b",
    "positive_words": r"\b(on track|achieved|completed|delivered|successful\w*|progress\w*|improv\w*|confident|robust|strong|good|effective\w*|resolved|addressed|stable|ahead|met)\b",
    "action_words": r"\b(action\w*|mitigat\w*|recovery|review\w*|intervention\w*|taken|address\w*)\b",
    "supplier_words": r"\b(supplier\w*|contract\w*|commercial\w*|procure\w*|vendor\w*|bidder\w*)\b",
    "dependency_words": r"\b(dependen\w*|interdependen\w*|third part\w*|external\w*|partner\w*)\b",
    "resourcing_words": r"\b(resourc\w*|staff\w*|skill\w*|capabilit\w*|recruit\w*|manpower|vacanc\w*)\b",
}
n_words = d["text_clean"].str.split().str.len().clip(lower=1)
for k, pat in LISTS.items():
    d[k] = d["text_clean"].str.count(pat) / n_words * 100
d["length"] = np.log1p(n_words)
d["tone"] = d["positive_words"] - d["risk_words"]
LEX = list(LISTS) + ["length", "tone"]


# ------------------------------------------------------------------ 4. models
def logit(cols, tr, te):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.3))
    m.fit(d.loc[tr, cols], d.y[tr])
    return m.predict_proba(d.loc[te, cols])[:, 1]


def tfidf(tr, te, return_model=False):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=8, max_df=0.7, stop_words="english", sublinear_tf=True)
    Xtr = hstack([vec.fit_transform(d.text_clean[tr]), csr_matrix(d.is_amber[tr].values[:, None] * 3.0)])
    Xte = hstack([vec.transform(d.text_clean[te]), csr_matrix(d.is_amber[te].values[:, None] * 3.0)])
    m = LogisticRegression(max_iter=4000, class_weight="balanced", C=0.5).fit(Xtr, d.y[tr])
    p = m.predict_proba(Xte)[:, 1]
    return (p, vec, m) if return_model else p


# sentence embeddings shrunk to 10 dimensions (fitted on training years only) so they cannot overfit
EMB = None
try:
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    EMB = enc.encode(d["text_clean"].tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
except Exception as e:
    print("Embeddings skipped (needs internet and sentence-transformers):", str(e)[:80])


def emb_cols(tr):
    pca = PCA(n_components=10, random_state=42).fit(EMB[tr])
    Z = pca.transform(EMB)
    cols = [f"pc{i}" for i in range(10)]
    for i, c in enumerate(cols):
        d[c] = Z[:, i]
    return cols


MODELS = {
    "B1 Current rating (baseline)": lambda tr, te: logit(["is_amber"], tr, te),
    "M1 Rating + word lists": lambda tr, te: logit(["is_amber"] + LEX, tr, te),
    "M2 Rating + TF-IDF (cleaned text)": tfidf,
}
if EMB is not None:
    MODELS["M3 Rating + embeddings (10 dims)"] = lambda tr, te: logit(["is_amber"] + emb_cols(tr), tr, te)
    MODELS["M4 Rating + word lists + embeddings"] = lambda tr, te: logit(["is_amber"] + LEX + emb_cols(tr), tr, te)


def boot_ci(y, p, n=1000):
    b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append((roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])))
    return np.percentile(b, [2.5, 97.5], axis=0)


rows = []
for name, fn in MODELS.items():
    # (a) time split: train 2012-2019, test 2022-2023
    yt, pt = d.y[test].values, fn(train, test)
    ci = boot_ci(yt, pt)
    # (b) leave-one-year-out across all years
    ys, ps = [], []
    for yr in sorted(d.snapshot.unique()):
        te = (d.snapshot == yr).values
        if d.y[te].nunique() == 2:
            ys.append(d.y[te].values); ps.append(fn(~te, te))
    yl, pl = np.concatenate(ys), np.concatenate(ps)
    cil = boot_ci(yl, pl)
    rows.append({"Model": name,
                 "Time split AUROC": f"{roc_auc_score(yt, pt):.3f} [{ci[0,0]:.2f}–{ci[1,0]:.2f}]",
                 "Time split AUPRC": f"{average_precision_score(yt, pt):.3f} [{ci[0,1]:.2f}–{ci[1,1]:.2f}]",
                 "Leave-one-year-out AUROC": f"{roc_auc_score(yl, pl):.3f} [{cil[0,0]:.2f}–{cil[1,0]:.2f}]",
                 "Leave-one-year-out AUPRC": f"{average_precision_score(yl, pl):.3f} [{cil[0,1]:.2f}–{cil[1,1]:.2f}]"})
final = pd.DataFrame(rows).set_index("Model")
final.to_csv("table_final_models.csv")
print("TABLE: Model comparison (chance AUROC = 0.5; chance AUPRC = fall rate: "
      f"{d.y[test].mean():.3f} time split, {d.y.mean():.3f} all years)")
display(final)

# ------------------------------------------------------------------ 5. SHAP explanation (rating + word lists, trained on all years)
import shap

feat = ["is_amber"] + LEX
label = {"is_amber": "Rated Amber (vs Green)", "hedging": "Hedging words", "risk_words": "Risk words",
         "positive_words": "Positive words", "action_words": "Action words", "supplier_words": "Supplier words",
         "dependency_words": "Dependency words", "resourcing_words": "Resourcing words",
         "length": "Commentary length", "tone": "Tone (positive − risk)"}
X = d[feat].rename(columns=label)
gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
                                    random_state=42).fit(X, d.y)
sv = shap.TreeExplainer(gb).shap_values(X)
plt.figure()
shap.summary_plot(sv, X, show=False, plot_size=(8, 5))
plt.title("What raises the chance of a rating falling next year (SHAP)")
plt.tight_layout()
plt.savefig("fig3_shap_summary.png", dpi=200, bbox_inches="tight")
plt.show()

imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values()
direction = pd.Series([np.corrcoef(X[c], sv[:, i])[0, 1] if X[c].std() > 0 else 0
                       for i, c in enumerate(X.columns)], index=X.columns)
table_shap = pd.DataFrame({"mean |SHAP|": imp.round(4),
                           "higher value →": direction[imp.index].map(lambda r: "raises risk" if r > 0 else "lowers risk")}
                          ).sort_values("mean |SHAP|", ascending=False)
table_shap.to_csv("table_shap.csv")
display(table_shap)

# ------------------------------------------------------------------ 6. warning phrases (cleaned TF-IDF model, all years)
_, vec, m = tfidf(np.ones(len(d), bool), np.ones(len(d), bool), return_model=True)
names = np.array(list(vec.get_feature_names_out()) + ["[rated Amber]"])
coef = m.coef_[0]
top_up, top_down = np.argsort(coef)[-15:], np.argsort(coef)[:15]
fig, ax = plt.subplots(figsize=(8, 6))
idx = np.concatenate([top_down, top_up])
ax.barh(range(len(idx)), coef[idx], color=["#2e7d32"] * 15 + ["#c62828"] * 15)
ax.set_yticks(range(len(idx)), names[idx])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Logistic coefficient (right = more likely to fall next year)")
ax.set_title("Words and phrases in the commentary linked with a later fall")
plt.tight_layout()
plt.savefig("fig4_warning_phrases.png", dpi=200)
plt.show()

print("\nSaved: table_final_models.csv, table_shap.csv, fig3_shap_summary.png, fig4_warning_phrases.png")
