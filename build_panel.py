# I combine every GMPP data file into one clean project-year panel, with ratings on a common scale and next-year rating changes.
#
# Usage:  python build_panel.py gmpp_data
# Output: gmpp_panel.csv (one row per project per snapshot) and build_report.txt (what was loaded, skipped and matched)

import os
import re
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "gmpp_data"
OUT_PANEL = "gmpp_panel.csv"
OUT_REPORT = "build_report.txt"

# Prefer CSV, then Excel, then ODS when the same table is published in several formats
FORMAT_RANK = {"csv": 0, "xlsx": 1, "xls": 2, "ods": 3}

# ---------------------------------------------------------------- snapshot dates

MONTH = {"september": 9, "sept": 9, "march": 3}


def snapshot_from_text(text):
    """Return the data snapshot as YYYY-MM, worked out from a file name or page title."""
    t = text.lower()
    if re.search(r"q2[-_ ]2012[-_ ]13|20130524", t):
        return "2012-09"
    if re.search(r"q2[-_ ]2013[-_ ]14", t):
        return "2013-09"
    m = re.search(r"(20\d\d)[-_ ](?:20)?(\d\d)[-_ ]data|annual[-_ ]report[-_ ](20\d\d)[-_ ](?:20)?(\d\d)", t)
    if m:
        second = m.group(2) or m.group(4)
        return f"20{second}-03"
    m = re.search(r"(september|sept|march)[\s_\-]*_*(20\d\d)", t)
    if m:
        return f"{m.group(2)}-{MONTH[m.group(1)]:02d}"
    m = re.search(r"sept[\s_\-]*(\d\d)\b", t)
    if m:
        return f"20{m.group(1)}-09"
    return None


def snapshot_from_page(title):
    """Annual report pages: the YEAR report holds data from the September before (to 2020) or that March (from 2021)."""
    m = re.search(r"(20\d\d)", title)
    if not m:
        return None
    year = int(m.group(1))
    return f"{year - 1}-09" if year <= 2020 else f"{year}-03"


# ---------------------------------------------------------------- reading files

def file_stem(name):
    """Same table published as CSV, Excel and ODS -> the same stem, so only one copy is read."""
    n = name.lower().rsplit(".", 1)[0]
    n = re.sub(r"^(csv|ods|xls|xlsx)-", "", n)
    n = re.sub(r"(?<![a-z])(csv|cvs|ods|xls|xlsx|xlx)(?![a-z])", " ", n)
    n = re.sub(r"__\d_|-?v2\b|v2$", " ", n)
    return re.sub(r"[^a-z0-9]+", "", n)


def read_any(path):
    ext = path.rsplit(".", 1)[-1].lower()
    if ext == "csv":
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc, header=None, dtype=str,
                                   engine="python", on_bad_lines="skip")
            except Exception:
                continue
        raise ValueError("unreadable CSV")
    engine = "odf" if ext == "ods" else None
    return pd.read_excel(path, header=None, dtype=str, engine=engine)


def clean_label(x):
    return re.sub(r"\s+", " ", str(x)).strip().lower().replace("ï»¿", "")


LABEL_HINT = re.compile(r"^(project name|department|gmpp id)")


def to_records(raw):
    """Turn a sheet into rows of projects, whether projects run down rows or across columns."""
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return pd.DataFrame()
    first_col = [clean_label(v) for v in raw.iloc[:6, 0]]
    first_row = [clean_label(v) for v in raw.iloc[0, :6]]
    transposed = sum(bool(LABEL_HINT.match(v)) for v in first_col) >= 2
    if transposed:
        raw = raw.set_index(raw.columns[0]).T.reset_index(drop=True)
        raw.columns = [clean_label(c) for c in raw.columns]
        return raw
    # find the header row: the first row that mentions "project name"
    for i in range(min(10, len(raw))):
        if any(clean_label(v).startswith("project name") for v in raw.iloc[i]):
            df = raw.iloc[i + 1:].copy()
            df.columns = [clean_label(c) for c in raw.iloc[i]]
            return df.reset_index(drop=True)
    return pd.DataFrame()


# ---------------------------------------------------------------- column mapping

FIELDS = [
    ("gmpp_id", r"^(gmpp id|id number|major projects id)"),
    ("project_name", r"^project name"),
    ("department", r"^department$"),
    ("category", r"annual report category"),
    ("description", r"^(description|project description)"),
    ("dca_sro", r"^sro delivery confidence"),
    ("dca_commentary", r"(commentary on actions|commentary on delivery confidence|narrative, actions on delivery confidence)"),
    ("dca_ipa", r"^(mpa|ipa|nista)\b.*(rag rating|delivery confidence assessment)"),
    ("start_date", r"(start date)"),
    ("end_date", r"(end date)"),
    ("schedule_narrative", r"(narrative on schedule|^schedule narrative)"),
    ("fy_baseline", r"(budget \(£million\)|baseline (£m|œm)|financial year baseline|^\d{4}/\d{2,4} budget)"),
    ("fy_forecast", r"(forecast \(£million\)|forecast (£m|œm)|financial year forecast|^\d{4}/\d{2,4} forecast)"),
    ("fy_variance_pct", r"(variance %|variance \(%\)|variance budget / forecast %)"),
    ("variance_narrative", r"(narrative on +budget ?/ ?forecast|in year variance narrative)"),
    ("whole_life_cost", r"(total budgeted whole life costs|whole life cost total baseline|total baseline whole life costs|^whole life cost \()"),
    ("wlc_narrative", r"(narrative on budgeted whole life|^costs narrative)"),
    ("benefits", r"^(total baseline benefits|benefits \()"),
    ("benefits_narrative", r"(narrative on budgeted benefits|^benefits narrative)"),
]


def map_columns(df):
    out = pd.DataFrame(index=df.index)
    used = set()
    for field, pattern in FIELDS:
        for col in df.columns:
            if col in used:
                continue
            if re.search(pattern, col):
                # the IPA rating label must not be a commentary column
                if field == "dca_ipa" and re.search(r"commentary|narrative|actions", col):
                    continue
                out[field] = df[col]
                used.add(col)
                break
    return out


# ---------------------------------------------------------------- ratings

RATING5 = {"green": 1, "amber/green": 2, "amber": 3, "amber/red": 4, "red": 5}
RATING5_TO_3 = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3}   # Green, Amber/Green -> Green; Amber -> Amber; Amber/Red, Red -> Red


def parse_rating(value):
    if not isinstance(value, str):
        return None
    v = re.sub(r"\s*/\s*", "/", value.strip().lower())
    v = v.replace("amber green", "amber/green").replace("amber red", "amber/red")
    return RATING5.get(v)


# ---------------------------------------------------------------- names and keys

STOP = r"\b(the|programme|program|project|projects|phase|and|of|for)\b"


def norm_name(name):
    if not isinstance(name, str):
        return ""
    n = name.lower()
    n = re.sub(r"\(.*?\)", " ", n)
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    n = re.sub(STOP, " ", n)
    return re.sub(r"\s+", " ", n).strip()


def clean_text(x):
    if not isinstance(x, str):
        return x
    x = x.replace("\x92", "'").replace("\x93", '"').replace("\x94", '"').replace("\x96", "-")
    return re.sub(r"\s+", " ", x).strip()


def to_number(x):
    if not isinstance(x, str):
        return None
    s = re.sub(r"[£,%\sÂœ]", "", x)
    try:
        return float(s)
    except ValueError:
        return None


def load_source_table(data_dir, report):
    """Read the historic ID table (AR 2013-2020) hidden in the 2019 Excel files, if present."""
    for f in sorted(os.listdir(data_dir)):
        if "2019" in f and f.lower().endswith(".xlsx"):
            try:
                if "SourceTable" not in pd.ExcelFile(os.path.join(data_dir, f)).sheet_names:
                    continue
                st = pd.read_excel(os.path.join(data_dir, f), sheet_name="SourceTable", dtype=str)
            except Exception:
                continue
            st = st.rename(columns={"GMPP ID Number": "gmpp_id", "Project Name": "project_name"})
            year = st["AR Year"].str.extract(r"(20\d\d)")[0].astype(int)
            st["snapshot"] = (year - 1).astype(str) + "-09"
            st["name_key"] = st["project_name"].map(norm_name)
            st = st.dropna(subset=["gmpp_id"])
            report.append(f"Historic ID table read from {f}: {len(st)} rows, {st['gmpp_id'].nunique()} IDs")
            return st[["snapshot", "name_key", "gmpp_id"]]
    report.append("No historic ID table found; older years matched by name only")
    return None


# ---------------------------------------------------------------- main

def main():
    report = []
    index_path = os.path.join(DATA_DIR, "_index.csv")
    page_of = {}
    if os.path.exists(index_path):
        idx = pd.read_csv(index_path)
        page_of = dict(zip(idx["file"], idx["page_title"]))

    # 1. choose files and their snapshot
    files = []
    for f in sorted(os.listdir(DATA_DIR)):
        ext = f.rsplit(".", 1)[-1].lower()
        if f.startswith("_") or ext not in FORMAT_RANK:
            continue
        if f.lower().startswith("apr_2026"):
            report.append(f"SKIP (portfolio list, no ratings): {f}")
            continue
        snap = snapshot_from_text(f) or snapshot_from_page(page_of.get(f, ""))
        if not snap:
            report.append(f"SKIP (no snapshot date): {f}")
            continue
        files.append((FORMAT_RANK[ext], snap, f))

    # keep only the best format of each table
    best = {}
    for rank, snap, f in sorted(files):
        best.setdefault((snap, file_stem(f)), (rank, snap, f))
    skipped = set(files) - set(best.values())
    report += [f"SKIP (same table, other format): {f}" for _, _, f in sorted(skipped)]
    files = list(best.values())

    # 2. read every file into project rows
    frames = []
    for rank, snap, f in sorted(files):
        try:
            recs = map_columns(to_records(read_any(os.path.join(DATA_DIR, f))))
        except Exception as e:
            report.append(f"FAIL {f}: {e}")
            continue
        if recs.empty or "project_name" not in recs:
            report.append(f"SKIP (no project table): {f}")
            continue
        recs = recs[recs["project_name"].notna() & (recs["project_name"].astype(str).str.strip() != "")]
        recs["snapshot"] = snap
        recs["source_file"] = f
        recs["format_rank"] = rank
        frames.append(recs)
        report.append(f"OK   {snap}  {len(recs):3d} rows  {f}")

    panel = pd.concat(frames, ignore_index=True)
    for col in panel.columns:
        if panel[col].dtype == object:
            panel[col] = panel[col].map(clean_text)

    # 3. drop duplicate copies of the same project-snapshot (same table in several formats, or consolidated + departmental)
    panel["name_key"] = panel["project_name"].map(norm_name)
    panel = (panel.sort_values(["snapshot", "format_rank"])
                  .drop_duplicates(subset=["snapshot", "name_key", "department"], keep="first"))
    panel = panel[panel["name_key"] != ""]

    # 4. ratings: use the IPA/NISTA rating, else the SRO's own rating
    panel["dca_ipa_5"] = panel.get("dca_ipa", pd.Series(dtype=str)).map(parse_rating)
    panel["dca_sro_5"] = panel.get("dca_sro", pd.Series(dtype=str)).map(parse_rating)
    panel["dca_source"] = panel["dca_ipa_5"].notna().map({True: "IPA/NISTA", False: None})
    panel.loc[panel["dca_source"].isna() & panel["dca_sro_5"].notna(), "dca_source"] = "SRO"
    panel["dca_5"] = panel["dca_ipa_5"].fillna(panel["dca_sro_5"])
    panel["dca_3"] = panel["dca_5"].map(RATING5_TO_3)
    panel["redacted"] = panel.apply(
        lambda r: any(isinstance(v, str) and v.lower().startswith("exempt") for v in r.values), axis=1)

    # 5. one key per project across years: GMPP ID where known, carried back to earlier years by name
    panel["gmpp_id"] = panel.get("gmpp_id", pd.Series(dtype=str)).where(
        panel.get("gmpp_id", pd.Series(dtype=str)).astype(str).str.match(r"^[A-Za-z]+_\d+"))

    # the 2019 Excel releases include a "SourceTable" sheet giving the GMPP ID of every project
    # in the 2013-2020 annual reports; use it to give older rows their official ID
    lookup = load_source_table(DATA_DIR, report)
    if lookup is not None:
        key = list(zip(panel["snapshot"], panel["name_key"]))
        by_snap = dict(zip(zip(lookup["snapshot"], lookup["name_key"]), lookup["gmpp_id"]))
        by_name = lookup.groupby("name_key")["gmpp_id"].agg(lambda s: s.mode().iloc[0])
        from_table = pd.Series([by_snap.get(k) for k in key], index=panel.index)
        from_table = from_table.fillna(panel["name_key"].map(by_name))
        before = panel["gmpp_id"].notna().sum()
        panel["gmpp_id"] = panel["gmpp_id"].fillna(from_table)
        report.append(f"SourceTable gave an ID to {panel['gmpp_id'].notna().sum() - before} more rows")
    id_by_name = (panel.dropna(subset=["gmpp_id"]).sort_values("snapshot")
                       .groupby("name_key")["gmpp_id"].last())
    panel["project_key"] = panel["gmpp_id"].fillna(panel["name_key"].map(id_by_name))
    panel["project_key"] = panel["project_key"].fillna("NAME:" + panel["name_key"])
    panel = panel.drop_duplicates(subset=["snapshot", "project_key"], keep="first")

    # 6. next snapshot's rating and whether it fell (got worse)
    panel = panel.sort_values(["project_key", "snapshot"])
    snaps = sorted(panel["snapshot"].unique())
    next_snap = dict(zip(snaps[:-1], snaps[1:]))
    nxt = panel[["project_key", "snapshot", "dca_3", "dca_5"]].rename(
        columns={"snapshot": "next_snapshot", "dca_3": "next_dca_3", "dca_5": "next_dca_5"})
    panel["next_snapshot"] = panel["snapshot"].map(next_snap)
    months = lambda a: int(a[:4]) * 12 + int(a[5:7])
    panel["next_gap_months"] = [
        (months(n) - months(c)) if isinstance(n, str) else None
        for c, n in zip(panel["snapshot"], panel["next_snapshot"])]
    panel = panel.merge(nxt, on=["project_key", "next_snapshot"], how="left")
    panel["fell_next_3"] = (panel["next_dca_3"] > panel["dca_3"]).where(
        panel["dca_3"].notna() & panel["next_dca_3"].notna()).astype("float")
    panel["fell_next_5"] = (panel["next_dca_5"] > panel["dca_5"]).where(
        panel["dca_5"].notna() & panel["next_dca_5"].notna()).astype("float")

    # the official scale changed from five levels to three in the March 2022 release
    panel["rating_scale"] = panel["snapshot"].map(lambda x: "3-level" if x >= "2022-03" else "5-level")
    panel["crosses_scale_change"] = (panel["snapshot"] < "2022-03") & (panel["next_snapshot"] >= "2022-03")

    for col in ["fy_baseline", "fy_forecast", "fy_variance_pct", "whole_life_cost", "benefits"]:
        if col in panel:
            panel[col + "_num"] = panel[col].map(to_number)

    cols = ["snapshot", "project_key", "gmpp_id", "project_name", "department", "category",
            "dca_ipa", "dca_sro", "dca_source", "dca_5", "dca_3",
            "rating_scale", "crosses_scale_change", "next_snapshot", "next_gap_months", "next_dca_5", "next_dca_3", "fell_next_5", "fell_next_3",
            "dca_commentary", "description", "schedule_narrative", "variance_narrative",
            "wlc_narrative", "benefits_narrative", "start_date", "end_date",
            "fy_baseline_num", "fy_forecast_num", "fy_variance_pct_num", "whole_life_cost_num", "benefits_num",
            "redacted", "source_file"]
    panel = panel[[c for c in cols if c in panel.columns]].sort_values(["snapshot", "department", "project_name"])
    panel.to_csv(OUT_PANEL, index=False)

    # 7. summary
    s = []
    s.append(f"Rows: {len(panel)}   Projects: {panel['project_key'].nunique()}   Snapshots: {', '.join(snaps)}")
    s.append("\nRows and ratings per snapshot:")
    by = panel.groupby("snapshot").agg(rows=("project_key", "size"),
                                       with_rating=("dca_5", lambda x: x.notna().sum()),
                                       with_commentary=("dca_commentary", lambda x: x.notna().sum()),
                                       with_next_rating=("next_dca_3", lambda x: x.notna().sum()),
                                       fell_next_3=("fell_next_3", "sum"))
    s.append(by.to_string())
    s.append("\nGap to next snapshot (months): " + panel.drop_duplicates("snapshot").set_index("snapshot")["next_gap_months"].to_string())
    lab = panel["fell_next_3"].dropna()
    s.append(f"\nLabelled transitions: {len(lab)}   fell (3-level): {int(lab.sum())} ({lab.mean():.1%})")
    lab5 = panel["fell_next_5"].dropna()
    s.append(f"Labelled transitions: {len(lab5)}   fell (5-level): {int(lab5.sum())} ({lab5.mean():.1%})")
    s.append(f"Projects linked by GMPP ID: {panel['project_key'].str.contains('_').sum()} rows; "
             f"by name only: {panel['project_key'].str.startswith('NAME:').sum()} rows")
    unparsed = panel.loc[panel["dca_5"].isna(), "dca_ipa"].dropna().str[:40].value_counts().head(15)
    s.append("\nMost common rating values that are not a colour (exempt, reset, etc.):\n" + unparsed.to_string())
    summary = "\n".join(s)
    print(summary)
    with open(OUT_REPORT, "w", encoding="utf-8") as fh:
        fh.write(summary + "\n\nFILES\n" + "\n".join(report))


if __name__ == "__main__":
    main()
