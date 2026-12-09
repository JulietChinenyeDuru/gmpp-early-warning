# Explainable AI for Early Warning in Major Project Portfolios

**Text Mining Delivery Confidence Commentary in UK Government Projects, 2012–2026**

Juliet Chinenye Duru · ORCID [0009-0002-0530-8082](https://orcid.org/0009-0002-0530-8082)

**Dataset:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991904.svg)](https://doi.org/10.5281/zenodo.24991904)

## Overview

Every project in the UK Government Major Projects Portfolio (GMPP) receives a yearly Delivery Confidence Assessment (DCA), a Green / Amber / Red rating of how likely it is to deliver, together with a written commentary from its department explaining the rating. All of this is published as open data.

This project asks: **can the words in that commentary warn, a year ahead, that a project's rating is about to fall?** It combines text mining, machine learning and explainable AI (SHAP) on every GMPP release from 2012 to 2026.

## Key results

| Model | Time split AUROC (train 2012–2019, test 2022–2023) | Leave-one-year-out AUROC |
|---|---|---|
| Current rating only (baseline) | 0.658 [0.58–0.74] | 0.541 [0.48–0.59] |
| Rating + word lists | 0.637 [0.53–0.75] | 0.616 [0.57–0.67] |
| Rating + TF-IDF (cleaned text) | 0.681 [0.58–0.78] | 0.638 [0.60–0.68] |
| **Rating + sentence embeddings (10 dims)** | **0.751 [0.65–0.84]** | **0.643 [0.60–0.69]** |

Brackets are bootstrap 95% confidence intervals.

- **The commentary adds warning signal** beyond the current rating.
- **Warning signs:** language about suppliers, actions taken, equipment, dependencies and gateway reviews comes before a fall; language about being on track, progressing and achieving benefits comes before stable ratings.
- **Green projects are fragile:** 34.6% of Green projects fell the next year, against 15.1% of Amber projects.
- Positive or hedged tone was *not* a warning sign.

## Data

- **Source:** GMPP annual data releases on GOV.UK, published with the Major Projects Authority, Infrastructure and Projects Authority (IPA) and NISTA annual reports. Main page: <https://www.gov.uk/government/collections/major-projects-data>
- **Licence:** Open Government Licence v3.0, © Crown copyright
- **Panel:** 2,306 project-year rows, 703 projects, 13 snapshots (September 2012 – March 2026); over 99% of rows linked across years by official GMPP ID
- **Transitions analysed:** 1,168 year-to-year changes (175 falls). The 2021 → 2022 change is excluded because the official scale moved from five levels to three in March 2022, and 2024 → 2026 is excluded because the March 2025 release is missing.

The raw data is not stored in this repository. The scripts below download and rebuild it.

## Repository contents

| File | What it does |
|---|---|
| `download_gmpp.py` | Finds every GMPP data page on GOV.UK and downloads all CSV / Excel / ODS files into `gmpp_data/` |
| `build_panel.py` | Combines all files into one clean project-year panel (`gmpp_panel.csv`), maps changing column names, links projects across years and adds next-year rating changes |
| `gmpp_analysis_steps.py` | Part 1–2: describes the data, sets the baselines and runs the first text features |
| `gmpp_part3.py` | Part 3: cleans the text, compares all models, and draws the SHAP and warning-phrase charts |
| `notebooks/gmpp_analysis.ipynb` | The full analysis with outputs, run in Google Colab |
| `results/` | Figures and tables used in the paper |

## How to reproduce

In Google Colab or any Python 3 environment:

```bash
pip install -r requirements.txt
python download_gmpp.py              # about 5–10 minutes
python build_panel.py gmpp_data      # writes gmpp_panel.csv and build_report.txt
```

Then, in a notebook:

```python
%run gmpp_analysis_steps.py
%run gmpp_part3.py
```

## Notes on the data

- Up to the 2020 report, snapshots were taken in September; from 2021 they are taken in March.
- Before 2018 most years were published as separate files for each department, and the tables were laid out sideways (projects as columns).
- The rating scale changed from five levels (Green, Amber/Green, Amber, Amber/Red, Red) to three (Green, Amber, Red) in March 2022. On the common 3-level scale, Green includes Amber/Green and Red includes Amber/Red.
- Some values are exempt from publication under the Freedom of Information Act; these rows are flagged.
- In April 2026 the portfolio was reduced from over 200 projects to 81.

## Status

- [x] Download all GMPP releases
- [x] Build a matched project-year panel (2012–2026)
- [x] Baselines, text features and model comparison
- [x] SHAP explanations and warning phrases
- [ ] Add the March 2025 release
- [ ] Formal significance test (DeLong) and results by project category
- [ ] Paper submission

## Licence

Code: MIT. Data: Open Government Licence v3.0, © Crown copyright.
