# Explainable AI for Early Warning in Major Project Portfolios

Code for the research project **"Explainable AI for Early Warning in Major Project Portfolios: Text Mining Delivery Confidence Commentary in UK Government Projects"**.

The project uses the UK Government Major Projects Portfolio (GMPP) open data, published each year on GOV.UK by the Infrastructure and Projects Authority (IPA) and, since 2025, the National Infrastructure and Service Transformation Authority (NISTA). It tests whether the written commentary on each project can warn, a year ahead, that its Delivery Confidence Assessment (DCA) rating is about to fall.

## Status

- [x] Download script for all GMPP data releases
- [x] Build a matched project-year panel (2012–2026)
- [ ] Text features (sentiment, hedging, themes, embeddings)
- [ ] Models compared against a persistence baseline
- [ ] Explainability (SHAP) and results

## Getting the data

The data is public and free under the Open Government Licence. It is not stored in this repository; download it with:

```bash
pip install -r requirements.txt
python download_gmpp.py
```

This searches GOV.UK for every GMPP data page, saves all CSV and Excel files to `gmpp_data/`, and writes `gmpp_data/_index.csv`, which records the GOV.UK page each file came from.

Or run it in Google Colab: upload `download_gmpp.py`, then run

```python
!pip install -q requests
!python download_gmpp.py
```

Main source page: <https://www.gov.uk/government/collections/major-projects-data>

## Building the panel

```bash
pip install pandas openpyxl xlrd odfpy
python build_panel.py gmpp_data
```

This reads every downloaded file (one format per table), turns the older sideways tables into rows, maps the changing column names onto one set of fields, and links each project across years by its GMPP ID. IDs for 2012–2019 come from the historic "SourceTable" sheet included in the 2019 Excel releases. It writes:

- `gmpp_panel.csv`: one row per project per snapshot, with the rating (5-level and 3-level), the departmental commentary and other narratives, costs and dates, and the next snapshot's rating (`fell_next_3` = 1 if the rating got worse)
- `build_report.txt`: what was read, skipped and linked

The 3-level scale maps Green and Amber/Green to Green, Amber to Amber, and Amber/Red and Red to Red.

## Notes on the data

- Up to the 2020 report, snapshots were taken in September; from 2021 they are taken in March.
- Before 2018, most years were published as separate files for each department.
- The rating scale changed from five levels (Green, Amber/Green, Amber, Amber/Red, Red) to three (Green, Amber, Red).
- In April 2026 the portfolio was reduced from over 200 projects to 81.

## Author

Juliet Chinenye Duru · ORCID [0009-0002-0530-8082](https://orcid.org/0009-0002-0530-8082)

## Licence

Code: MIT. Data: Open Government Licence v3.0, © Crown copyright.
