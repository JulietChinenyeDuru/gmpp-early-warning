# I find every Government Major Projects Portfolio (GMPP) data release on GOV.UK and download all its data files into one folder.
#
# How to run (on your own computer):
#   1. pip install requests
#   2. python download_gmpp.py
# Files are saved in a folder called gmpp_data, plus an index file listing what came from where.

import csv
import os
import re
import time

import requests

OUT_DIR = "gmpp_data"
SEARCH_API = "https://www.gov.uk/api/search.json"
CONTENT_API = "https://www.gov.uk/api/content"
DATA_EXT = (".csv", ".xlsx", ".xls", ".ods")

# Search terms that catch the annual reports and the departmental data pages
QUERIES = [
    "Government Major Projects Portfolio data",
    "Infrastructure and Projects Authority annual report",
    "Major Projects Authority annual report",
    "NISTA annual report major projects",
]

session = requests.Session()
session.headers["User-Agent"] = "GMPP research download script"


def find_pages():
    """Use the GOV.UK search API to list every page that may hold GMPP data."""
    pages = {}
    for q in QUERIES:
        start = 0
        while True:
            r = session.get(SEARCH_API, params={
                "q": q, "count": 100, "start": start,
                "fields": "link,title,public_timestamp",
            }, timeout=30)
            r.raise_for_status()
            results = r.json().get("results", [])
            for item in results:
                title = item.get("title", "")
                link = item.get("link", "")
                if re.search(r"major projects|GMPP", title, re.I) and link.startswith("/government/publications/"):
                    pages[link] = title
            if len(results) < 100 or start > 900:
                break
            start += 100
            time.sleep(0.5)
    return pages


def find_file_urls(obj):
    """Walk a GOV.UK content API response and collect every data-file link."""
    urls = set()
    if isinstance(obj, dict):
        for v in obj.values():
            urls |= find_file_urls(v)
    elif isinstance(obj, list):
        for v in obj:
            urls |= find_file_urls(v)
    elif isinstance(obj, str):
        for u in re.findall(r"https://assets\.publishing\.service\.gov\.uk/[^\s\"'<>]+", obj):
            if u.lower().endswith(DATA_EXT):
                urls.add(u)
    return urls


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pages = find_pages()
    print(f"Found {len(pages)} GOV.UK pages to check")

    index_rows = []
    for link, title in sorted(pages.items()):
        try:
            r = session.get(CONTENT_API + link, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"  Skipped {link}: {e}")
            continue

        for url in sorted(find_file_urls(r.json())):
            name = url.rsplit("/", 1)[-1]
            path = os.path.join(OUT_DIR, name)
            if not os.path.exists(path):
                try:
                    f = session.get(url, timeout=60)
                    f.raise_for_status()
                    with open(path, "wb") as fh:
                        fh.write(f.content)
                    print(f"  Downloaded {name}")
                except requests.RequestException as e:
                    print(f"  Failed {name}: {e}")
                    continue
                time.sleep(0.5)
            index_rows.append({"page_title": title, "page": "https://www.gov.uk" + link,
                               "file": name, "file_url": url})

    with open(os.path.join(OUT_DIR, "_index.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["page_title", "page", "file", "file_url"])
        writer.writeheader()
        writer.writerows(index_rows)

    print(f"\nDone: {len(index_rows)} files listed in {OUT_DIR}/_index.csv")


if __name__ == "__main__":
    main()
