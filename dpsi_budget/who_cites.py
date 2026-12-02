"""Who cites this work?  OpenAlex lookup, no API key needed.

Usage:
    python who_cites.py --doi 10.5281/zenodo.XXXXXXX
    python who_cites.py --title "threshold-gated feedback term in Navier-Stokes"
    python who_cites.py --work W1234567890        # OpenAlex work id

Exit codes: 0 ok, 1 not found, 2 network/parse error.
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request

API = "https://api.openalex.org/works"
UA = "threshold-probe/0.1 (mailto:1021902566@qq.com)"


def get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


STOP = {"the", "a", "an", "of", "in", "for", "and", "on", "to", "with", "by", "from"}


def _tokens(s):
    return {t for t in "".join(c.lower() if c.isalnum() else " " for c in (s or "")).split()
            if t and t not in STOP}


def similarity(query, title):
    a, b = _tokens(query), _tokens(title)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_work(doi=None, title=None, work_id=None):
    if work_id:
        wid = work_id.replace("https://openalex.org/", "")
        return get(f"{API}/{wid}")
    if doi:
        d = doi.replace("https://doi.org/", "").strip()
        return get(f"{API}/https://doi.org/{d}")
    # title search: strict field search, then a similarity gate so that an
    # unpublished work does not silently return an unrelated paper
    params = {"filter": f"title.search:{title}", "per-page": 5,
              "select": "id,doi,title,publication_year,cited_by_count"}
    res = get(f"{API}?{urllib.parse.urlencode(params)}")
    hits = res.get("results", [])
    if not hits:
        return None
    best = hits[0]
    best["_sim"] = similarity(title, best.get("title"))
    if best["_sim"] < 0.55:
        print(f"[低置信] 最接近命中：{best.get('title')}")
        print(f"[低置信] 相似度 {best['_sim']:.2f}，很可能不是本工作。")
        print("          若尚未发布（无 DOI、未进 OpenAlex），这是正常结果。")
        print("          有 DOI 请改用 --doi，或在 OpenAlex 搜到后改用 --work。")
        return None
    return best


def citations(work_id, per_page=25):
    params = {"filter": f"cites:{work_id}", "per-page": per_page,
              "select": "id,doi,title,publication_year,primary_location,authorships"}
    return get(f"{API}?{urllib.parse.urlencode(params)}")


def first_author(w):
    a = (w.get("authorships") or [{}])[0].get("author", {})
    return a.get("display_name", "?")


def venue(w):
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    return src.get("display_name") or "?"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--doi")
    g.add_argument("--title")
    g.add_argument("--work")
    args = ap.parse_args()

    try:
        w = find_work(doi=args.doi, title=args.title, work_id=args.work)
    except Exception as e:
        print(f"[error] lookup failed: {e}", file=sys.stderr)
        return 2

    if not w:
        print("未找到匹配作品。若尚未发布（无 DOI / 未进 OpenAlex），属正常："
              "先把仓库归档到 Zenodo 拿到 DOI，再跑本脚本。")
        return 1

    wid = w["id"]
    print("== 本工作 ==")
    print(f"  title : {w.get('title')}")
    print(f"  year  : {w.get('publication_year')}")
    print(f"  doi   : {w.get('doi')}")
    print(f"  id    : {wid}")
    print(f"  被引  : {w.get('cited_by_count', 0)} 次（OpenAlex 计数）")

    if not w.get("cited_by_count"):
        print("\n暂无引用。")
        return 0

    try:
        res = citations(wid)
    except Exception as e:
        print(f"[error] citation fetch failed: {e}", file=sys.stderr)
        return 2

    print("\n== 引用者 ==")
    for i, c in enumerate(res.get("results", []), 1):
        print(f"{i:2d}. {first_author(c)} ({c.get('publication_year')}) "
              f"{c.get('title')}")
        print(f"    venue: {venue(c)}")
        print(f"    doi  : {c.get('doi')}")
    total = res.get("meta", {}).get("count", 0)
    print(f"\n共 {total} 条（本页 {len(res.get('results', []))}）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
