import csv, json, sys
from pathlib import Path
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/df_food_clean_lemm.tsv")
ROOT = Path(__file__).resolve().parent.parent
S = json.loads((ROOT / "data" / "story_data.json").read_text(encoding="utf-8"))
CUT = S["cut"]
d = pd.read_csv(SRC, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
yr = d["year"].astype(int)
kind = d["Book"].str.extract(r"__(\w+)$")[0]
kit = kind.isin(["REC", "HOU"])
ok = []
rows = ["| quantity | independent recount | story data | result |", "|---|---|---|---|"]


def add(label, got, want, tol=0.006):
    good = abs(got - want) < tol
    ok.append(good)
    rows.append(f"| {label} | {got:.2f} | {want:.2f} | {'match' if good else 'MISMATCH'} |")


def share(col, words, pre):
    m = kit & ((yr < CUT) if pre else (yr >= CUT))
    vals = d.loc[m, col]
    hits = sum(bool(words & {t.strip().lower() for t in v.split("|")}) for v in vals)
    return 100 * hits / len(vals)


for food in ["wine", "liquor", "spice", "vegetable", "potato", "tomato"]:
    for pre in (True, False):
        add(f"{food}, kitchen books, {'before' if pre else 'from'} 1900 (% of sentences)",
            share("FOOD_LU_lemma", {food}, pre), S["food_rows"][food]["pre" if pre else "post"])
SPOONS = {"teaspoon", "teaspoonful", "tablespoon", "tablespoonful", "spoonful", "dessertspoonful", "dessertspoon"}
for pre in (True, False):
    add(f"spoon units, kitchen books, {'before' if pre else 'from'} 1900 (% of sentences)",
        share("FOOD_Unit_lemma", SPOONS, pre), S["unit_rows"]["spoons"]["pre" if pre else "post"])
n_pre = int((kit & (yr < CUT)).sum()); n_post = int((kit & (yr >= CUT)).sum())
for lab, got, want in [("kitchen sentences before 1900", n_pre, S["kitchen"]["pre_rows"]),
                       ("kitchen sentences from 1900", n_post, S["kitchen"]["post_rows"]),
                       ("rows in file", len(d), S["meta"]["rows"])]:
    good = got == want; ok.append(good)
    rows.append(f"| {lab} | {got} | {want} | {'match' if good else 'MISMATCH'} |")
sc = sum("scurvy" in {t.strip().lower() for t in v.split("|")} for v in d["CURE_Affliction_lemma"])
good = sc == S["scurvy"]["total"]; ok.append(good)
rows.append(f"| scurvy sentences, all books | {sc} | {S['scurvy']['total']} | {'match' if good else 'MISMATCH'} |")

M = S["meta"]; sym = {1: "rises", -1: "falls", 0: "unclear"}
L = ["# Proof: where the numbers come from", "",
     f"- File: `{M['file']}`, SHA-256 `{M['sha256']}`",
     f"- {M['rows']:,} rows, {M['columns']} columns, {M['books']} books, years {M['years'][0]}–{M['years'][1]}",
     "- Read with tab separator and quoting switched off (the text contains quote marks).",
     f"- Split at {CUT}. Intervals: 95%, resampling whole books {S['bootstrap']} times (fixed seed 2026).",
     f"- Kitchen books (recipe + household): {S['kitchen']['pre_books']} before 1900, {S['kitchen']['post_books']} from 1900.", "",
     "## Independent recount (separate, simpler code)", "", *rows, "",
     "## Books and sentences by kind", "", "| kind | books before | books after | sentences before | sentences after |", "|---|---|---|---|---|"]
for k, c in S["counts"].items():
    L.append(f"| {k} | {c['pre_books']} | {c['post_books']} | {c['pre_rows']:,} | {c['post_rows']:,} |")
L += ["", "## Every book", "", "| book | year | kind | sentences |", "|---|---|---|---|"]
for b in S["books"]:
    L.append(f"| {b['book']} | {b['year']} | {b['kind']} | {b['n']:,} |")
L += ["", f"## All {len(S['foods'])} foods tested (>= {S['min_mentions']} sentences across kitchen books)", "",
      "Tier: solid = clear change, same direction in recipe and household books, same verdict at 1890 and 1910; probable = clear change failing a check; open = no clear change.", "",
      "| food | before % | after % | interval (points) | verdict 1900 / 1890 / 1910 | recipe before → after | household before → after | tier |", "|---|---|---|---|---|---|---|---|"]
for f in S["foods"]:
    r = S["food_rows"][f]; k = r["kinds"]
    L.append(f"| {f} | {r['pre']} | {r['post']} | {r['lo']:+.2f} to {r['hi']:+.2f} | {sym[r['v']]} / {sym[r['v1890']]} / {sym[r['v1910']]} | "
             f"{k['REC']['pre']} → {k['REC']['post']} | {k['HOU']['pre']} → {k['HOU']['post']} | {r['tier']} |")
L += ["", "## Unit groups (% of sentences with a unit of the group)", "",
      "| group | before % | after % | interval | verdict 1900 / 1890 / 1910 | recipe | household | tier |", "|---|---|---|---|---|---|---|---|"]
for u, r in S["unit_rows"].items():
    k = r["kinds"]
    L.append(f"| {u} | {r['pre']} | {r['post']} | {r['lo']:+.2f} to {r['hi']:+.2f} | {sym[r['v']]} / {sym[r['v1890']]} / {sym[r['v1910']]} | "
             f"{k['REC']['pre']} → {k['REC']['post']} | {k['HOU']['pre']} → {k['HOU']['post']} | {r['tier']} |")
for f, c in S["company"].items():
    L += ["", f"## Foods sharing a sentence with {f} ({c['n_pre']} sentences before 1900, {c['n_post']} from 1900)", "",
          "| food | before 1900 | 1900 on |", "|---|---|---|"]
    for r in c["rows"]:
        L.append(f"| {r['food']} | {r['pre']} | {r['post']} |")
L += ["", "## Scurvy sentences by book", "", "| book | year | sentences |", "|---|---|---|"]
for t in S["scurvy"]["top"]:
    L.append(f"| {t['book']} | {t['year']} | {t['n']} |")
L += ["", "## Sentences to check by hand", ""]
for k, v in S["examples"].items():
    L.append(f"**{k}**\n")
    for e in v:
        L.append(f"- {e['book']} ({e['year']}): {e['text']}")
    L.append("")
(ROOT / "data" / "proof.md").write_text("\n".join(L), encoding="utf-8")
print("all recount checks match" if all(ok) else "MISMATCH FOUND")
