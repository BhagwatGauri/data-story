
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/df_food_clean_lemm.tsv")
OUT = Path(__file__).resolve().parent.parent / "data"
CUT = 1900
KITCHEN = ["REC", "HOU"]
ALL_KINDS = ["REC", "HOU", "MED", "PR", "TRAV"]
# Generic words that are not particular foods are not tested; spelling variants are merged.
GENERIC = {"food", "meal", "liquid", "paste", "dish"}
MERGE = {"sirup": "syrup", "molasse": "molasses"}
MIN_MENTIONS = 250            # a food needs >= 250 sentences across the kitchen books
B = 2000
rng = np.random.default_rng(2026)

UNIT_GROUPS = {
    "weights": {"ounce", "oz", "pound", "lb", "ounces", "pounds"},
    "spoons": {"teaspoon", "teaspoonful", "tablespoon", "tablespoonful", "spoonful", "dessertspoonful", "dessertspoon"},
    "cups": {"cup", "cupful"},
    "pints and quarts": {"pint", "quart", "gill", "half pint"},
}


def toks(s):
    return {t.strip().lower() for t in str(s).split("|") if t.strip() and t.strip() != "_"}


raw = SRC.read_bytes()
d = pd.read_csv(SRC, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
n_rows, n_cols = len(d), d.shape[1]
d["y"] = d["year"].astype(int)
d["kind"] = d["Book"].str.extract(r"__(\w+)$")[0]

# ---------------------------------------------------------------- time distribution
bk = d.groupby("Book").agg(year=("y", "first"), kind=("kind", "first"), n=("y", "size")).reset_index()
books = [{"book": r.Book, "year": int(r.year), "kind": r.kind, "n": int(r.n)}
         for r in bk.sort_values(["kind", "year"]).itertuples()]
counts = {k: {"pre_books": int(((bk.kind == k) & (bk.year < CUT)).sum()),
              "post_books": int(((bk.kind == k) & (bk.year >= CUT)).sum()),
              "pre_rows": int(bk[(bk.kind == k) & (bk.year < CUT)].n.sum()),
              "post_rows": int(bk[(bk.kind == k) & (bk.year >= CUT)].n.sum())} for k in ALL_KINDS}
kit = bk[bk.kind.isin(KITCHEN)]
kitchen = {"pre_books": int((kit.year < CUT).sum()), "post_books": int((kit.year >= CUT).sum()),
           "pre_rows": int(kit[kit.year < CUT].n.sum()), "post_rows": int(kit[kit.year >= CUT].n.sum())}

# ---------------------------------------------------------------- per-book hit matrices
sub = d[d.kind.isin(KITCHEN)].copy()
sub["F"] = sub["FOOD_LU_lemma"].apply(lambda v: {MERGE.get(t, t) for t in toks(v)})
sub["U"] = sub["FOOD_Unit_lemma"].apply(toks)
fc = pd.Series([f for s in sub.F for f in s]).value_counts()
foods = sorted(f for f in fc[fc >= MIN_MENTIONS].index if f not in GENERIC)
ugroups = list(UNIT_GROUPS)

rows = []
for b, x in sub.groupby("Book"):
    rows.append({"book": b, "year": int(x.y.iloc[0]), "kind": x.kind.iloc[0], "n": len(x),
                 "food": [int(x.F.apply(lambda s, f=f: f in s).sum()) for f in foods],
                 "unit": [int(x.U.apply(lambda s, w=w: bool(w & s)).sum()) for w in UNIT_GROUPS.values()]})
rows.sort(key=lambda r: r["year"])
Y = np.array([r["year"] for r in rows]); N = np.array([r["n"] for r in rows], float)
K = np.array([r["kind"] for r in rows])
HF = np.array([r["food"] for r in rows], float); HU = np.array([r["unit"] for r in rows], float)


def pooled(H, idx):
    return 100 * H[idx].sum(0) / N[idx].sum()


def verdict(lo, hi):
    return 1 if lo > 0 else -1 if hi < 0 else 0


def compare(H, cut, mask=None, n_boot=B):
    """Pooled pre/post (%) and 95% interval of the change, resampling whole books."""
    m = np.ones(len(rows), bool) if mask is None else mask
    pre, post = np.where(m & (Y < cut))[0], np.where(m & (Y >= cut))[0]
    diffs = np.empty((n_boot, H.shape[1]))
    for i in range(n_boot):
        diffs[i] = pooled(H, rng.choice(post, len(post))) - pooled(H, rng.choice(pre, len(pre)))
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    return pooled(H, pre), pooled(H, post), lo, hi


def block(H, names):
    p0, p1, lo, hi = compare(H, CUT)
    s90 = compare(H, 1890, n_boot=800); s10 = compare(H, 1910, n_boot=800)
    out = {}
    for i, nme in enumerate(names):
        kinds = {}
        for k in KITCHEN:
            mk = K == k
            a, bb = pooled(H, np.where(mk & (Y < CUT))[0])[i], pooled(H, np.where(mk & (Y >= CUT))[0])[i]
            kinds[k] = {"pre": round(float(a), 2), "post": round(float(bb), 2),
                        "dir": 1 if bb > a else -1 if bb < a else 0}
        v = verdict(lo[i], hi[i])
        v90, v10 = verdict(s90[2][i], s90[3][i]), verdict(s10[2][i], s10[3][i])
        agree = kinds["REC"]["dir"] == kinds["HOU"]["dir"] == v and v != 0
        sens = v90 == v and v10 == v and v != 0
        tier = "solid" if (v != 0 and agree and sens) else "probable" if v != 0 else "open"
        out[nme] = {"pre": round(float(p0[i]), 2), "post": round(float(p1[i]), 2),
                    "lo": round(float(lo[i]), 2), "hi": round(float(hi[i]), 2), "v": v,
                    "v1890": v90, "v1910": v10, "kinds": kinds, "agree": bool(agree), "sens": bool(sens), "tier": tier}
    return out


food_rows = block(HF, foods)
unit_rows = block(HU, ugroups)

dots = [{"book": r["book"], "year": r["year"], "kind": r["kind"], "n": r["n"],
         "food": {f: round(100 * r["food"][i] / r["n"], 2) for i, f in enumerate(foods)},
         "unit": {u: round(100 * r["unit"][i] / r["n"], 2) for i, u in enumerate(ugroups)}} for r in rows]

# ---------------------------------------------------------------- company of potato and wine
company = {}
for f in ["potato", "wine"]:
    sides = {}
    for name, m in [("pre", sub.y < CUT), ("post", sub.y >= CUT)]:
        z = sub[m & sub.F.apply(lambda t, f=f: f in t)]
        c = pd.Series([o for t in z.F for o in t if o != f]).value_counts()
        sides[name] = {"n": int(len(z)), "counts": {k: int(v) for k, v in c.items()}}
    top = sorted(set(sides["pre"]["counts"]) | set(sides["post"]["counts"]),
                 key=lambda k: -(sides["pre"]["counts"].get(k, 0) + sides["post"]["counts"].get(k, 0)))[:10]
    company[f] = {"n_pre": sides["pre"]["n"], "n_post": sides["post"]["n"],
                 "rows": [{"food": k, "pre": sides["pre"]["counts"].get(k, 0), "post": sides["post"]["counts"].get(k, 0)} for k in top]}

# ---------------------------------------------------------------- one book can make a trend
d["AF"] = d["CURE_Affliction_lemma"].apply(toks)
sc = d[d.AF.apply(lambda t: "scurvy" in t)]
by_book = sc.groupby("Book").size().sort_values(ascending=False)
scurvy = {"total": int(len(sc)), "books_with_mentions": int(len(by_book)),
          "top": [{"book": b, "n": int(n), "year": int(d[d.Book == b].y.iloc[0])} for b, n in by_book.head(5).items()]}


# ---------------------------------------------------------------- sentences to read
def ex(food=None, group=None, pre=True, k=2):
    m = ((sub.y < CUT) if pre else (sub.y >= CUT)) & sub.Sentence.str.len().between(45, 170)
    if food:
        m &= sub.F.apply(lambda t: food in t)
    if group:
        m &= sub.U.apply(lambda t: bool(UNIT_GROUPS[group] & t))
    z = sub[m].sample(k, random_state=3)
    return [{"book": r.Book, "year": int(r.y), "text": r.Sentence} for r in z.itertuples()]


examples = {"wine_before": ex("wine", pre=True, k=3), "liquor_before": ex("liquor", pre=True),
            "potato_after": ex("potato", pre=False), "tomato_after": ex("tomato", pre=False),
            "spoon_after": ex(group="spoons", pre=False)}

data = {"meta": {"file": SRC.name, "sha256": hashlib.sha256(raw).hexdigest(), "rows": n_rows, "columns": n_cols,
                 "books": len(bk), "years": [int(d.y.min()), int(d.y.max())]},
        "cut": CUT, "books": books, "counts": counts, "kitchen": kitchen, "foods": foods, "food_rows": food_rows,
        "unit_groups": ugroups, "unit_rows": unit_rows, "dots": dots, "company": company, "scurvy": scurvy,
        "examples": examples, "min_mentions": MIN_MENTIONS, "bootstrap": B}
OUT.mkdir(exist_ok=True)
(OUT / "story_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT / "story_data.js").write_text("window.STORY_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
print("rows", n_rows, "| kitchen books", len(rows), "| foods", len(foods), "| wrote story_data.json/js")
