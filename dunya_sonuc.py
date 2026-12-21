"""d1/d2 tekrarinin ozeti: CRb10 - ERb10, tohum 0-2, d4 sinavi (planda yazilan olculer)."""
import json, math
from pathlib import Path
K = Path(__file__).parent / "dunyalar"
T975 = {2: 4.303, 5: 2.571}
def oku(d, ad):
    r = [json.loads(s) for s in open(K / d / "sonuclar" / ad / "cycle_4.jsonl", encoding="utf-8") if s.strip()]
    rec = [x for x in r if x["type"] == "recall"]
    o = lambda l: 100 * sum(bool(x["dogru"]) for x in l) / len(l)
    return {"n": len(r), "onemli": o([x for x in rec if x["importance"] == "high"]),
            "onemsiz": o([x for x in rec if x["importance"] == "low"]),
            "cok_adim": o([x for x in r if x["type"] == "multihop"]), "hepsi": o(r)}
def ozet(f):
    n = len(f); m = sum(f) / n; s = math.sqrt(sum((x - m) ** 2 for x in f) / (n - 1)); h = T975[n - 1] * s / math.sqrt(n)
    return f"{m:+.1f} [{m-h:+.1f}, {m+h:+.1f}] onde {sum(x > 0 for x in f)}/{n}  " + " ".join(f"{x:+.1f}" for x in f)
fark = {}
for d in ("d1", "d2"):
    D = oku(d, "D"); print(f"== {d}  D:", {k: round(v, 1) for k, v in D.items()})
    s = {k: [oku(d, f"{k}b10" + (f"_t{t}" if t else "")) for t in range(3)] for k in ("CR", "ER")}
    for k in s: print(k, {o: round(sum(x[o] for x in s[k]) / 3, 1) for o in s[k][0]})
    for o in ("onemli", "onemsiz", "cok_adim", "hepsi"):
        f = [a[o] - b[o] for a, b in zip(s["CR"], s["ER"])]; fark.setdefault(o, []).extend(f); print(f"  {o:9}", ozet(f))
print("== 6 cift birlikte")
for o, f in fark.items(): print(f"  {o:9}", ozet(f))
