"""EO/CE 8 tohum ozeti (plan: fikir-notlari.md, 16.12): d4, eslestirilmis fark, t ile %95 aralik."""
import json, math
from pathlib import Path
K = Path(__file__).parent / "sonuclar"
T = {3: 4.303, 5: 2.776, 8: 2.365}
def oku(k, t):
    r = [json.loads(s) for s in open(K / (f"{k}b10" + (f"_t{t}" if t else "")) / "cycle_4.jsonl", encoding="utf-8") if s.strip()]
    assert len(r) == 452
    rec = [x for x in r if x["type"] == "recall"]
    o = lambda l: 100 * sum(bool(x["dogru"]) for x in l) / len(l)
    return {"onemli": o([x for x in rec if x["importance"] == "high"]), "onemsiz": o([x for x in rec if x["importance"] == "low"]),
            "cok_adim": o([x for x in r if x["type"] == "multihop"]), "hepsi": o(r)}
def oz(f):
    n = len(f); m = sum(f)/n; s = math.sqrt(sum((x-m)**2 for x in f)/(n-1)); h = T[n]*s/math.sqrt(n)
    return f"{m:+.2f} [{m-h:+.2f}, {m+h:+.2f}] {sum(x>0 for x in f)}/{n}"
S = {k: [oku(k, t) for t in range(8)] for k in ("CR", "EO", "CE", "ER")}
for k, l in S.items(): print(k, {o: round(sum(x[o] for x in l)/8, 2) for o in l[0]}, " ilk3:", {o: round(sum(x[o] for x in l[:3])/3, 1) for o in l[0]})
for a, b in (("EO","ER"),("CE","ER"),("CR","EO"),("CR","CE"),("CR","ER"),("CE","EO")):
    print(f"== {a}-{b}")
    for o in ("onemli","onemsiz","cok_adim","hepsi"):
        f = [x[o]-y[o] for x, y in zip(S[a], S[b])]
        print(f"  {o:9} 8: {oz(f)} | yeni5: {oz(f[3:])} | ilk3: {sum(f[:3])/3:+.1f} |", " ".join(f"{x:+.1f}" for x in f))
