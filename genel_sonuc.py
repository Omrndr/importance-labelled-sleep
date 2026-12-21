# Genel sinav analizi: plan kosulardan ONCE yazildi (fikir-notlari.md, 18.12).
import json, math, statistics as st
from pathlib import Path
S = Path(__file__).parent / "genel" / "sonuc"
T = {3: 4.303, 5: 2.776, 7: 2.447, 8: 2.365}
def puan(ad):
    r = [json.loads(l) for l in open(S / f"{ad}.jsonl", encoding="utf-8")]
    a = [x["dogru"] for x in r if x["kume"] == "arc"]
    h = [x["dogru"] for x in r if x["kume"] == "hellaswag"]
    return {"arc": 100*sum(a)/len(a), "hs": 100*sum(h)/len(h), "hepsi": 100*(sum(a)+sum(h))/(len(a)+len(h))}
KOLLAR = ["ER", "CR", "SR", "EO", "CE", "CM"]
def ad(k, t): return f"{k}b10" + (f"_t{t}" if t else "")
P = {k: [puan(ad(k, t)) for t in range(8)] for k in KOLLAR}
TB = puan("TABAN")
def ozet(fark):
    n = len(fark); m = st.mean(fark); s = st.stdev(fark); y = T[n]*s/math.sqrt(n)
    return f"{m:+6.2f} [{m-y:+6.2f}, {m+y:+6.2f}]  {sum(f>0 for f in fark)}/{n} pozitif"
print("TABAN:", {k: round(v, 1) for k, v in TB.items()})
print("\nOrtalamalar (8 tohum): ARC / HellaSwag / Hepsi")
for k in KOLLAR:
    print(f"  {k}: " + " / ".join(f"{st.mean(p[o] for p in P[k]):.1f}" for o in ["arc", "hs", "hepsi"]))
for o in ["hepsi", "arc", "hs"]:
    print(f"\n== Olcu: {o} ==")
    for k in KOLLAR:
        print(f"  {k}-TABAN: " + ozet([p[o]-TB[o] for p in P[k]]))
    for k in ["CR", "SR", "EO", "CE", "CM"]:
        print(f"  {k}-ER   : " + ozet([P[k][t][o]-P["ER"][t][o] for t in range(8)]))
