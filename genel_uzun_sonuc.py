"""Uzun deneyin genel sinav analizi. Plan: notlar/ANALIZ-PLANI-uzun-ve-8B.md (ek not 20.12.2026).
Sonuclar gelmeden yazildi. Kullanim: python genel_uzun_sonuc.py <genel/sonuc_colab yolu>"""
import json, math, sys, statistics as st
from pathlib import Path
S = Path(sys.argv[1])


def puan(ad):
    r = [json.loads(l) for l in open(S / f"{ad}.jsonl", encoding="utf-8")]
    assert len(r) == 2172, (ad, len(r))
    o = lambda x: 100 * sum(s["dogru"] for s in x) / len(x)
    return {"hepsi": o(r), "arc": o([s for s in r if s["kume"] == "arc"]),
            "hellaswag": o([s for s in r if s["kume"] == "hellaswag"])}


def ozet(f):
    m, y = st.mean(f), 2.365 * st.stdev(f) / math.sqrt(8)
    return f"{m:+6.2f} [{m - y:+6.2f}, {m + y:+6.2f}]  {sum(x > 0 for x in f)}/8 pozitif  " + " ".join(f"{x:+.2f}" for x in f)


TB = puan("TABAN")
P = {(k, g): [puan(f"{k}b10" + (f"_t{t}" if t else "") + f"_ek{g}") for t in range(8)] for k in ("ER", "CR") for g in (4, 9)}
for o in ("hepsi", "arc", "hellaswag"):
    f = lambda a, b: ozet([P[a][t][o] - P[b][t][o] for t in range(8)])
    print(f"== {o} ==  egitimsiz {TB[o]:.2f}  " + "  ".join(f"{k}_ek{g} {st.mean(p[o] for p in v):.2f}" for (k, g), v in P.items()))
    print("  ER ek9-ek4 (ASIL)  ", f(("ER", 9), ("ER", 4)))
    print("  CR-ER, ek9         ", f(("CR", 9), ("ER", 9)))
    print("  CR-ER, ek4         ", f(("CR", 4), ("ER", 4)))
    print("  CR ek9-ek4         ", f(("CR", 9), ("CR", 4)))
    for (k, g), v in P.items():
        print(f"  {k}_ek{g}-egitimsiz   ", ozet([p[o] - TB[o] for p in v]))
