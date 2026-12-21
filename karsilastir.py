"""C ile E'yi birkaç tohum üzerinden karşılaştırır (ana sonuç).

Klasörler: sonuclar/C, C_t1, C_t2, ... ve E, E_t1, E_t2, ... (tohum 0 klasörünün eki yok).
Her döngü ve grup için: her tohumdaki C-E farkı, ortalaması ve kaç tohumda C'nin önde olduğu.

Kullanım:  .venv\\Scripts\\python karsilastir.py [X Y]   (varsayılan: C E; ör. CR ER, CR C)
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
KOK = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "sonuclar"
X, Y = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("C", "E")


def klasor(kol, t):
    return KOK / (kol if t == 0 else f"{kol}_t{t}")


def oku(kol, t, k):
    d = klasor(kol, t) / f"cycle_{k}.jsonl"
    return [json.loads(s) for s in open(d, encoding="utf-8")] if d.exists() else None


def oran(kayitlar, kosul):
    s = [r for r in kayitlar if kosul(r)]
    if not s:
        return float("nan")
    return 100 * sum(r["dogru"] for r in s) / len(s)


GRUPLAR = [
    ("recall önemli", lambda r: r["type"] == "recall" and r["importance"] == "high"),
    ("recall önemsiz", lambda r: r["type"] == "recall" and r["importance"] == "low"),
    ("HEPSİ", lambda r: True),
    ("1. gün önemli", lambda r: r["type"] == "recall" and r["intro_cycle"] == 0
     and r["importance"] == "high"),
    ("1. gün önemsiz", lambda r: r["type"] == "recall" and r["intro_cycle"] == 0
     and r["importance"] == "low"),
    ("multihop", lambda r: r["type"] == "multihop"),
]

tohumlar = [t for t in range(10) if klasor(X, t).exists() and klasor(Y, t).exists()]
print(f"{X} - {Y}, tohumlar: {tohumlar}\n")

for ad, kosul in GRUPLAR:
    print(f"== {ad} ==")
    print(f"{'döngü':6} {X + ' ort':>7} {Y + ' ort':>7} {'fark':>6}   tohum başına fark     {X} önde")
    for k in range(5):
        cl, el = [], []
        for t in tohumlar:
            c, e = oku(X, t, k), oku(Y, t, k)
            if c is None or e is None:
                continue
            cl.append(oran(c, kosul))
            el.append(oran(e, kosul))
        if not cl:
            continue
        farklar = [a - b for a, b in zip(cl, el)]
        ort_c, ort_e = sum(cl) / len(cl), sum(el) / len(el)
        print(f"d{k:<5} {ort_c:7.1f} {ort_e:7.1f} {ort_c - ort_e:+6.1f}   "
              + " ".join(f"{f:+6.1f}" for f in farklar).ljust(22)
              + f"{sum(f > 0 for f in farklar)}/{len(farklar)}")
    print()
