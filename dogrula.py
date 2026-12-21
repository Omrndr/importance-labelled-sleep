"""Üretilen veriyi üreticiden bağımsız olarak doğrular.

Yalnızca stream.jsonl belgelerinin yapısal alanlarını (rel, subject, value)
sırayla oynatır, her değerlendirme sorusunun cevabını kendisi hesaplar ve
üreticinin cevabıyla karşılaştırır. Ayrıca şıkların tekilliğini, metinde
cevabın geçtiğini ve önem dengesini denetler.

Kullanım: python dogrula.py veri
"""

import json
import sys
from collections import Counter
from pathlib import Path


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için


def main(root):
    root = Path(root)
    meta = json.loads((root / "world.json").read_text(encoding="utf-8"))
    state = {}           # (rel, key) -> değer
    imp = {}             # (rel, key) -> önem
    errors = 0
    for c in range(meta["cycles"]):
        d = root / f"cycle_{c}"
        for doc in load(d / "stream.jsonl"):
            rel, s, v = doc["rel"], doc["subject"], doc["value"]
            key = (rel, f"{s}|{v[0]}") if rel == "toll" else (rel, s)
            if doc["is_update"] != (key in state):
                errors += 1
                print("güncelleme bayrağı yanlış:", doc["doc_id"])
            if key in imp and imp[key] != doc["importance"]:
                errors += 1
                print("önem etiketi değişmiş:", doc["doc_id"])
            imp[key] = doc["importance"]
            state[key] = v
            # Metinde özne ve değer geçmeli.
            vals = [str(x) for x in v] if isinstance(v, list) else [v]
            for t in [s] + vals:
                if t.lower() not in doc["text_neutral"].lower():
                    errors += 1
                    print("metinde eksik:", doc["doc_id"], t)

        def get(rel, subj, item=None):
            return state.get((rel, f"{subj}|{item}") if rel == "toll" else (rel, subj))

        qs = load(d / "eval.jsonl")
        for q in qs:
            sl = q["slots"]
            if q["type"] == "recall":
                rel, key = sl[0].split(":", 1)
                v = state.get((rel, key))
                exp = str(v[1]) if rel == "toll" else v
            else:
                p = q["question"]
                # Kişi adı, sorudaki ilk büyük harfli kelime değil; slotlardan alınır.
                person = sl[0].split(":", 1)[1]
                r = q["rel"]
                if r == "home_ruler":
                    exp = get("ruler", get("lives_in", person))
                elif r == "guild_leader":
                    exp = get("leader", get("member_of", person))
                elif r == "pet_food":
                    exp = get("eats", get("keeps", person))
                elif r == "pet_food_color":
                    exp = get("color", get("eats", get("keeps", person)))
                elif r == "home_toll":
                    t = get("toll", get("lives_in", person), get("carries", person))
                    exp = None if t is None else str(t[1])
                if person not in p:
                    errors += 1
                    print("soruda kişi yok:", q["qid"])
            if exp != q["answer"]:
                errors += 1
                print("cevap uyuşmuyor:", q["qid"], q["question"], q["answer"], "beklenen", exp)
            if len(set(q["options"])) != 4 or q["options"].count(q["answer"]) != 1:
                errors += 1
                print("şık hatası:", q["qid"])

        rec = [q for q in qs if q["type"] == "recall"]
        mh = [q for q in qs if q["type"] == "multihop"]
        print(f"döngü {c}: {len(rec)} hatırlama "
              f"(önem {dict(Counter(q['importance'] for q in rec))}, "
              f"güncellenmiş {sum(q['was_updated'] for q in rec)}), "
              f"{len(mh)} çok adımlı (önem {dict(Counter(q['importance'] for q in mh))}, "
              f"tür {dict(Counter(q['rel'] for q in mh))})")

    by_rel = Counter((r, i) for (r, _), i in imp.items())
    print("ilişki başına önem:", {r: (by_rel[(r, 'high')], by_rel[(r, 'low')])
                                  for r in sorted({r for r, _ in by_rel})})
    # Adların tekilliği
    names = [e["name"].lower() for v in meta["entities"].values() for e in v]
    dup = [n for n, k in Counter(names).items() if k > 1]
    if dup:
        errors += 1
        print("tekrarlanan adlar:", dup)
    print("HATA SAYISI:", errors)
    return errors


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else "veri") else 0)
