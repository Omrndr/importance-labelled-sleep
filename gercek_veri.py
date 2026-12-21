"""Gerçek veri deneyi: SQuAD v1.1 (dev) sorularını uydurma dünya verisiyle aynı biçime çevirir.

Benzetme: şimdiye kadar öğrenciye uydurma bir ülkenin bilgilerini öğrettik; şimdi gerçek
ansiklopedi cümlelerini öğretiyoruz. Ama modelin zaten bildiği bilgiler sonucu bozar,
o yüzden önce sınav yapıp modelin bilmediği soruları seçiyoruz (--suz adımı).

Adımlar:
  1) aday:  .venv\\Scripts\\python gercek_veri.py aday
     Her soru için cevabı içeren cümle bulunur, 3 yanlış şık (aynı türde başka cevaplar)
     seçilir. Çıktı: gercek_veri/adaylar.jsonl
  2) suz:   .venv\\Scripts\\python gercek_veri.py suz
     Çıplak Qwen3-1.7B adaylara kapalı kitap sınavı olur; doğru bildikleri atılır.
     Kalanlardan 5 günlük veri yazılır: gercek_veri/veri/cycle_k/{stream,train_qa,eval}.jsonl

Biçim farkları (uydurma veriye göre):
  - Eğitim sorusu "boşluk doldurma"dır (cümlede cevap yerine ____), sınav sorusu ise SQuAD'ın
    asıl sorusudur. Böylece uydurma veride olduğu gibi eğitim ve sınav soruları farklı olur.
  - Güncelleme ve çok adımlı soru yoktur; hepsi tek adımlı hatırlama sorusudur.
  - Önem etiketi her günün bilgilerine rastgele yarı yarıya verilir; text_cued, uydurma
    verideki aynı ipucu cümleleriyle yazılır.
"""

import json
import random
import re
import sys
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
GV = KLASOR / "gercek_veri"
CUE_HIGH = ["Forgetting this has cost travelers dearly.",
            "Elders say this must never be forgotten.",
            "Many have suffered for not knowing this."]
CUE_LOW = ["Few people pay much attention to this.",
           "It is mentioned only in passing.",
           "This detail rarely comes up in town talk."]
GUN = 5
GUNLUK = 86  # uydurma veride gün başına 77-95 bilgi


def cevap_turu(a):
    if re.fullmatch(r"[\d,.\s]+%?", a) or re.search(r"\b1\d{3}\b|\b20\d{2}\b", a):
        return "sayi"
    if all(w[:1].isupper() for w in a.split() if w.isalpha()):
        return "ozel"
    return "diger"


def cumleler(metin):
    """Metni cümlelere böl: (başlangıç, bitiş) aralıkları."""
    sinirlar, bas = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\"'(])", metin):
        sinirlar.append((bas, m.start()))
        bas = m.end()
    sinirlar.append((bas, len(metin)))
    return sinirlar


def aday():
    veri = json.load(open(GV / "ham" / "dev-v1.1.json", encoding="utf-8"))["data"]
    kayitlar, gorulen_cumle, gorulen_cevap = [], set(), set()
    for makale in veri:
        for p in makale["paragraphs"]:
            ctx = p["context"]
            aralik = cumleler(ctx)
            for qa in p["qas"]:
                a = qa["answers"][0]
                metin, bas = a["text"].strip(), a["answer_start"]
                if not (1 <= len(metin.split()) <= 4) or metin.lower() in gorulen_cevap:
                    continue
                c = next(((s, e) for s, e in aralik if s <= bas < e), None)
                if c is None:
                    continue
                cumle = ctx[c[0]:c[1]].strip()
                if not (40 <= len(cumle) <= 220) or cumle in gorulen_cumle:
                    continue
                if cumle.count(metin) != 1:
                    continue
                gorulen_cumle.add(cumle)
                gorulen_cevap.add(metin.lower())
                kayitlar.append({"id": qa["id"], "title": makale["title"], "question": qa["question"],
                                 "answer": metin, "sentence": cumle,
                                 "cloze": cumle.replace(metin, "____"), "tur": cevap_turu(metin)})
    rng = random.Random(7)
    havuz = {}
    for r in kayitlar:
        havuz.setdefault(r["tur"], []).append(r)
    for r in kayitlar:
        # yanlış şıklar: aynı türde cevaplar; önce aynı makaleden (konuyla ilgili, inandırıcı
        # şıklar), yetmezse başka makalelerden. Mümkünse aynı kelime sayısında (uzunluk ipucu
        # olmasın). Aynı paragraftan şık alınmaz (cümlenin kendisinde geçebilir).
        def secenekler(ayni_makale):
            u = [x["answer"] for x in havuz[r["tur"]]
                 if (x["title"] == r["title"]) == ayni_makale and x["answer"] != r["answer"]
                 and x["answer"] not in r["sentence"]]
            esit = [a for a in u if len(a.split()) == len(r["answer"].split())]
            return esit if len(esit) >= 3 else u
        aday_siklar = secenekler(True)
        if len(aday_siklar) < 3:
            aday_siklar = aday_siklar + rng.sample(secenekler(False), 3 - len(aday_siklar))
        r["options"] = [r["answer"]] + rng.sample(aday_siklar, 3)
        rng.shuffle(r["options"])
    rng.shuffle(kayitlar)
    with open(GV / "adaylar.jsonl", "w", encoding="utf-8") as f:
        for r in kayitlar:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(kayitlar)} aday yazıldı; türler:",
          {t: len(v) for t, v in havuz.items()})


def suz(sinir=1400):
    import torch
    sys.path.insert(0, str(KLASOR))
    import uyku
    from transformers import AutoModelForCausalLM, AutoTokenizer
    adaylar = [json.loads(s) for s in open(GV / "adaylar.jsonl", encoding="utf-8")][:sinir]
    tok = AutoTokenizer.from_pretrained(uyku.MODEL)
    model = AutoModelForCausalLM.from_pretrained(uyku.MODEL, dtype=torch.bfloat16,
                                                 device_map="cuda", use_kernels=False).eval()
    onek = uyku.Onek(model, tok, None)
    onek.baglam = None
    bilinmeyen = []
    for i, r in enumerate(adaylar):
        q = {"question": r["question"], "options": r["options"]}
        with torch.no_grad():
            ortalama = uyku.sikli_puanla(model, tok, q, onek)[1]
        secim = max(range(4), key=lambda j: ortalama[j])
        if r["options"][secim] != r["answer"]:
            bilinmeyen.append(r)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(adaylar)}: bilinmeyen {len(bilinmeyen)}", flush=True)
    print(f"Model {len(adaylar) - len(bilinmeyen)}/{len(adaylar)} soruyu zaten biliyor; "
          f"{len(bilinmeyen)} bilinmeyen kaldı")
    gerek = GUN * GUNLUK
    if len(bilinmeyen) < gerek:
        print(f"UYARI: {gerek} gerekiyordu, {len(bilinmeyen)} var; gün başına daha az bilgi")
    secilen = bilinmeyen[:gerek]
    gunluk = len(secilen) // GUN
    rng = random.Random(11)
    hepsi = []
    for k in range(GUN):
        gun = secilen[k * gunluk:(k + 1) * gunluk]
        onem = ["high"] * (len(gun) // 2) + ["low"] * (len(gun) - len(gun) // 2)
        rng.shuffle(onem)
        for r, o in zip(gun, onem):
            r["importance"], r["cycle"] = o, k
        hepsi += gun
    for k in range(GUN):
        d = GV / "veri" / f"cycle_{k}"
        d.mkdir(parents=True, exist_ok=True)
        bugun = [r for r in hepsi if r["cycle"] == k]
        with open(d / "stream.jsonl", "w", encoding="utf-8") as f:
            for r in bugun:
                cue = rng.choice(CUE_HIGH if r["importance"] == "high" else CUE_LOW)
                f.write(json.dumps({
                    "doc_id": r["id"], "cycle": k, "slot": r["id"], "rel": "squad",
                    "subject": r["title"], "value": r["answer"], "is_update": False,
                    "importance": r["importance"], "text_neutral": r["sentence"],
                    "text_cued": f"{r['sentence']} {cue}"}, ensure_ascii=False) + "\n")
        with open(d / "train_qa.jsonl", "w", encoding="utf-8") as f:
            for r in bugun:
                f.write(json.dumps({
                    "doc_id": r["id"], "importance": r["importance"], "slot": r["id"],
                    "question": f"Fill in the blank: {r['cloze']}", "answer": r["answer"]},
                    ensure_ascii=False) + "\n")
        with open(d / "eval.jsonl", "w", encoding="utf-8") as f:
            for j, r in enumerate(x for x in hepsi if x["cycle"] <= k):
                f.write(json.dumps({
                    "type": "recall", "hops": 1, "rel": "squad", "question": r["question"],
                    "answer": r["answer"], "options": r["options"], "slots": [r["id"]],
                    "importance": r["importance"], "intro_cycle": r["cycle"],
                    "last_update_cycle": r["cycle"], "was_updated": False,
                    "qid": f"s{k}-{j:05d}", "eval_after_cycle": k}, ensure_ascii=False) + "\n")
    print(f"Yazıldı: {GUN} gün x {gunluk} bilgi -> {GV / 'veri'}")


if __name__ == "__main__":
    {"aday": aday, "suz": suz}[sys.argv[1]]()
