"""Önem etiketli uyku deneyi: bir kolu döngü döngü çalıştırır ve sınav sonuçlarını yazar.

Benzetme: her döngü bir "gün". Gündüz yeni bilgiler gelir, gece (kola göre) uyku eğitimi
yapılır, sabah sınav olunur. Sınav o güne kadar öğretilen her şeyi kapsar.

Kollar (şimdilik hazır olanlar):
  D: küçük model, hafızasız. Hiç eğitim yok, bilgiler de verilmez (alt sınır, ~%25).
  A: küçük model + not defteri. Eğitim yok ama o güne kadarki bütün bilgi cümleleri
     soruyla birlikte modele okutulur (bağlamda hafıza).
  E: küçük model + eşit uyku. Her gece o günün bilgileri LoRA ekiyle modele yazılır;
     her bilgi 2 kez çalışılır (önem etiketine bakılmaz). Sabah sınavında not yok.
  C: küçük model + önem etiketli uyku. Önemli bilgi 3 kez, önemsiz 1 kez çalışılır
     (80 bilgide toplam tekrar E ile aynı: adil karşılaştırma).
  CR / ER: C / E + gece eski bilgi tekrarı (replay). Bugünkü bilgilere ek olarak önceki
     günlerin (güncel) bilgilerinden kısa tekrar yapılır. Tekrar bütçesi ikisinde aynı:
     çarpan x (eski önemli bilgi sayısı). CR bütçeyi yalnız eski önemlilere harcar
     (her biri çarpan kez); ER aynı bütçeyi bütün eski bilgilere eşit dağıtır.
  Uykuda aynı LoRA eki gece gece üst üste eğitilir; eski günler tekrar gösterilmez
  (unutmayı ölçmek için). Bir bilginin bir "kez"i = bir soru-cevap örneği + bir bilgi
  cümlesi. --carpan bütün tekrar sayılarını aynı oranda büyütür (C ile E oranı korunur).

Puanlama:
  1) Şıklı (asıl ölçü): soru dört şıkla birlikte sorulur; her şıkkın cevap olarak
     yazılma olasılığı hesaplanır, en olası şık modelin cevabı sayılır. Uydurma isimlerin
     uzunlukları farklı olduğundan token başına ortalama log-olasılık kullanılır
     (toplam olasılık da kaydedilir).
  2) Serbest (ikincil): soru şıksız sorulur, model kısa bir cevap yazar; doğru isim
     cevabın içinde geçiyorsa doğru sayılır.

Kullanım:
  .venv\\Scripts\\python uyku.py --kol D              (döngü 0-4)
  .venv\\Scripts\\python uyku.py --kol D --dongu 0    (yalnız döngü 0)
  .venv\\Scripts\\python uyku.py --kol D --sinir 20   (her döngüden yalnız 20 soru: hızlı deneme)
  .venv\\Scripts\\python uyku.py --kol E --carpan 3   (uyku kolu; döngüler hep 0'dan başlar)
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

# Hub'dan otomatik hızlandırma kodu indirmeyi kapat (Windows'ta triton yok).
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
KLASOR = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-1.7B"
MIKRO = 8  # --mikro: paket bellek için bu boyda parçalara bölünür (8 = bölme yok)
SIK_GOSTER = False  # varsayılan: şıklar gizli (sözlü sınav); --sik goster ile eski yöntem


# ---------------------------------------------------------------- veri

def oku_jsonl(yol):
    with open(yol, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def dongu_sayisi(veri):
    return len([p for p in veri.iterdir() if p.is_dir() and p.name.startswith("cycle_")])


def not_defteri(veri, k):
    """0..k döngülerinin bilgi cümleleri, geliş sırasıyla (güncellemeler sonra gelir)."""
    satirlar = []
    for c in range(k + 1):
        satirlar += [d["text_neutral"] for d in oku_jsonl(veri / f"cycle_{c}" / "stream.jsonl")]
    return "\n".join(satirlar)


# ---------------------------------------------------------------- istem (prompt)

def istem_ids(tok, soru, secenekler=None, baglam=None):
    """Sohbet şablonuyla soruyu token kimliklerine çevirir (düşünme kapalı)."""
    metin = ""
    if baglam:
        metin += ("Facts about a fictional world (later facts replace earlier ones):\n"
                  + baglam + "\n\n")
    metin += soru
    if secenekler:
        metin += "\nOptions: " + ", ".join(secenekler) + "\nAnswer with one of the options only."
    else:
        metin += "\nAnswer with just the name, nothing else."
    msgs = [{"role": "user", "content": metin}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                   return_dict=True)["input_ids"]


# ---------------------------------------------------------------- puanlama

class Onek:
    """Not defteri her soruda aynı olduğu için baştaki kısmı bir kez okutup saklarız.

    Benzetme: öğrenci ders notunu bir kez okur, sonra her soruda notu baştan okumak yerine
    aklındakini kullanır. Teknik olarak: ortak başlangıcın KV önbelleği bir kez hesaplanır
    ve her soruda bir kopyası kullanılır (sonuç baştan hesaplamakla aynıdır).
    """

    def __init__(self, model, tok, baglam):
        self.ids, self.cache = [], None
        if not baglam:
            return
        # İki farklı sorunun istemlerinin ortak başı = not defteri kısmı.
        # (Token sınırı ".\n\n" gibi birleşik olabildiği için metinden değil token'lardan bulunur;
        # ayir() her soruda yine de eşleşmeyi kontrol eder.)
        a = istem_ids(tok, "Who?", None, baglam)
        b = istem_ids(tok, "In which?", None, baglam)
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        self.ids = a[:n]
        # Not defteri 1024 token'lık parçalarla okunur (sayfa sayfa okumak gibi): hepsini birden
        # okumak dikkat tablosunu büyütüp 8 GB kartı taşırıyordu. Sonuç aynıdır.
        # logits_to_keep=1: binlerce konum için gereksiz kelime olasılığı tablosu hesaplanmaz.
        with torch.no_grad():
            self.cache = None
            for bas in range(0, len(self.ids), 1024):
                x = torch.tensor([self.ids[bas:bas + 1024]], device=model.device)
                self.cache = model(input_ids=x, past_key_values=self.cache, use_cache=True,
                                   logits_to_keep=1).past_key_values
        torch.cuda.empty_cache()

    def ayir(self, ids):
        """Tam istemi (önbellek kopyası, kalan token'lar) olarak döndürür."""
        # Kopya yerine tek önbellek: her kullanımdan önce not defterinin sonuna kadar kırpılır
        # (önceki sorudan eklenen token'lar atılır). Kopyalamak 8 GB kartta belleği taşırıyordu.
        n = len(self.ids)
        if n and ids[:n] == self.ids:
            fazla = self.cache.get_seq_length() - n
            if fazla > 0:
                self.cache.crop(-fazla)   # bu sürümde crop "atılacak token sayısını" eksi ister
            return self.cache, ids[n:]
        return None, ids


@torch.no_grad()
def sikli_puanla(model, tok, soru_kaydi, onek):
    """Her şık için cevap token'larının log-olasılığını hesaplar."""
    # SIK_GOSTER=False ise şıklar soruda yazılmaz, yalnız puanlanır (konum yanlılığı olmaz).
    goster = soru_kaydi["options"] if SIK_GOSTER else None
    p = istem_ids(tok, soru_kaydi["question"], goster, onek.baglam)
    toplam, ortalama = [], []
    for s in soru_kaydi["options"]:
        c = tok(s, add_special_tokens=False)["input_ids"]
        cache, kalan = onek.ayir(p + c)
        x = torch.tensor([kalan], device=model.device)
        # Yalnız son len(c)+1 konumun olasılıkları hesaplanır (bellek tasarrufu).
        logit = model(input_ids=x, past_key_values=cache, use_cache=cache is not None,
                      logits_to_keep=len(c) + 1).logits[0].float()
        logp = torch.log_softmax(logit[:-1], dim=-1)
        parca = logp.gather(-1, torch.tensor(c, device=model.device).unsqueeze(-1)).squeeze(-1)
        toplam.append(parca.sum().item())
        ortalama.append(parca.mean().item())
    return toplam, ortalama


@torch.no_grad()
def serbest_cevap(model, tok, soru_kaydi, onek):
    p = istem_ids(tok, soru_kaydi["question"], None, onek.baglam)
    cache, _ = onek.ayir(p)
    ids = torch.tensor([p], device=model.device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=cache,
                         max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, len(p):], skip_special_tokens=True).strip()


def sola_doldur(diziler, pad, cihaz):
    """Farklı boydaki dizileri soldan doldurup tek pakete koyar (son token'lar hizalı kalır)."""
    uz = max(map(len, diziler))
    ids = torch.tensor([[pad] * (uz - len(x)) + x for x in diziler], device=cihaz)
    maske = torch.tensor([[0] * (uz - len(x)) + [1] * len(x) for x in diziler], device=cihaz)
    return ids, maske


@torch.no_grad()
def toplu_puanla(model, tok, sorular, paket):
    """sikli_puanla + serbest_cevap'ın aynısı, ama sorular paket paket sorulur (not defteri yokken).
    Benzetme: öğrenciye soruları tek tek okumak yerine bütün sınıfa aynı anda kâğıt dağıtmak."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    isler = []   # (soru sırası, şık sırası, token'lar, şık token'ları)
    for i, q in enumerate(sorular):
        p = istem_ids(tok, q["question"], q["options"] if SIK_GOSTER else None)
        for j, s in enumerate(q["options"]):
            c = tok(s, add_special_tokens=False)["input_ids"]
            isler.append((i, j, p + c, c))
    isler.sort(key=lambda t: len(t[2]))      # benzer boylar yan yana: az dolgu
    toplam = [[0.0] * 4 for _ in sorular]
    ortalama = [[0.0] * 4 for _ in sorular]
    for bas in range(0, len(isler), paket):
        grup = isler[bas:bas + paket]
        ids, maske = sola_doldur([g[2] for g in grup], pad, model.device)
        konum = (maske.cumsum(-1) - 1).clamp(min=0)
        logit = model(input_ids=ids, attention_mask=maske, position_ids=konum, use_cache=False,
                      logits_to_keep=max(len(g[3]) for g in grup) + 1).logits
        for (i, j, _, c), satir in zip(grup, logit):
            logp = torch.log_softmax(satir[-(len(c) + 1):-1].float(), dim=-1)
            parca = logp.gather(-1, torch.tensor(c, device=model.device).unsqueeze(-1)).squeeze(-1)
            toplam[i][j], ortalama[i][j] = parca.sum().item(), parca.mean().item()
    istemler = sorted(((i, istem_ids(tok, q["question"])) for i, q in enumerate(sorular)),
                      key=lambda t: len(t[1]))
    serbest = [""] * len(sorular)
    for bas in range(0, len(istemler), paket):
        grup = istemler[bas:bas + paket]
        ids, maske = sola_doldur([g[1] for g in grup], pad, model.device)
        out = model.generate(ids, attention_mask=maske, max_new_tokens=12, do_sample=False,
                             pad_token_id=pad)
        for (i, _), o in zip(grup, out):
            serbest[i] = tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip()
    return toplam, ortalama, serbest


def sinav(model, tok, sorular, baglam=None, toplu=0):
    onek = Onek(model, tok, baglam)
    onek.baglam = baglam
    if baglam:
        print(f"    not defteri {len(onek.ids)} token (bir kez okundu)")
    sonuc = []
    toplu = toplu if not baglam else 0   # not defterinde ortak önbellek var, tek tek sorulur
    hazir = toplu_puanla(model, tok, sorular, toplu) if toplu else None
    for i, q in enumerate(sorular):
        toplam, ortalama = ((hazir[0][i], hazir[1][i]) if toplu
                            else sikli_puanla(model, tok, q, onek))
        dogru_i = q["options"].index(q["answer"])
        secim = max(range(4), key=lambda j: ortalama[j])
        secim_toplam = max(range(4), key=lambda j: toplam[j])
        serbest = hazir[2][i] if toplu else serbest_cevap(model, tok, q, onek)
        sonuc.append({
            "qid": q["qid"], "type": q["type"], "rel": q["rel"], "hops": q["hops"],
            "importance": q["importance"], "intro_cycle": q["intro_cycle"],
            "was_updated": q["was_updated"], "answer": q["answer"],
            "secim": q["options"][secim], "dogru": secim == dogru_i,
            "dogru_toplam": secim_toplam == dogru_i,
            "serbest": serbest, "serbest_dogru": q["answer"].lower() in serbest.lower(),
            "logp_ort": ortalama, "logp_toplam": toplam,
        })
        if not toplu and (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(sorular)} soru")
    return sonuc


# ---------------------------------------------------------------- uyku (LoRA eğitimi)

# Kol aileleri. Gündüz: E ailesi her bilgiyi eşit (2x), C ailesi önemliyi 3x / önemsizi 1x.
# Gece tekrarı: ONEMLI_TEKRAR yalnız eski önemlileri, ESIT_TEKRAR bütün eski bilgileri.
#   EO: gündüz eşit, gece yalnız önemli (kontrol kolu: kazanç gündüzden mi geceden mi?)
#   CE: gündüz önem etiketli, gece eşit (öteki kontrol kolu)
#   CM: CR gibi, ama önem etiketini model kendisi seçer (text_cued ipuçlarından)
#   SR: gündüz eşit, gece en şaşırtıcı eski bilgiler (SuRe'nin seçim kuralı, arXiv 2511.22367;
#       SuRe'nin hızlı/yavaş iki ekli EMA kısmı yok). Önem etiketine bakmaz.
ESIT_GUNDUZ = ("E", "ER", "EO", "SR")
ONEMLI_TEKRAR = ("CR", "EO", "CM")
ESIT_TEKRAR = ("ER", "CE")
TEKRARLI = ONEMLI_TEKRAR + ESIT_TEKRAR + ("SR",)
UYKULU = ("C", "E") + TEKRARLI


def tekrar_sayisi(kol, onem, carpan):
    if kol in ESIT_GUNDUZ:
        return 2 * carpan
    return (3 if onem == "high" else 1) * carpan  # C


def gunun_bilgileri(veri, k):
    """k. günün bilgileri: (soru-cevap kaydı, bilgi cümlesi kaydı) çiftleri."""
    cumleler = {d["doc_id"]: d for d in oku_jsonl(veri / f"cycle_{k}" / "stream.jsonl")}
    return [(qa, cumleler[qa["doc_id"]])
            for qa in oku_jsonl(veri / f"cycle_{k}" / "train_qa.jsonl")]


def bilgi_ornekleri(tok, qa, cumle):
    """Bir bilginin bir "kez"i: soru-cevap örneği + bilgi cümlesi örneği."""
    # 1) soru-cevap: kayıp yalnız cevap kısmında (soruyu ezberlemesin, cevabı öğrensin)
    istem = istem_ids(tok, qa["question"])
    cevap = tok(qa["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    qa_ornek = (istem + cevap, [-100] * len(istem) + cevap)
    # 2) bilgi cümlesi: düz metin, kayıp bütün cümlede
    c = tok(cumle["text_neutral"], add_special_tokens=False)["input_ids"]
    return [qa_ornek, (c, list(c))]


def eski_bilgiler(veri, k):
    """0..k-1 günlerinin bilgileri, her yuvanın (slot) yalnız en güncel değeri.
    Bugün güncellenen yuvalar çıkarılır (eski, artık yanlış değeri tekrar etmeyelim)."""
    guncel = {}
    for g in range(k):
        for qa, cumle in gunun_bilgileri(veri, g):
            guncel[qa["slot"]] = (qa, cumle)
    bugun = {qa["slot"] for qa, _ in gunun_bilgileri(veri, k)}
    return [v for s, v in guncel.items() if s not in bugun]


@torch.no_grad()
def sasirma_olc(model, tok, veri, k):
    """SR kolu: k. günün bilgi cümlelerinin şaşırtıcılığı, o günün eğitiminden ÖNCE.
    Şaşırtıcılık = bütün cümlenin token başına ortalama negatif log-olasılığı (SuRe, denklem 4).
    Benzetme: öğrenci yeni notu ilk okuduğunda "bunu hiç beklemiyordum" dediği ölçüde yüksek."""
    puan = {}
    for _, d in gunun_bilgileri(veri, k):
        x = torch.tensor([tok(d["text_neutral"], add_special_tokens=False)["input_ids"]],
                         device=model.device)
        logp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), dim=-1)
        puan[d["doc_id"]] = -logp.gather(-1, x[0, 1:].unsqueeze(-1)).mean().item()
    return puan


def sasirtan_sec(eski, butce, sasirma):
    """SuRe seçimi: geçmiş günlere eşit kota, her günün en şaşırtıcı bilgileri.
    Tur tur gidilir (her günün 1.'si, sonra 2.'si ...); yarım kalan son turda puanı yüksek
    olan günler öne geçer. Puan bilginin geldiği gün bir kez ölçülür, sonra değişmez."""
    gunler = defaultdict(list)
    for b in eski:
        gunler[b[1]["cycle"]].append(b)
    puan = lambda b: sasirma[b[0]["doc_id"]]
    for g in gunler.values():
        g.sort(key=puan, reverse=True)
    secim, tur = [], 0
    while len(secim) < min(butce, len(eski)):
        adaylar = sorted((g[tur] for g in gunler.values() if tur < len(g)), key=puan, reverse=True)
        secim += adaylar[:butce - len(secim)]
        tur += 1
    return secim


def uyku_ornekleri(tok, veri, k, kol, carpan, tohum=0, butce_orani=None, etiket=None,
                   sasirma=None):
    """Bir gecenin eğitim örnekleri: (girdi, etiket) listesi. Etiket -100 = kayıp yok.
    butce_orani verilirse tekrar bütçesi kısıtlıdır: gece başına (oran x eski bilgi sayısı)
    kez. CR bunu eski önemlilere, ER bütün eski bilgilere dağıtır; ikisi de her gece
    tohuma ve geceye bağlı karışık bir sırayla farklı bilgiler seçer."""
    ornekler = []
    # etiket verilirse (CM kolu) önem bilgisi modelin kendi tahmininden gelir
    onem = (lambda qa: etiket[qa["doc_id"]]) if etiket else (lambda qa: qa["importance"])
    for qa, cumle in gunun_bilgileri(veri, k):
        ornekler += bilgi_ornekleri(tok, qa, cumle) * tekrar_sayisi(kol, onem(qa), carpan)
    if kol in TEKRARLI and k > 0:
        eski = eski_bilgiler(veri, k)
        eski_onemli = [b for b in eski if onem(b[0]) == "high"]
        if butce_orani is not None:
            butce = max(1, round(butce_orani * len(eski)))
            if kol == "SR":
                for qa, cumle in sasirtan_sec(eski, butce, sasirma):
                    ornekler += bilgi_ornekleri(tok, qa, cumle)
                return ornekler
            havuz = list(eski_onemli if kol in ONEMLI_TEKRAR else eski)
            random.Random(3000 + k + 100 * tohum).shuffle(havuz)
            secim = [havuz[i % len(havuz)] for i in range(butce)]
            for qa, cumle in secim:
                ornekler += bilgi_ornekleri(tok, qa, cumle)
            return ornekler
        butce = carpan * len(eski_onemli)  # kaç "kez" tekrar
        if kol in ONEMLI_TEKRAR:
            secim = eski_onemli * carpan
        else:  # ER: aynı bütçe bütün eski bilgilere eşit dağıtılır
            sira = list(eski)
            random.Random(2000 + k + 100 * tohum).shuffle(sira)
            secim = [sira[i % len(sira)] for i in range(butce)]
        for qa, cumle in secim:
            ornekler += bilgi_ornekleri(tok, qa, cumle)
    return ornekler


def uyu(model, tok, veri, k, kol, carpan, lr, tohum=0, paket=8, butce_orani=None, etiket=None,
        sasirma=None):
    """Gece: o günün bilgilerini LoRA ekine yaz. Ortalama kaybı döndürür."""
    ornekler = uyku_ornekleri(tok, veri, k, kol, carpan, tohum, butce_orani, etiket, sasirma)
    random.Random(1000 + k + 100 * tohum).shuffle(ornekler)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.train()
    kayiplar = []
    for bas in range(0, len(ornekler), paket):
        paket_grup = ornekler[bas:bas + paket]
        parcalar = [paket_grup[i:i + MIKRO] for i in range(0, len(paket_grup), MIKRO)]
        kayip_top = 0.0
        for grup in parcalar:
            uz = max(len(g[0]) for g in grup)
            ids = torch.tensor([g[0] + [pad] * (uz - len(g[0])) for g in grup], device=model.device)
            lab = torch.tensor([g[1] + [-100] * (uz - len(g[1])) for g in grup], device=model.device)
            maske = torch.tensor([[1] * len(g[0]) + [0] * (uz - len(g[0])) for g in grup],
                                 device=model.device)
            k_ = model(input_ids=ids, attention_mask=maske, labels=lab).loss / len(parcalar)
            k_.backward()
            kayip_top += k_.item()
        kayip = torch.tensor(kayip_top)
        opt.step()
        opt.zero_grad()
        kayiplar.append(kayip.item())
    model.eval()
    del opt
    torch.cuda.empty_cache()
    return len(ornekler), len(kayiplar), kayiplar


def onem_tahmin_et(model, tok, veri, cikti):
    """CM kolu: her bilginin önemini model kendisi seçer (eğitimden önce, çıplak modelle).
    Model ipuçlu metni (text_cued) okur ve "önemli mi?" sorusuna Yes/No der; Yes ile No
    arasındaki puan farkına göre her günün bilgileri sıralanır, üst yarısı "high" sayılır.
    Benzetme: öğrenci öğretmenin vurgularından hangi notların önemli olduğunu kendisi çıkarır.
    Sonuç cikti/onem_tahmini.json dosyasına yazılır (devam ederken yeniden hesaplanmaz)."""
    yol = cikti / "onem_tahmini.json"
    if yol.exists():
        return json.load(open(yol, encoding="utf-8"))["etiket"]
    evet = tok("Yes", add_special_tokens=False)["input_ids"][0]
    hayir = tok("No", add_special_tokens=False)["input_ids"][0]
    etiket, dogru, toplam = {}, 0, 0
    for k in range(dongu_sayisi(veri)):
        puanlar = []
        for d in oku_jsonl(veri / f"cycle_{k}" / "stream.jsonl"):
            metin = (d["text_cued"] + "\n\nIs the fact above important to remember, or just a "
                     "minor detail? Answer Yes if it is important, No if it is minor.")
            ids = tok.apply_chat_template([{"role": "user", "content": metin}],
                                          add_generation_prompt=True, enable_thinking=False,
                                          return_dict=True)["input_ids"]
            with torch.no_grad():
                son = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1]
            puanlar.append(((son[evet] - son[hayir]).item(), d))
        puanlar.sort(key=lambda p: -p[0])
        yari = len(puanlar) // 2
        for i, (_, d) in enumerate(puanlar):
            etiket[d["doc_id"]] = "high" if i < yari else "low"
            dogru += etiket[d["doc_id"]] == d["importance"]
            toplam += 1
    print(f"Model önem tahmini: {dogru}/{toplam} doğru (%{100 * dogru / toplam:.1f})")
    json.dump({"etiket": etiket, "dogruluk": dogru / toplam}, open(yol, "w", encoding="utf-8"))
    return etiket


# ---------------------------------------------------------------- özet

def yuzde(liste, alan="dogru"):
    return 100.0 * sum(r[alan] for r in liste) / len(liste) if liste else float("nan")


def ozet_yaz(sonuc, baslik):
    gruplar = defaultdict(list)
    for r in sonuc:
        gruplar["HEPSİ"].append(r)
        gruplar[f"tür={r['type']}"].append(r)
        gruplar[f"önem={r['importance']}"].append(r)
        gruplar[f"{r['type']}/önem={r['importance']}"].append(r)
        if r["was_updated"]:
            gruplar["güncellenmiş bilgi"].append(r)
    print(f"  {baslik}")
    print(f"  {'grup':28s} {'soru':>5s} {'şıklı%':>7s} {'şıklı(toplam)%':>15s} {'serbest%':>9s}")
    for ad in sorted(gruplar, key=lambda a: (a != "HEPSİ", a)):
        g = gruplar[ad]
        print(f"  {ad:28s} {len(g):5d} {yuzde(g):7.1f} {yuzde(g, 'dogru_toplam'):15.1f} "
              f"{yuzde(g, 'serbest_dogru'):9.1f}")


# ---------------------------------------------------------------- ana akış

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kol", required=True, choices=["A", "C", "CE", "CM", "CR", "D", "E", "EO", "ER", "SR"])
    ap.add_argument("--dongu", type=int, default=None, help="yalnız bu döngü (varsayılan: hepsi)")
    ap.add_argument("--veri", default=str(KLASOR / "veri"))
    ap.add_argument("--cikti", default=str(KLASOR / "sonuclar"))
    ap.add_argument("--sinir", type=int, default=None, help="her döngüden en çok bu kadar soru")
    ap.add_argument("--sik", choices=["goster", "gizle"], default="gizle",
                    help="şıklı puanlamada şıklar soruda yazılsın mı")
    ap.add_argument("--carpan", type=int, default=1, help="uyku tekrar çarpanı (C/E)")
    ap.add_argument("--lr", type=float, default=2e-4, help="uyku öğrenme hızı (C/E)")
    ap.add_argument("--ad", default=None, help="çıktı klasörü adı (varsayılan: kol adı)")
    ap.add_argument("--tohum", type=int, default=0,
                    help="rastgelelik tohumu: LoRA başlangıcı + karıştırma sırası (C/E)")
    ap.add_argument("--butce", type=float, default=None,
                    help="CR/ER kısıtlı tekrar bütçesi: gece başına eski bilgi sayısının bu oranı kadar tekrar (ör. 0.1)")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B",
                    help="model adı; '-bnb-4bit' içeren hazır 4-bit modeller (ör. unsloth/Qwen3-8B-bnb-4bit) "
                         "4-bit yüklenir ve LoRA için hazırlanır (QLoRA)")
    ap.add_argument("--mikro", type=int, default=8,
                    help="uyku paketini bellek için bu boyda parçalara böl (gradyan birikir)")
    ap.add_argument("--toplu", type=int, default=0,
                    help="sınavda aynı anda sorulan dizi sayısı (0 = eski usul tek tek; A kolunda yok sayılır)")
    ap.add_argument("--gc", choices=["acik", "kapali"], default="acik",
                    help="4-bit modelde gradient checkpointing: kapali = daha hızlı, daha çok bellek (hesap aynı)")
    ap.add_argument("--devam", action="store_true",
                    help="yarıda kesilmiş koşuyu son tamamlanan döngüden sürdür")
    a = ap.parse_args()
    uykulu = a.kol in UYKULU
    if a.kol == "SR" and a.butce is None:
        ap.error("SR kolu --butce ister")

    veri = Path(a.veri)
    global SIK_GOSTER
    SIK_GOSTER = a.sik == "goster"
    kok_ad = a.kol if a.butce is None else f"{a.kol}b{round(a.butce * 100)}"
    ad = a.ad or (kok_ad if a.tohum == 0 else f"{kok_ad}_t{a.tohum}")
    cikti = Path(a.cikti) / (ad + "_sikgosterili" if SIK_GOSTER else ad)
    cikti.mkdir(parents=True, exist_ok=True)
    donguler = [a.dongu] if a.dongu is not None else list(range(dongu_sayisi(veri)))
    if uykulu and a.dongu is not None:
        donguler = list(range(a.dongu + 1))  # uyku birikir: 0'dan bu döngüye kadar
    # --devam: hem eki (ek_k) hem sınavı (cycle_k.jsonl) tamamlanmış son döngüden sonra sürdür.
    # Her gece yeni AdamW ve döngüye bağlı karıştırma tohumu kullanıldığı için sonuç kesintisiz
    # koşuyla aynıdır.
    biten = -1
    if uykulu and a.devam:
        while ((cikti / f"ek_{biten + 1}").exists()
               and (cikti / f"cycle_{biten + 1}.jsonl").exists()):
            biten += 1
        donguler = [k for k in donguler if k > biten]
        if not donguler:
            print("Bu koşu zaten bitmiş.")
            return
        # yarım kalmış döngünün uyku kaydını at (aynı gece tekrar yazılacak)
        if (cikti / "uyku.log").exists():
            satirlar = [s for s in open(cikti / "uyku.log", encoding="utf-8")
                        if json.loads(s)["gece"] <= biten]
            open(cikti / "uyku.log", "w", encoding="utf-8").writelines(satirlar)
    elif uykulu and (cikti / "uyku.log").exists():
        (cikti / "uyku.log").unlink()  # yeni koşu: eski uyku kaydını sil

    t = time.time()
    global MODEL, MIKRO
    MODEL, MIKRO = a.model, a.mikro
    dort_bit = "bnb-4bit" in MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                 use_kernels=False)
    model.eval()
    etiket = onem_tahmin_et(model, tok, veri, cikti) if a.kol == "CM" else None
    if uykulu:
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(a.tohum)  # aynı tohumda C ve E aynı başlangıç ekiyle başlar
        if dort_bit:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=a.gc == "acik")
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                                 lora_dropout=0.0, task_type="CAUSAL_LM"))
        model.eval()
        if biten >= 0:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            sonuc = set_peft_model_state_dict(
                model, load_file(str(cikti / f"ek_{biten}" / "adapter_model.safetensors")))
            assert not sonuc.unexpected_keys, sonuc.unexpected_keys
            print(f"Devam: ek_{biten} yüklendi, döngü {biten + 1}'den sürüyor")
    print(f"Model yüklendi ({time.time() - t:.0f} sn). Kol {a.kol}, döngüler {donguler}")

    sasirma, sasirma_yol = {}, cikti / "sasirma.json"
    if a.kol == "SR" and biten >= 0:  # devam: biten günlerin puanları o günkü modelden gelmeli
        eski_kayit = json.load(open(sasirma_yol, encoding="utf-8"))
        sasirma = {g: eski_kayit[g] for g in map(str, range(biten + 1))}
    for k in donguler:
        # Gece: D ve A kollarında uyku yok, model hiç değişmez.
        if uykulu:
            t = time.time()
            if a.kol == "SR":
                sasirma[str(k)] = sasirma_olc(model, tok, veri, k)
                json.dump(sasirma, open(sasirma_yol, "w", encoding="utf-8"))
            n, adim, kayiplar = uyu(model, tok, veri, k, a.kol, a.carpan, a.lr, a.tohum,
                                    butce_orani=a.butce, etiket=etiket,
                                    sasirma={d: p for g in sasirma.values() for d, p in g.items()})
            ilk = sum(kayiplar[:5]) / len(kayiplar[:5])
            son = sum(kayiplar[-5:]) / len(kayiplar[-5:])
            print(f"Gece {k}: {n} örnek, {adim} adım, kayıp {ilk:.3f} -> {son:.3f} "
                  f"({time.time() - t:.0f} sn)")
            with open(cikti / "uyku.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({"gece": k, "carpan": a.carpan, "butce": a.butce, "lr": a.lr, "ornek": n,
                                    "adim": adim, "kayiplar": kayiplar}) + "\n")
            model.save_pretrained(cikti / f"ek_{k}")
        sorular = oku_jsonl(veri / f"cycle_{k}" / "eval.jsonl")
        if a.sinir:
            sorular = sorular[:a.sinir]
        baglam = not_defteri(veri, k) if a.kol == "A" else None
        t = time.time()
        print(f"Döngü {k}: {len(sorular)} soru")
        sonuc = sinav(model, tok, sorular, baglam, a.toplu)
        sure = time.time() - t
        ek = "_deneme" if a.sinir else ""
        with open(cikti / f"cycle_{k}{ek}.jsonl", "w", encoding="utf-8") as f:
            for r in sonuc:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ozet_yaz(sonuc, f"Kol {a.kol}, döngü {k} sabah sınavı ({sure:.0f} sn)")


if __name__ == "__main__":
    main()
