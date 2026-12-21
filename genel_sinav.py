"""Genel yetenek sinavi: egitimsiz Qwen3-1.7B ile her kosunun son eki (ek_4).

Sorular: ARC-Challenge test (1172) + HellaSwag dogrulama ilk 1000 (genel/*.jsonl).
Puanlama uyku.py'deki gibi: siklar gosterilmez, her sikkin token basina ortalama
log-olasiligi hesaplanir, en yuksegi secilir.
Agirliklar sonuclar/<kosu>/ek_4 altinda beklenir (pakette yok).
Kullanim: python genel_sinav.py TABAN ERb10 CRb10_t3 ...  (TABAN = egitimsiz model)
Her model icin genel/sonuc/<ad>.jsonl yazilir; varsa atlanir (devam edilebilir).
"""
import json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load as st_load

KOK = Path(__file__).parent
DRIVE = KOK / "sonuclar"
MODEL = "Qwen/Qwen3-1.7B"
PAKET = 16
BICIM = next((a.split("=")[1] for a in sys.argv if a.startswith("--bicim=")), "duz")
SINIR = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--sinir=")), 0))
adlar = [a for a in sys.argv[1:] if not a.startswith("--")]
CIKTI = KOK / "genel" / (("sonuc_deneme_" + BICIM) if SINIR else "sonuc")
CIKTI.mkdir(parents=True, exist_ok=True)

sorular = []
for ad in ("arc_challenge.jsonl", "hellaswag_1000.jsonl"):
    l = [json.loads(s) for s in open(KOK / "genel" / ad, encoding="utf-8")]
    sorular += l[:SINIR] if SINIR else l

tok = AutoTokenizer.from_pretrained(MODEL)
PAD = tok.pad_token_id


def istem(q):
    """duz: sohbet sablonsuz, standart tamamlama bicimi (lm-eval-harness'e benzer).
    sohbet: egitimdeki gibi sohbet sablonu, dusunme kapali."""
    if BICIM == "duz":
        metin = ("Question: " + q["question"] + "\nAnswer:") if q["kume"] == "arc" else q["question"]
        return tok(metin, add_special_tokens=False)["input_ids"]
    if q["kume"] == "arc":
        metin = q["question"] + "\nAnswer with the correct option only."
    else:
        metin = "Continue the text with the most likely ending:\n" + q["question"]
    return tok.apply_chat_template([{"role": "user", "content": metin}], add_generation_prompt=True,
                                   enable_thinking=False, return_dict=True)["input_ids"]


# (soru no, sik no, istem, sik token'lari); uzunluga gore paketlenir.
# Duz bicimde sik bir boslukla baslar; sohbet biciminde asistan cevabi bosluksuz baslar.
parcalar = []
for i, q in enumerate(sorular):
    p = istem(q)
    for j, s in enumerate(q["options"]):
        parcalar.append((i, j, p, tok((" " + s) if BICIM == "duz" else s, add_special_tokens=False)["input_ids"]))
parcalar.sort(key=lambda x: len(x[2]) + len(x[3]))


@torch.no_grad()
def sina(model):
    ort = {}
    for b in range(0, len(parcalar), PAKET):
        paket = parcalar[b:b + PAKET]
        n = max(len(p) + len(c) for _, _, p, c in paket)
        ids = torch.full((len(paket), n), PAD, dtype=torch.long)
        mask = torch.zeros((len(paket), n), dtype=torch.long)
        for k, (_, _, p, c) in enumerate(paket):
            ids[k, :len(p) + len(c)] = torch.tensor(p + c); mask[k, :len(p) + len(c)] = 1
        # Butun konumlarin float olasilik tablosu 8 GB karti tasiriyordu (Windows ortak bellege
        # gecip cok yavasliyordu). Yalniz sik konumlari float'a cevrilir; sonuc aynidir.
        logit = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits
        for k, (i, j, p, c) in enumerate(paket):
            hedef = torch.tensor(c, device=logit.device)
            logp = torch.log_softmax(logit[k, len(p) - 1:len(p) + len(c) - 1].float(), -1)
            ort[(i, j)] = logp.gather(-1, hedef.unsqueeze(-1)).squeeze(-1).mean().item()
        del logit
    sonuc = []
    for i, q in enumerate(sorular):
        puan = [ort[(i, j)] for j in range(len(q["options"]))]
        secim = max(range(len(puan)), key=lambda j: puan[j])
        sonuc.append({"qid": q["qid"], "kume": q["kume"], "secim": secim, "dogru": secim == q["answer_i"],
                      "puan": puan})
    return sonuc


model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
torch.manual_seed(0)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                         lora_dropout=0.0, task_type="CAUSAL_LM"))
model.eval()
for ad in adlar:
    yol = CIKTI / f"{ad}.jsonl"
    if yol.exists():
        print(f"{ad}: zaten var, atlandi"); continue
    t = time.time()
    if ad == "TABAN":
        with model.disable_adapter():
            sonuc = sina(model)
    else:
        dosya = DRIVE / ad / "ek_4" / "adapter_model.safetensors"
        # Drive dosyasi bellek esleme (mmap) ile acilinca, dosya o sirada buluttan inerken
        # Windows erisim hatasiyla cokuyordu. Once butun baytlar okunur, sonra yuklenir.
        for deneme in range(5):
            try:
                bayt = dosya.read_bytes(); break
            except OSError as e:
                print(f"{ad}: okunamadi ({e}), yeniden deneniyor", flush=True); time.sleep(30)
        r = set_peft_model_state_dict(model, st_load(bayt))
        assert not r.unexpected_keys, r.unexpected_keys
        sonuc = sina(model)
    gecici = yol.with_suffix(".tmp")
    with open(gecici, "w", encoding="utf-8") as f:
        for s in sonuc: f.write(json.dumps(s) + "\n")
    gecici.replace(yol)
    oz = {k: round(100 * sum(s["dogru"] for s in sonuc if s["kume"] == k) / sum(s["kume"] == k for s in sonuc), 1)
          for k in ("arc", "hellaswag")}
    print(f"{ad}: {oz} ({time.time() - t:.0f} sn)", flush=True)
