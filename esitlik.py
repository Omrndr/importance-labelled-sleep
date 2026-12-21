"""Toplu sınav (--toplu) eski tek tek sınavla aynı sonucu veriyor mu, ne kadar hızlı?

Kullanım: python esitlik.py <model> <ek klasörü> <veri klasörü> <soru sayısı> <eski cycle_4.jsonl> [paket ...]
Aynı modelle aynı soruları önce tek tek, sonra her paket boyuyla toplu sorar; seçimleri karşılaştırır.
"""
import json
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load as st_load
from transformers import AutoModelForCausalLM, AutoTokenizer

import uyku

ad, ek, veri, n, eski_yol = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
paketler = [int(x) for x in sys.argv[6:]] or [64]
tok = AutoTokenizer.from_pretrained(ad)
model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
if "bnb-4bit" in ad:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                         lora_dropout=0.0, task_type="CAUSAL_LM"))
r = set_peft_model_state_dict(model, st_load((ek / "adapter_model.safetensors").read_bytes()))
assert not r.unexpected_keys, r.unexpected_keys
model.eval()
sorular = uyku.oku_jsonl(veri / "cycle_4" / "eval.jsonl")
adim = max(1, len(sorular) // n)
sorular = sorular[::adim][:n]            # bütün soru türlerinden, eşit aralıkla
eski = {r["qid"]: r for r in uyku.oku_jsonl(eski_yol)}


def oran(s, alan="dogru"):
    return 100 * sum(x[alan] for x in s) / len(s)


def kiyas(a, b, etiket):
    ayni = sum(x["secim"] == y["secim"] for x, y in zip(a, b))
    serb = sum(x["serbest"] == y["serbest"] for x, y in zip(a, b))
    fark = max(abs(p - q) for x, y in zip(a, b) for p, q in zip(x["logp_ort"], y["logp_ort"]))
    print(f"  {etiket}: aynı seçim {ayni}/{len(a)}, aynı serbest cevap {serb}/{len(a)}, "
          f"en büyük log-olasılık farkı {fark:.3f}")


torch.cuda.synchronize()
t = time.time()
tek = uyku.sinav(model, tok, sorular)
sure = time.time() - t
print(f"SONUC {ad} tek tek: {len(tek)} soru {sure:.1f} sn, doğru %{oran(tek):.2f}")
kiyas(tek, [eski[x["qid"]] for x in tek], "4060'taki kayıtla")
for p in paketler:
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    top = uyku.sinav(model, tok, sorular, toplu=p)
    s = time.time() - t
    print(f"SONUC {ad} toplu {p}: {s:.1f} sn ({sure / s:.1f} kat hızlı), doğru %{oran(top):.2f}, "
          f"en çok bellek {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    kiyas(tek, top, "tek tek ile")
