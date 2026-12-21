"""CM kolunun önem tahminini bir LLM API'sindeki büyük modellere yaptırır.
Küçük modelle (uyku.py onem_tahmin_et) aynı ölçü: her günün bilgileri modelin önem puanına göre
sıralanır, üst yarısı "high" sayılır; gerçek etiketle karşılaştırılır. Ek olarak doğrudan Evet/Hayır
(puan >= 5) doğruluğu da yazılır.
Kullanım: python api_onem.py deepseek-v4.1-flash glm-5.3
Anahtar LLM_API_KEY ortam değişkeninden okunur, hiçbir yere yazdırılmaz."""
import json, os, re, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KOK = Path(__file__).parent
ANAHTAR = os.environ["LLM_API_KEY"]
URL = os.environ["LLM_API_URL"]  # OpenAI uyumlu /v1/chat/completions adresi
SORU = ("\n\nIs the fact above important to remember, or just a minor detail? "
        "Rate its importance from 0 (minor detail) to 10 (very important). "
        "Reply with only the integer.")


def sor(model, metin, deneme=6):
    govde = json.dumps({"model": model, "max_tokens": 4096, "temperature": 0,
                        "messages": [{"role": "user", "content": metin + SORU}]}).encode()
    for i in range(deneme):
        try:
            req = urllib.request.Request(URL, govde, {"X-API-Key": ANAHTAR,
                                                      "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                y = json.load(r)
            icerik = y["choices"][0]["message"].get("content") or ""
            s = re.findall(r"\d+", icerik)
            return (int(s[-1]) if s else None), y.get("usage", {})
        except urllib.error.HTTPError as e:
            bekle = int(e.headers.get("Retry-After") or 5 * (i + 1))
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]}")
            time.sleep(min(bekle, 60))
        except Exception:
            time.sleep(5 * (i + 1))
    return None, {}


def calistir(model):
    bilgiler = []
    for k in range(5):
        for satir in open(KOK / "veri" / f"cycle_{k}" / "stream.jsonl", encoding="utf-8"):
            bilgiler.append(json.loads(satir))
    with ThreadPoolExecutor(6) as h:
        sonuc = list(h.map(lambda d: sor(model, d["text_cued"]), bilgiler))
    sira_dogru = evet_dogru = toplam = cevapsiz = 0
    tok_g = tok_c = 0
    etiket = {}
    for k in range(5):
        gun = [(p, d) for (p, _), d in zip(sonuc, bilgiler) if d["cycle"] == k]
        cevapsiz += sum(p is None for p, _ in gun)
        gun.sort(key=lambda x: -(x[0] if x[0] is not None else -1))
        yari = len(gun) // 2
        for i, (p, d) in enumerate(gun):
            etiket[d["doc_id"]] = "high" if i < yari else "low"
            sira_dogru += etiket[d["doc_id"]] == d["importance"]
            evet_dogru += (("high" if (p or 0) >= 5 else "low") == d["importance"])
            toplam += 1
    for _, u in sonuc:
        tok_g += u.get("prompt_tokens", 0); tok_c += u.get("completion_tokens", 0)
    ozet = {"model": model, "toplam": toplam, "sira_dogru": sira_dogru, "evet_dogru": evet_dogru,
            "cevapsiz": cevapsiz, "girdi_token": tok_g, "cikti_token": tok_c,
            "puanlar": {d["doc_id"]: p for (p, _), d in zip(sonuc, bilgiler)}, "etiket": etiket}
    json.dump(ozet, open(KOK / "sonuclar" / f"api_onem_{model}.json", "w", encoding="utf-8"))
    print(f"{model}: sıralama {sira_dogru}/{toplam} (%{100*sira_dogru/toplam:.1f}), "
          f"evet/hayır {evet_dogru}/{toplam} (%{100*evet_dogru/toplam:.1f}), cevapsız {cevapsiz}, "
          f"token girdi {tok_g} çıktı {tok_c}", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        calistir(m)
