# Analiz planı: uzun deney (10 gün) ve 8B, 8 tohum

Yazıldığı an: 19.12.2026, bu koşuların hiçbiri başlamadan önce. Koşular başladıktan sonra değiştirilmez; değişirse tarihiyle not düşülür.
[Yazarın] kararı (19.12): önceki yönteme devam, uzun deney ve 8B tohumları yapılacak, bütün koşular Colab'da.

## Ortak
- Kart: Colab L4. Bir karşılaştırmanın iki kolu da L4'te koşar; yerel 4060 sonuçlarıyla birleştirilmez.
- Ayarlar öncekiyle aynı: LoRA r=16, alfa=32, lr 2e-4, çarpan 3, %10 tekrar bütçesi, paket 8 (8B'de mikro 4).
- Teknik fark: sınav toplu sorulur (`--toplu 64`), 8B'de gradient checkpointing kapalı. Koşullar (önceden): toplu sınavın tek tek sınavla aynı şıkkı seçme oranı en az %98 ve toplam doğru farkı en çok 1 puan olmalı. Tutmazsa eski sınava dönülür.
- İstatistik: aynı tohumdaki CR - ER farkı, 8 çift, t dağılımıyla %95 aralık (df=7, 2.365). 8 tohumda durulur, sonuca bakıp tohum eklenmez.

## 1) Uzun deney
- Veri: `dunyalar/uzun10/veri` (veri_uretici --seed 3 --cycles 10). Eski üç dünyayla ortak ad yok, doğrulayıcı 0 hata. Son gün 977 soru: 917 hatırlama (456 önemli, 461 önemsiz) + 60 çok adımlı.
- Kollar: ER ve CR, Qwen3-1.7B, 8 tohum. Tabanlar: D ve A, birer kez.
- ASIL ÖLÇÜ: 10. gün (d9) önemli bilgi hatırlama, CR - ER.
- İkincil: (a) d9 önemsiz ve bütün sorular; (b) kazancın zamanla değişimi: (d9 farkı) - (d4 farkı), önemli bilgide; (c) d9 sınavında bilginin yaşına göre (geldiği gün) hatırlama, unutma eğrisi olarak betimlenir.
- Genel yetenek (ARC + HellaSwag, 2172 soru): her koşunun 5. ve 10. gece ekleri. Asıl soru: ER'de d9 - d4 farkı sıfırdan küçük mü? İkincil: CR - ER, d9'da.

## 2) 8B
- Model `unsloth/Qwen3-8B-bnb-4bit`, 1. dünya (`veri`), 5 gün, ER ve CR, tohum 0-7, hepsi L4'te baştan.
- ASIL ÖLÇÜ: d4 önemli bilgi hatırlama, CR - ER, 8 çift.
- İkincil: önemsiz, bütün sorular.
- Not: 0-2 tohumlarının 4060 sonuçları biliniyor (+1.0, +2.0, +7.1). Bu yüzden yalnız yeni tohumlar (3-7) ayrıca raporlanır. 4060'taki 3 çift ayrı satırda verilir.
- 1.7B ile 8B'nin kazancı karşılaştırılmaz ya da "boyut etkisi" denmez: kart, sıkıştırma ve sınav biçimi de farklı.

## Ek not, 20.12.2026 (genel sınav koşulmadan önce yazıldı; yukarısı değişmedi)
- Genel sınav: eğitimsiz model + ER ve CR, 8 tohum, ek_4 ve ek_9 = 33 model, hepsi L4'te, "düz" biçim, paket 64. Önceki genel sınav (4060, paket 16) ile birleştirilmez.
- Birincil sayı: bütün 2172 sorudaki doğru yüzdesi. ARC ve HellaSwag ayrı ayrı ikincil olarak verilir.
- Asıl soru: ER'de aynı tohumun (ek_9 - ek_4) farkı, 8 çift, t %95 aralık. İkincil: ek_9'da CR - ER. Betimleyici: ER ve CR'nin eğitimsiz modelden farkı.
