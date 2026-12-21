"""Kurgusal kurallar dünyası veri üreticisi.

Önem etiketli uyku konsolidasyonu deneyi (kollar A-F) için veri üretir.

Dünya, ön eğitimde olamayacak uydurma adlarla kurulur: kişiler, kasabalar,
loncalar, yaratıklar, yiyecekler ve eşyalar. Bilgiler döngüler (uyku
döngüleri) boyunca akış hâlinde gelir. Sonraki döngülerde değişen bilgiler
(taşınma, lonca değiştirme, başka eşya taşıma) güncelleme olayı olarak
gelir.

Her bilgi yuvasına (özne + ilişki) bir önem etiketi atanır: "high" ya da
"low". Etiket rastgele ve dengeli atanır, ilişki türünden bağımsızdır. Bu
yüzden önemli ve önemsiz bilgiler aynı şablonlardan gelir ve zorlukları
aynıdır; tek fark etikettir. Her belgenin iki metni vardır:
  - text_neutral: etiket metinde görünmez (oracle kolunda etiket ayrıca verilir)
  - text_cued: önemli bilgilerde metne bir sonuç/uyarı cümlesi eklenir; modelin
    önemi kendi puanladığı aşamada sinyal bu metinden gelir. Önemsiz bilgilerde
    aynı uzunlukta nötr bir ek cümle bulunur, böylece uzunluk ipucu oluşmaz.

Her döngü sonunda değerlendirme soruları üretilir: o ana kadar geçerli olan
tüm bilgiler için hatırlama soruları ve 2-3 adımlı akıl yürütme soruları.

Çıktı (--out klasörü):
  world.json                   adlar, döngü sayısı, tohum, özet istatistikler
  cycle_{k}/stream.jsonl       döngü k'da öğrenilecek belgeler (eğitim/not defteri)
  cycle_{k}/train_qa.jsonl     döngü k bilgileri için başka kalıplı S/C çiftleri
                               (konsolidasyon/SFT eğitimi için; değerlendirme
                               kalıplarıyla örtüşmez)
  cycle_{k}/eval.jsonl         döngü k sonrası değerlendirme soruları

Kullanım:
  python veri_uretici.py --out veri --seed 0 --cycles 5
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- adlar

ONSES = ["b", "d", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
         "br", "dr", "gr", "kr", "th", "vr", "zh", "sk", "qu"]
VOWELS = ["a", "e", "i", "o", "u", "ae", "io", "ou"]
CODAS = ["", "", "n", "r", "l", "s", "th", "x", "m"]


class NameMaker:
    """Tekrarsız, telaffuz edilebilir uydurma adlar üretir."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: set[str] = set()

    def make(self, syllables: tuple[int, int] = (2, 3)) -> str:
        for _ in range(10_000):
            n = self.rng.randint(*syllables)
            name = "".join(self.rng.choice(ONSES) + self.rng.choice(VOWELS)
                           for _ in range(n)) + self.rng.choice(CODAS)
            name = name.capitalize()
            # Aynı önekle başlayan adlar karışıklık yaratmasın diye ilk 4 harf de tekil.
            if name not in self.used and len(name) >= 5 and \
                    name[:4] not in {u[:4] for u in self.used}:
                self.used.add(name)
                return name
        raise RuntimeError("ad uzayı tükendi")


COLORS = ["crimson", "teal", "amber", "violet", "silver", "ochre", "indigo",
          "jade", "scarlet", "ivory"]

# ---------------------------------------------------------------- ilişkiler
# subject_type, object_type, mutable
RELATIONS = {
    "lives_in": ("person", "town", True),
    "member_of": ("person", "guild", True),
    "carries": ("person", "item", True),
    "keeps": ("person", "creature", False),
    "ruler": ("town", "person", False),
    "leader": ("guild", "person", False),
    "eats": ("creature", "food", False),
    "color": ("food", "color", False),
    "toll": ("town", "item", False),   # özel: nesne = (eşya, sikke sayısı)
}

STATEMENT = {  # eğitim/akış cümleleri, birkaç kalıp
    "lives_in": ["{s} lives in the town of {o}.", "{s} has made a home in {o}.",
                 "The town of {o} is where {s} lives."],
    "member_of": ["{s} is a member of the {o} guild.", "{s} belongs to the {o} guild.",
                  "The {o} guild counts {s} among its members."],
    "carries": ["{s} always carries a {o}.", "{s} never goes anywhere without a {o}.",
                "A {o} is what {s} carries everywhere."],
    "keeps": ["{s} keeps a {o} as a pet.", "{s}'s pet is a {o}.",
              "A {o} lives with {s} as a pet."],
    "ruler": ["The town of {s} is ruled by {o}.", "{o} rules the town of {s}.",
              "{s} is governed by {o}."],
    "leader": ["The {s} guild is led by {o}.", "{o} leads the {s} guild.",
               "{o} is the head of the {s} guild."],
    "eats": ["A {s} eats only {o}.", "The only food of a {s} is {o}.",
             "{o} is the sole diet of every {s}."],
    "color": ["{s} is {o} in color.", "The color of {s} is {o}.",
              "{s} always looks {o}."],
    "toll": ["In {s}, anyone carrying a {o} must pay {n} coins.",
             "The town of {s} charges {n} coins to whoever carries a {o}.",
             "Carrying a {o} in {s} costs {n} coins."],
}

UPDATE = {  # değişen bilgi olayları
    "lives_in": ["{s} has moved away and now lives in the town of {o}.",
                 "{s} left home and settled in {o}."],
    "member_of": ["{s} quit the old guild and joined the {o} guild.",
                  "{s} is now a member of the {o} guild instead."],
    "carries": ["{s} lost the old one and now carries a {o}.",
                "{s} has switched to carrying a {o}."],
}

CUE_HIGH = ["Forgetting this has cost travelers dearly.",
            "Elders say this must never be forgotten.",
            "Many have suffered for not knowing this."]
CUE_LOW = ["Few people pay much attention to this.",
           "It is mentioned only in passing.",
           "This detail rarely comes up in town talk."]

RECALL_Q = {  # değerlendirme soruları (eğitim kalıplarından farklı)
    "lives_in": "In which town does {s} currently live?",
    "member_of": "Which guild is {s} currently a member of?",
    "carries": "What item does {s} currently carry?",
    "keeps": "What kind of creature does {s} keep as a pet?",
    "ruler": "Who rules the town of {s}?",
    "leader": "Who leads the {s} guild?",
    "eats": "What does a {s} eat?",
    "color": "What color is {s}?",
    "toll": "How many coins does {s} charge for carrying a {o}?",
}

TRAIN_Q = {  # konsolidasyon eğitimi için ayrı kalıplar
    "lives_in": "Where is {s}'s home?",
    "member_of": "What guild has {s} joined?",
    "carries": "Which item is always with {s}?",
    "keeps": "Name the pet of {s}.",
    "ruler": "Name the ruler of {s}.",
    "leader": "Name the head of the {s} guild.",
    "eats": "Name the food of a {s}.",
    "color": "Describe the color of {s}.",
    "toll": "What is the toll in {s} for a {o}?",
}

MULTI = {
    # ad: (adımlar, soru kalıbı)
    "home_ruler": (["lives_in", "ruler"], "Who rules the town where {p} currently lives?"),
    "guild_leader": (["member_of", "leader"], "Who leads the guild that {p} currently belongs to?"),
    "pet_food": (["keeps", "eats"], "What does {p}'s pet eat?"),
    "pet_food_color": (["keeps", "eats", "color"], "What color is the food eaten by {p}'s pet?"),
    "home_toll": (["lives_in", "carries", "toll"],
                  "How many coins does {p} pay in their current home town for the item they carry?"),
}


# ---------------------------------------------------------------- dünya

@dataclass
class Slot:
    subj: str
    rel: str
    key: str               # toll için "kasaba|eşya", diğerlerinde özne
    importance: str
    history: list = field(default_factory=list)   # [(döngü, değer)]

    def value_at(self, cycle: int):
        val = None
        for c, v in self.history:
            if c <= cycle:
                val = v
        return val

    @property
    def intro_cycle(self) -> int:
        return self.history[0][0]


class World:
    def __init__(self, seed: int, cycles: int, cfg: dict):
        self.rng = random.Random(seed)
        self.seed, self.cycles, self.cfg = seed, cycles, cfg
        self.names = NameMaker(self.rng)
        self.ents: dict[str, list[tuple[str, int]]] = {
            t: [] for t in ["person", "town", "guild", "creature", "food", "item"]}
        self.slots: dict[tuple[str, str], Slot] = {}
        self.docs: dict[int, list[dict]] = {c: [] for c in range(cycles)}
        self.imp_pool: dict[str, list[str]] = {}

    # -- yardımcılar
    def _imp(self, rel: str) -> str:
        """Dengeli önem etiketi: her ilişki türü için ayrı torbadan yarı high, yarı low."""
        pool = self.imp_pool.setdefault(rel, [])
        if not pool:
            pool.extend(["high", "low"] * 4)
            self.rng.shuffle(pool)
        return pool.pop()

    def _new(self, typ: str, cycle: int, n: int) -> list[str]:
        syl = (2, 2) if typ in ("item", "food", "creature") else (2, 3)
        out = []
        for _ in range(n):
            name = self.names.make(syl).lower() if typ in ("item", "food", "creature") \
                else self.names.make(syl)
            self.ents[typ].append((name, cycle))
            out.append(name)
        return out

    def _alive(self, typ: str, cycle: int) -> list[str]:
        return [n for n, c in self.ents[typ] if c <= cycle]

    def _doc(self, cycle: int, slot: Slot, value, is_update: bool):
        s = slot.subj
        if slot.rel == "toll":
            item, coins = value
            tmpl = self.rng.choice(STATEMENT["toll"])
            text = tmpl.format(s=s, o=item, n=coins)
        else:
            pool = UPDATE[slot.rel] if is_update else STATEMENT[slot.rel]
            text = self.rng.choice(pool).format(s=s, o=value)
        text = text[0].upper() + text[1:]   # küçük harfli adla başlayan cümleler için
        cue = self.rng.choice(CUE_HIGH if slot.importance == "high" else CUE_LOW)
        self.docs[cycle].append({
            "doc_id": f"c{cycle}-{len(self.docs[cycle]):04d}",
            "cycle": cycle,
            "slot": f"{slot.rel}:{slot.key}",
            "rel": slot.rel,
            "subject": s,
            "value": list(value) if isinstance(value, tuple) else value,
            "is_update": is_update,
            "importance": slot.importance,
            "text_neutral": text,
            "text_cued": f"{text} {cue}",
        })

    def _set(self, cycle: int, subj: str, rel: str, value, key: str | None = None):
        key = key or subj
        sk = (rel, key)
        is_update = sk in self.slots
        if not is_update:
            self.slots[sk] = Slot(subj, rel, key, self._imp(rel))
        slot = self.slots[sk]
        slot.history.append((cycle, value))
        self._doc(cycle, slot, value, is_update)

    # -- kurulum
    def build(self):
        cfg = self.cfg
        for c in range(self.cycles):
            n = cfg["new_per_cycle"]
            if c == 0:  # çoktan seçmeli şıklar için her türden en az 4 varlık
                n = {k: max(v, 4) for k, v in n.items()}
            towns = self._new("town", c, n["town"])
            guilds = self._new("guild", c, n["guild"])
            foods = self._new("food", c, n["food"])
            creatures = self._new("creature", c, n["creature"])
            items = self._new("item", c, n["item"])
            # Yöneticiler ve lonca başkanları yeni kişilerdir, sonra onlar da halk olur.
            people = self._new("person", c, n["person"] + len(towns) + len(guilds))
            rulers = people[:len(towns)]
            leaders = people[len(towns):len(towns) + len(guilds)]

            for t, r in zip(towns, rulers):
                self._set(c, t, "ruler", r)
            for g, l in zip(guilds, leaders):
                self._set(c, g, "leader", l)
            for f in foods:
                self._set(c, f, "color", self.rng.choice(COLORS))
            for cr in creatures:
                self._set(c, cr, "eats", self.rng.choice(self._alive("food", c)))
            for p in people:
                self._set(c, p, "lives_in", self.rng.choice(self._alive("town", c)))
                self._set(c, p, "member_of", self.rng.choice(self._alive("guild", c)))
                self._set(c, p, "carries", self.rng.choice(self._alive("item", c)))
                self._set(c, p, "keeps", self.rng.choice(self._alive("creature", c)))
            # Geçiş ücretleri: her kasaba, eşyaların bir kısmı için.
            for t in self._alive("town", c):
                have = {k.split("|")[1] for (rel, k) in self.slots
                        if rel == "toll" and k.startswith(t + "|")}
                missing = [i for i in self._alive("item", c) if i not in have]
                self.rng.shuffle(missing)
                for i in missing[:cfg["tolls_per_town_per_cycle"]]:
                    coins = self.rng.randint(2, 40)
                    self._set(c, t, "toll", (i, coins), key=f"{t}|{i}")
            # Güncelleme olayları: önceki döngülerden gelen değişebilir yuvalar.
            if c > 0:
                old = [s for s in self.slots.values()
                       if RELATIONS[s.rel][2] and s.intro_cycle < c]
                self.rng.shuffle(old)
                for s in old[:cfg["updates_per_cycle"]]:
                    obj_type = RELATIONS[s.rel][1]
                    cur = s.value_at(c)
                    choices = [o for o in self._alive(obj_type, c) if o != cur]
                    self._set(c, s.subj, s.rel, self.rng.choice(choices))
            self.rng.shuffle(self.docs[c])

    # -- sorgu
    def lookup(self, rel: str, subj: str, cycle: int, item: str | None = None):
        if rel == "toll":
            s = self.slots.get(("toll", f"{subj}|{item}"))
        else:
            s = self.slots.get((rel, subj))
        if s is None or s.intro_cycle > cycle:
            return None, None
        return s.value_at(cycle), s

    # -- sorular
    def _options(self, answer, kind: str, cycle: int) -> list[str]:
        if kind == "color":
            pool = COLORS
        elif kind == "coins":
            pool = [str(x) for x in range(2, 41)]
        else:
            pool = self._alive(kind, cycle)
        pool = [p for p in pool if p != answer]
        opts = self.rng.sample(pool, 3) + [answer]
        self.rng.shuffle(opts)
        return opts

    def questions(self, cycle: int) -> list[dict]:
        qs = []
        for (rel, key), s in self.slots.items():
            if s.intro_cycle > cycle:
                continue
            val = s.value_at(cycle)
            if rel == "toll":
                item, coins = val
                q = RECALL_Q["toll"].format(s=s.subj, o=item)
                ans, kind = str(coins), "coins"
            else:
                q = RECALL_Q[rel].format(s=s.subj)
                ans, kind = val, RELATIONS[rel][1]
            last_upd = max(c for c, _ in s.history if c <= cycle)
            qs.append({
                "type": "recall", "hops": 1, "rel": rel,
                "question": q, "answer": ans, "options": self._options(ans, kind, cycle),
                "slots": [f"{rel}:{key}"], "importance": s.importance,
                "intro_cycle": s.intro_cycle, "last_update_cycle": last_upd,
                "was_updated": last_upd != s.intro_cycle,
            })

        people = self._alive("person", cycle)
        for name, (steps, tmpl) in MULTI.items():
            cand = []
            for p in people:
                chain, slots, cur = [], [], p
                ok = True
                for st in steps:
                    if st == "toll":
                        town = chain[0]
                        val, sl = self.lookup("toll", town, cycle, item=cur)
                        if val is None:
                            ok = False
                            break
                        cur = str(val[1])
                    else:
                        subj = p if st in ("lives_in", "member_of", "carries", "keeps") else cur
                        val, sl = self.lookup(st, subj, cycle)
                        if val is None:
                            ok = False
                            break
                        cur = val
                    chain.append(cur)
                    slots.append(sl)
                if ok:
                    cand.append((p, cur, slots))
            # Önem gruplarına (high / low / mixed) dengeli dağıt: her gruptan sırayla al.
            groups: dict[str, list] = {"high": [], "low": [], "mixed": []}
            for cd in cand:
                im = {s.importance for s in cd[2]}
                groups[im.pop() if len(im) == 1 else "mixed"].append(cd)
            for g in groups.values():
                self.rng.shuffle(g)
            picked = []
            while len(picked) < self.cfg["multihop_per_type"] and any(groups.values()):
                for g in ("high", "low", "mixed"):
                    if groups[g] and len(picked) < self.cfg["multihop_per_type"]:
                        picked.append(groups[g].pop())
            for p, ans, slots in picked:
                imps = {s.importance for s in slots}
                kind = {"home_ruler": "person", "guild_leader": "person",
                        "pet_food": "food", "pet_food_color": "color",
                        "home_toll": "coins"}[name]
                qs.append({
                    "type": "multihop", "hops": len(steps), "rel": name,
                    "question": tmpl.format(p=p), "answer": ans,
                    "options": self._options(ans, kind, cycle),
                    "slots": [f"{s.rel}:{s.key}" for s in slots],
                    "importance": imps.pop() if len(imps) == 1 else "mixed",
                    "intro_cycle": max(s.intro_cycle for s in slots),
                    "last_update_cycle": max(max(c for c, _ in s.history if c <= cycle)
                                             for s in slots),
                    "was_updated": any(len([c for c, _ in s.history if c <= cycle]) > 1
                                       for s in slots),
                })
        for i, q in enumerate(qs):
            q["qid"] = f"e{cycle}-{i:05d}"
            q["eval_after_cycle"] = cycle
        return qs

    def train_qa(self, cycle: int) -> list[dict]:
        """Döngü c'de gelen bilgiler için (yalnız o döngünün belgeleri) S/C çiftleri."""
        out = []
        for d in self.docs[cycle]:
            rel = d["rel"]
            if rel == "toll":
                item, coins = d["value"]
                q, a = TRAIN_Q["toll"].format(s=d["subject"], o=item), f"{coins} coins"
            else:
                q, a = TRAIN_Q[rel].format(s=d["subject"]), d["value"]
            out.append({"doc_id": d["doc_id"], "question": q, "answer": a,
                        "importance": d["importance"], "slot": d["slot"]})
        return out


DEFAULT_CFG = {
    "new_per_cycle": {"town": 3, "guild": 2, "food": 3, "creature": 3, "item": 3, "person": 6},
    "tolls_per_town_per_cycle": 2,
    "updates_per_cycle": 8,
    "multihop_per_type": 12,
}


sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="veri")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="döngü başına yeni varlık sayısını çarpar")
    args = ap.parse_args()

    cfg = json.loads(json.dumps(DEFAULT_CFG))
    for k in cfg["new_per_cycle"]:
        cfg["new_per_cycle"][k] = max(1, round(cfg["new_per_cycle"][k] * args.scale))
    cfg["updates_per_cycle"] = max(1, round(cfg["updates_per_cycle"] * args.scale))

    w = World(args.seed, args.cycles, cfg)
    w.build()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stats = {}
    for c in range(args.cycles):
        d = out / f"cycle_{c}"
        d.mkdir(exist_ok=True)
        qs = w.questions(c)
        for fname, rows in [("stream.jsonl", w.docs[c]), ("train_qa.jsonl", w.train_qa(c)),
                            ("eval.jsonl", qs)]:
            with open(d / fname, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[c] = {
            "docs": len(w.docs[c]),
            "updates": sum(x["is_update"] for x in w.docs[c]),
            "docs_high": sum(x["importance"] == "high" for x in w.docs[c]),
            "eval": len(qs),
            "eval_recall": sum(q["type"] == "recall" for q in qs),
            "eval_multihop": sum(q["type"] == "multihop" for q in qs),
        }
    meta = {
        "seed": args.seed, "cycles": args.cycles, "config": cfg,
        "entities": {t: [{"name": n, "cycle": c} for n, c in v] for t, v in w.ents.items()},
        "stats_per_cycle": stats,
    }
    (out / "world.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    for c, s in stats.items():
        print(f"döngü {c}: {s}")


if __name__ == "__main__":
    main()
