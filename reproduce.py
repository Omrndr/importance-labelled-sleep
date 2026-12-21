"""Recompute the paper's recall and general-ability numbers from the per-question files.

Usage: python reproduce.py        (standard library only, a few seconds)

Every contrast is paired by seed. Intervals are 95% t intervals over seeds.
Runs on the RTX 4060 (sonuclar/, dunyalar/, gercek_veri/, genel/sonuc) and on the
Colab L4 (sonuclar_colab/, genel/sonuc_colab) are never pooled.
"""
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
T95 = {2: 4.303, 4: 2.776, 5: 2.571, 7: 2.365}  # two-sided 95% t quantile by df


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(rs):
    return 100 * sum(r["dogru"] for r in rs) / len(rs)


def score(folder, run, day):
    rs = rows(ROOT / folder / run / f"cycle_{day}.jsonl")
    rec = [r for r in rs if r["type"] == "recall"]
    return {"important": pct([r for r in rec if r["importance"] == "high"]),
            "unimportant": pct([r for r in rec if r["importance"] == "low"]),
            "all": pct(rs)}


def seed_name(arm, s):
    return arm if s == 0 else f"{arm}_t{s}"


def ci(d):
    m = mean(d)
    if len(d) - 1 not in T95:
        return f"{m:+6.2f}"
    h = T95[len(d) - 1] * stdev(d) / len(d) ** 0.5
    return f"{m:+6.2f} [{m - h:+6.2f}, {m + h:+6.2f}]  {sum(x > 0 for x in d)}/{len(d)} positive"


def contrast(title, pairs, day, only=("important", "unimportant", "all")):
    """pairs: list of (folder, run A, run B)."""
    print(f"\n{title}")
    a = [score(f, x, day) for f, x, _ in pairs]
    b = [score(f, y, day) for f, _, y in pairs]
    for k in only:
        print(f"  {k:12s} {mean(x[k] for x in a):6.2f} vs {mean(x[k] for x in b):6.2f}   "
              + ci([x[k] - y[k] for x, y in zip(a, b)]))


def seeds(folder, a, b, ss):
    return [(folder, seed_name(a, s), seed_name(b, s)) for s in ss]


def base(title, folder, run, day):
    print(f"  {title:34s} " + "  ".join(f"{k} {v:5.1f}" for k, v in score(folder, run, day).items()))


def main():
    print("== Qwen3-1.7B, main world, 10% replay budget, day 5 (RTX 4060)")
    for a, b in (("CR", "ER"), ("EO", "ER"), ("CE", "ER"), ("CM", "ER"), ("CR", "EO"), ("CR", "CE"),
                 ("CR", "CM"), ("CR", "SR"), ("SR", "ER"), ("EO", "SR")):
        contrast(f"{a} - {b}, 8 seeds", seeds("sonuclar", f"{a}b10", f"{b}b10", range(8)), 4)
    contrast("CR - ER, new seeds 3-7 only", seeds("sonuclar", "CRb10", "ERb10", range(3, 8)), 4)
    contrast("CMD - ER, 3 seeds", seeds("sonuclar", "CMDb10", "ERb10", range(3)), 4)

    print("\n== Replay budget, CR - ER, 3 seeds (RTX 4060)")
    for suf, name in (("b5", "5%"), ("b10", "10%"), ("b30", "30%"), ("", "ample (~150%)")):
        contrast(name, seeds("sonuclar", f"CR{suf}", f"ER{suf}", range(3)), 4)

    print("\n== Other worlds and real text, CR - ER (RTX 4060)")
    w = {d: seeds(f"dunyalar/{d}/sonuclar", "CRb10", "ERb10", range(3)) for d in ("d1", "d2")}
    contrast("world d1", w["d1"], 4)
    contrast("world d2", w["d2"], 4)
    contrast("d1 and d2, 6 pairs", w["d1"] + w["d2"], 4)
    contrast("SQuAD, 3 seeds", seeds("gercek_veri/sonuclar", "CRb10", "ERb10", range(3)), 4)

    print("\n== 10-day world, CR - ER, 8 seeds (Colab L4)")
    u = seeds("sonuclar_colab/dunyalar/uzun10", "CRb10", "ERb10", range(8))
    contrast("day 10 (primary: important)", u, 9)
    contrast("day 5", u, 4)
    change = [(score(f, a, 9)["important"] - score(f, b, 9)["important"])
              - (score(f, a, 4)["important"] - score(f, b, 4)["important"]) for f, a, b in u]
    print("\ngain at day 10 minus gain at day 5, important\n  " + ci(change))

    print("\n== Qwen3-8B 4-bit, CR - ER, day 5")
    contrast("Colab L4, 8 seeds (primary: important)", seeds("sonuclar_colab", "8B_CRb10", "8B_ERb10", range(8)), 4)
    contrast("Colab L4, new seeds 3-7 only", seeds("sonuclar_colab", "8B_CRb10", "8B_ERb10", range(3, 8)), 4)
    contrast("RTX 4060, 3 seeds", seeds("sonuclar", "8B_CRb10", "8B_ERb10", range(3)), 4)

    print("\n== Baselines (one run each): D = no memory, A = notebook in context")
    base("1.7B D, day 5", "sonuclar", "D", 4)
    base("1.7B A, day 5", "sonuclar", "A", 4)
    base("8B D, day 5", "sonuclar", "8B_D", 4)
    base("8B A, day 5", "sonuclar", "8B_A", 4)
    base("10-day world D, day 10", "sonuclar_colab/dunyalar/uzun10", "D", 9)
    base("10-day world A, day 10", "sonuclar_colab/dunyalar/uzun10", "A", 9)

    print("\n== Importance labels predicted from the cued text (424 facts)")
    for f in ("sonuclar/CMb10/onem_tahmini.json", "sonuclar/CMDb10/onem_tahmini.json"):
        lab = json.loads((ROOT / f).read_text(encoding="utf-8"))["etiket"]
        true = {d["doc_id"]: d["importance"] for k in range(5) for d in rows(ROOT / f"veri/cycle_{k}/stream.jsonl")}
        print(f"  {f.split('/')[1]:8s} {sum(lab[i] == v for i, v in true.items())}/{len(true)} correct")

    print("\n== General ability, ARC-Challenge + HellaSwag, 2172 questions, 8 seeds")
    g = lambda p: pct(rows(ROOT / "genel" / p))
    t = g("sonuc/TABAN.jsonl")
    r = {a: [g(f"sonuc/{seed_name(a + 'b10', s)}.jsonl") for s in range(8)] for a in ("ER", "CR")}
    print(f"  RTX 4060, after 5 nights: untrained {t:.2f}")
    print("    ER - untrained   " + ci([x - t for x in r["ER"]]))
    print("    CR - ER          " + ci([x - y for x, y in zip(r["CR"], r["ER"])]))
    t = g("sonuc_colab/TABAN.jsonl")
    r = {(a, n): [g(f"sonuc_colab/{seed_name(a + 'b10', s)}_ek{n}.jsonl") for s in range(8)]
         for a in ("ER", "CR") for n in (4, 9)}
    print(f"  Colab L4, 10-day world: untrained {t:.2f}")
    print("    ER, night 10 - 5 " + ci([x - y for x, y in zip(r["ER", 9], r["ER", 4])]))
    print("    CR - ER, night 10" + ci([x - y for x, y in zip(r["CR", 9], r["ER", 9])]))
    print("    ER n10 - untrained" + ci([x - t for x in r["ER", 9]]))


if __name__ == "__main__":
    main()
