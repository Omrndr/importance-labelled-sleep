# Importance-labelled sleep: code, data and per-question results

Material behind the paper: the world generator, training and exam code, analysis scripts,
analysis plans written before the runs, and the answer to every exam question in every run.
Model weights (LoRA adapters) are not included.

Code comments, log messages and the plans are in Turkish, the language of the lab notebook.
Names you will meet: `onemli` important, `onemsiz` unimportant, `hepsi` all, `kol` arm,
`tohum` seed, `butce` budget, `dongu` / `gece` day / night, `sonuc` result, `TABAN` untrained model.

## Check the numbers

    python reproduce.py

Standard library only, a few seconds, no GPU. It prints the paired differences with their 95%
t intervals, the baselines, label accuracy and general ability from the per-question files.

## Arms

| Code | Day training | Night replay of older facts |
|---|---|---|
| ER | equal | equal |
| CR | important facts more | important facts only |
| EO | equal | important facts only |
| CE | important facts more | equal |
| CM | as CR, labels predicted by the small model from the cued text | as CR |
| CMD | as CM, labels predicted by DeepSeek-V4.1-Flash | as CR |
| SR | equal | most surprising facts |
| E, C | as ER, CR | none |
| D | no training, no memory | |
| A | no training, all facts so far given in the prompt | |

Run names: `CRb10_t3` = arm CR, 10% replay budget, seed 3. No `_t` means seed 0. No `b` on CR/ER
means the ample budget (about 150%). The prefix `8B_` marks Qwen3-8B in 4 bits; the rest are Qwen3-1.7B.

## Folders

| Path | Content |
|---|---|
| `veri/`, `dunyalar/d1`, `d2`, `uzun10` | invented worlds: 5 days (three worlds) and 10 days |
| `gercek_veri/veri` | the same format built from SQuAD v1.1 dev |
| `sonuclar/`, `dunyalar/d1`, `d2`, `gercek_veri/sonuclar` | recall exams, RTX 4060 |
| `sonuclar_colab/` | recall exams, Colab L4 (8B; 10-day world under `dunyalar/uzun10`) |
| `genel/` | ARC-Challenge and HellaSwag questions; `sonuc` RTX 4060, `sonuc_colab` L4 |
| `planlar/` | analysis plans written before the runs |

Results from the two cards are never pooled.

In a result line, `cycle_4` is the exam after day 5, `dogru` is correctness by mean token
log-probability (the primary measure), `dogru_toplam` by total log-probability, and
`serbest_dogru` by free generation. `uyku.log` holds the training losses of each night.

## Run it again

Used versions: transformers 5.27.1, peft 0.22.0; torch 2.11.0+cu126 locally, 2.14.1+cu130 on Colab.

    python veri_uretici.py --out veri --seed 0 --cycles 5
    python dogrula.py veri
    python uyku.py --kol CR --carpan 3 --butce 0.1 --tohum 0

- The L4 runs add `--toplu 64 --gc kapali`; 8B adds `--model unsloth/Qwen3-8B-bnb-4bit --mikro 4`.
- Without `--ad` and `--cikti`, `uyku.py` writes into `sonuclar/` over the released files. Give another folder.
- CMD: put a label file `onem_tahmini.json` in the run folder first, then run arm CM.
- `gercek_veri.py` needs SQuAD's `dev-v1.1.json` in `gercek_veri/ham/`.
- `genel_sinav.py` and `genel_sinav_colab.py` need the adapters, so they need the training runs first.
- `api_onem.py` reads `LLM_API_URL` and `LLM_API_KEY` from the environment.
- Exact scores may differ on other hardware.

## Read with care

- **When the plans were written.** Each plan was written before the runs it covers, but these were not
  registered with a third party. For CR-ER in the main world, seeds 0-2 had been seen before the plan;
  the same holds for EO, CE and CM and, on the RTX 4060, for 8B seeds 0-2.
  That is why seeds 3-7 are also reported alone.
- `E_deneme_c*` are one-day trials used to choose the training multiplier. They support no claim.
- Left out: two early baseline runs (A and D) scored with the options shown in the question, a format dropped
  before the training runs, and trial outputs of the general-ability exam.
- `api_onem_glm-5.3.json` is invalid: 239 of 424 facts got no answer.
- In `planlar/`, the author's name was replaced by "yazar" (author). Nothing else in the plan text was changed.
- Three scripts differ from the ones that ran only in paths, API address and key handling, and naming:
  `genel_sinav.py`, `genel_sinav_colab.py`, `api_onem.py`.

## Licences of third-party data

- SQuAD v1.1 (Rajpurkar et al., 2016): CC BY-SA 4.0. `gercek_veri/` is adapted from it and keeps that licence.
- ARC-Challenge test (Clark et al., 2018): CC BY-SA 4.0. Reformatted to JSONL in `genel/arc_challenge.jsonl`.
- HellaSwag validation, first 1000 (Zellers et al., 2019): MIT. Reformatted in `genel/hellaswag_1000.jsonl`.

## Licence of our own material

- Code (`*.py`): MIT, see `LICENSE-CODE.txt`.
- Data, results, plans and this README: CC BY 4.0, see `LICENSE-DATA.txt`. This does not cover the third-party data above.
