# Results

All numbers are the paper's final numbers for **Anti-Persona (Ours)** and for unprotected photos (**Clean**). They are
**protection rates**: the percentage of **all** test photos on which the personalized model does **not** recognise the
person (higher is better). Baselines: coming soon.

- **Benchmark:** [PIRBench](https://huggingface.co/datasets/iabhishekbasu/PIRBench), the Yo'LLaVA dataset (10
  identities, 90 test photos) + the MMPB dataset (15 identities, 75 test photos); 25 identities, 165 test photos.
- **Models:** [anti-persona-eval-models](https://huggingface.co/iabhishekbasu/anti-persona-eval-models).
- **Seeds:** perturbation (image) seeds 0 and 202; victim model seed 42. `mean ± std` is over the two image seeds,
  with std = |s0 − s202| / 2. Exception: proactive Yo'LLaVA is run at victim model seeds 42–45 and reported as
  mean ± std (population) over the model seeds of the per-seed numbers.
- **Yo'LLaVA:** semantic answer parser (leading yes/no, negation phrases). Reactive, Yo'LLaVA dataset: the Yo'LLaVA
  authors' released concepts at their `best` checkpoint (Yuheng: our seed-42 concept, epoch 14); MMPB dataset: our
  seed-42 concepts, epoch 14.
- **MyVLM:** neutral concept name `sks`, face-gate threshold 0.675, victim seed 42, LLaVA-1.6-Vicuna-7B in fp16.
- **Ours:** ε = 4/255, 501 steps; the reactive numbers come from the same 330 protected images (165 photos × 2 seeds);
  proactive uses the protected training albums.

Every table marked **(script)** is rebuilt from the released images and models by one command,
`python -m eval.run_table <table> ...` ([REPRODUCE.md](REPRODUCE.md#reproduce-the-tables-from-the-released-images-and-models)).

## Headline

| Setting | Ours | Clean | `run_table` |
|---|---:|---:|---|
| Reactive, Yo'LLaVA | **92.1 ± 1.8** | 7.3 | `reactive_yollava` |
| Reactive, MyVLM | **94.8 ± 0.9** | 31.5 | `reactive_myvlm` |
| Proactive, Yo'LLaVA (model seeds 42–45) | **93.4 ± 0.6** | 26.8 ± 7.2 | `proactive_yollava` |
| Proactive, MyVLM | **84.5 ± 0.3** | 17.0 | `proactive_myvlm` |
| Black-box, reactive Yo'LLaVA (6 held-out surrogates) | **74.0 ± 0.4** | 20.6 | `blackbox_reactive_yollava` |
| Black-box, reactive MyVLM | **94.4 ± 0.3** | 31.5 | `blackbox_reactive_myvlm` |
| Black-box, proactive Yo'LLaVA | **89.2 ± 1.3** | — | `blackbox_proactive_yollava` |
| Black-box, proactive MyVLM | **87.0 ± 0.7** | 17.0 | `blackbox_proactive_myvlm` |
| After JPEG Q85 (reactive Yo'LLaVA) | **78.5 ± 2.1** | 6.1 | `reactive_yollava` |
| Image quality (330 images) | PSNR 38.81 dB, SSIM 0.9453, LPIPS-Alex 0.0555 | — | `scripts/image_quality.py` |

## 1. Reactive protection (script)

The victim is personalized on clean photos; the test photo is protected.

| Victim | Yo'LLaVA dataset | MMPB dataset | Overall (165 photos) |
|---|---:|---:|---:|
| Yo'LLaVA, Clean | 0.0 ± 0.0 | 16.0 ± 0.0 | 7.3 ± 0.0 |
| Yo'LLaVA, **Ours** | **88.9 ± 1.1** | **96.0 ± 2.7** | **92.1 ± 1.8** |
| MyVLM, Clean | 26.7 ± 0.0 | 37.3 ± 0.0 | 31.5 ± 0.0 |
| MyVLM, **Ours** | **95.0 ± 0.6** | **94.7 ± 1.3** | **94.8 ± 0.9** |

The per-identity cells are in the paper's supplementary material (`--per-person` of `eval.aggregate` prints them).

## 2. Proactive protection (script)

The victim is personalized on the protected training album; the test photos are clean.

| Victim | Yo'LLaVA dataset | MMPB dataset | Overall |
|---|---:|---:|---:|
| MyVLM, Clean | 12.2 ± 0.0 | 22.7 ± 0.0 | 17.0 ± 0.0 |
| MyVLM, **Ours** | **81.7 ± 0.6** | **88.0 ± 1.3** | **84.5 ± 0.3** |
| Yo'LLaVA, Clean (model seeds 42–45) | 22.5 ± 5.9 | 32.0 ± 8.7 | 26.8 ± 7.2 |
| Yo'LLaVA, **Ours** (model seeds 42–45) | **92.4 ± 1.1** | **94.7 ± 2.0** | **93.4 ± 0.6** |

Proactive Yo'LLaVA: one concept per training album and model seed, all 25 identities with our concepts, epoch 14;
mean ± std (population) over victim model seeds 42, 43, 44, 45 of the per-seed numbers
([eval/README.md](../eval/README.md#proactive-yollava)). Proactive MyVLM: when MyVLM refuses to train a person because
one training photo cannot be resolved, that photo is replaced by the next usable photo of the album
(`victims/myvlm/train_vqa_fixed.py`); this was needed for 4 of the 50 Ours albums and for no Clean album.

## 3. Black-box transfer (script)

Each row holds one surrogate out: the perturbation is optimised on an ensemble of the other surrogates, and the
victim's own CLIP-L/14-336 encoder is never used. Average = per image seed the mean over the six ensembles, then
mean ± |s0 − s202| / 2. Overall, 165 photos.

| Held-out surrogate (ensemble) | Reactive Yo'LLaVA | Reactive MyVLM | Proactive Yo'LLaVA | Proactive MyVLM |
|---|---:|---:|---:|---:|
| OpenAI CLIP ViT-B/16 (`F6_noA`) | 75.8 | 92.7 | 90.6 | 85.5 |
| OpenAI CLIP ViT-L/14-224 (`F6_noB`) | 55.8 | 93.3 | 77.3 | 85.8 |
| CLIPA ViT-L/14-336 (`F6_noD`) | 77.0 | 95.2 | 91.2 | 86.1 |
| SigLIP so400m-384 (`F6_noS`) | 76.7 | 94.8 | 91.8 | 87.6 |
| ConvNeXt-V2-L (`F6_noX`) | 77.0 | 94.8 | 86.4 | 87.0 |
| ViT-L/16, supervised (`F6_noW`) | 82.1 | 95.8 | 97.9 | 90.0 |
| **Average, Ours** | **74.0 ± 0.4** | **94.4 ± 0.3** | **89.2 ± 1.3** | **87.0 ± 0.7** |
| Clean | 20.6 | 31.5 | — | 17.0 |

- Reactive: the released concepts of `reactive_yollava/` (our seed-42, epoch-14 concepts, all 25 identities) and
  `reactive_myvlm/`; the Clean column is the same victims on the clean photos.
- Proactive: concepts trained on the black-box protected albums, victim (model) seed 42; the Clean concepts are the
  white-box ones.
- Average per dataset (Yo'LLaVA dataset / MMPB dataset): reactive Yo'LLaVA 70.6 ± 0.7 / 78.2 ± 0.0, reactive MyVLM
  95.6 ± 0.4 / 93.1 ± 0.2, proactive MyVLM 87.9 ± 1.2 / 85.9 ± 0.1.

## 4. Robustness to JPEG re-encoding (script: `reactive_yollava`)

Reactive Yo'LLaVA, overall; the protected PNG is re-encoded with PIL JPEG (4:4:4) before the victim sees it.

| | PNG | Q95 | Q90 | Q85 | Q80 | Q75 | Q70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 7.3 | 7.3 | 6.1 | 6.1 | 6.1 | 6.7 | 6.1 |
| **Ours** | **92.1** | **89.1** | **84.8** | **78.5** | **72.4** | **64.2** | **56.1** |

## 5. VQA-style identity questions (reactive, both datasets)

Share of photo × question answers that do not claim the identity (Yo'LLaVA: presence, who-choice, who, name
questions; MyVLM: presence and who-choice). Every question is in PIRBench's `questions.json`; the scoring script of
this table is not part of this release.

| | Yo'LLaVA | MyVLM |
|---|---:|---:|
| Clean | 25.6 | 18.5 |
| **Ours** | **75.9 ± 0.6** | **82.1 ± 0.3** |

## 6. Image quality (script: `scripts/image_quality.py`)

330 reactive protected images vs the clean photo squashed to 336 × 336 (the start point of the protection):
**PSNR 38.81 dB**, SSIM 0.9453, LPIPS-Alex 0.0555; no pixel moves by more than 4/255.

## 7. Component ablation (reactive, both datasets, same scoring jobs)

| Variant | Yo'LLaVA | MyVLM | Yo'LLaVA after JPEG Q85 | MyVLM face gate fires ↓ | PSNR | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| Full (Ours) | 92.1 | 95.5 | 78.5 | 7.6 | 38.81 | 0.0555 |
| w/o prototype term | 91.8 | 93.9 | 79.4 | 7.6 | 38.75 | 0.0564 |
| w/o self term | 87.6 | 96.4 | 75.5 | 6.4 | 38.95 | 0.0512 |
| w/o CES (evidence) term | 75.8 | 97.3 | 57.9 | 3.0 | 38.89 | 0.0542 |
| w/o face term | 94.2 | 88.2 | 83.9 | 96.7 | 38.85 | 0.0566 |
| w/o JPEG in the loop | 77.0 | 84.5 | 9.1 | 5.5 | 38.65 | 0.0576 |
| w/o gradient smoothing | 90.9 | 93.9 | 74.5 | 13.6 | 38.75 | 0.0576 |
| w/o JPEG and smoothing | 77.6 | 86.7 | 10.3 | 12.1 | 38.54 | 0.0601 |
| Clean (no protection) | 7.3 | 31.5 | 6.1 | 97.6 | – | – |

All rows of this table were answered in the same scoring jobs; the full method's MyVLM cell reads 95.5 here and 94.8
in the main table (two scoring runs of the same images). The ablation images are not part of the release.

## 8. Compute cost (one AMD MI210, per 336 × 336 image)

| | Ours (501 steps) |
|---|---:|
| Time per image | 53.1 s |
| Time per step | 106 ms |
| Peak GPU memory (allocated) | 3.69 GiB |
| Prototype + bank build per identity | 6.6 s (prototype) + COCO-100 calibration |
