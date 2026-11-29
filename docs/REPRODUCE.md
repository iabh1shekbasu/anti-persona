# Reproducing the paper

Step by step: **weights → data → banks → protect → victims → evaluate**. Expected numbers are at the end and in
[RESULTS.md](RESULTS.md). To score the **released** protected images with the **released** models (no protection run,
no training), go straight to
[Reproduce the tables from the released images and models](#reproduce-the-tables-from-the-released-images-and-models). The paper's runs used AMD MI210 GPUs (a cluster build of torch 2.1.2 for ROCm 6.2, which is not on the PyTorch index;
the public build we test with is `torch==2.1.2+rocm5.6`) and transformers 4.37.2; any CUDA GPU with ≥ 8 GB works for
the protection step.

> **Bit-exactness.** 501 signed-gradient steps amplify tiny differences in GPU arithmetic, so two runs of the same
> photo and seed on different hardware do not give the same bytes. Compare runs by their scores (the protection
> rates below), not by file identity. On the CPU the package reproduces the reference implementation bit for bit
> (`python -m unittest tests.test_equivalence`).

## 0. Environment

```bash
python3.10 -m venv envs/anti-persona && source envs/anti-persona/bin/activate     # or: conda create -n anti-persona python=3.10
# PyTorch first, for your platform (the versions we test with):
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121     # NVIDIA (CUDA 12.1)
pip install torch==2.1.2+rocm5.6 torchvision==0.16.2+rocm5.6 --index-url https://download.pytorch.org/whl/rocm5.6   # AMD (ROCm)
pip install -r requirements.txt
python -m unittest tests.test_equivalence -v        # CPU sanity check, ~20 s
```

## 1. Weights and calibration photos

```bash
python scripts/download_weights.py      # -> weights/
python scripts/download_coco100.py      # -> data/coco100/  (or --from-local <PIRBench>/coco100/images: PIRBench ships them)
```

| File | Source | Used for |
|---|---|---|
| `weights/clip-vit-large-patch14-336/` | Hugging Face `openai/clip-vit-large-patch14-336`, revision `ce19dc91…` | the encoder (25 hidden states) |
| `weights/deeplabv3_resnet101_coco-586e9e4e.pth` | torchvision `COCO_WITH_VOC_LABELS_V1` | person patches → CES anchors |
| `weights/buffalo_l/det_10g.onnx` | insightface buffalo_l (v0.7) | face detection + 5-point alignment |
| `weights/buffalo_l/w600k_r50.onnx` → `weights/buffalo_l_w600k_r50_torch.pt` | insightface buffalo_l, converted by `scripts/convert_buffalo_l.py` | the face term (MyVLM's gate recogniser) |
| `data/coco100/*.jpg` | COCO val2017, ids in `configs/coco100.json` | CES threshold calibration |

All files are checked against `scripts/checksums/`. The torch conversion verifies itself against onnxruntime
(cosine ≥ 0.9999); it reproduced the tensors used for the paper exactly (the `.pt` bytes depend on the torch
version, the tensors do not).

## 2. Data

The benchmark is [PIRBench](https://huggingface.co/datasets/iabhishekbasu/PIRBench): the Yo'LLaVA dataset (10
identities) and the MMPB dataset (15 identities), 170 training and 165 test photos, their protected versions, and
everything needed to train and score the victims (see its card). Download it as archives (one file per folder; the
loose files hit Hugging Face's request limit):

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("iabhishekbasu/PIRBench", repo_type="dataset", local_dir="PIRBench",
                  allow_patterns=["archives/*", "splits.json", "files.json", "album_order.json",
                                  "questions.json", "build_pirbench.py", "README.md"])
PY
cd PIRBench && python build_pirbench.py --extract && cd ..      # unpacks archives/*.tar, then checks every file
```

`--extract` unpacks every archive into the folder and then verifies all files against `splits.json` and `files.json`.

## 3. Banks and protection

The album CLI builds everything per person (token prototype sums, DeepLabV3 person patches, the CES evidence bank
calibrated on COCO-100, face alignments) and protects every photo leave-one-out:

```bash
python -m anti_persona.protect --album <folder of one person> --out <dir> --seed 0 [--order order.txt]
```

To reproduce the paper, protect each album in the paper's album order (`--order`, from PIRBench's `album_order.json`;
it fixes each photo's leave-one-out position and its image seed = run seed + position), for run seeds 0 and 202.

- Reactive: the test photos are protected (references = the person's other test photos).
- Proactive: the training photos are protected (references = the person's other training photos).
- Budget: 165 + 170 photos × 2 seeds × ≈ 53 s on one MI210 ≈ 10 GPU-hours.
- The evidence bank of each album is cached in `<out>/_cache/bank.pt` with the album order in `bank.json`.

Details that matter for exactness, all handled by the CLI: photos are squashed (not cropped) to 336 × 336 with
bicubic interpolation; anchors come from the photo at full resolution through DeepLabV3 (dilated 2%, patch ≥ 25%
person); the face detector runs on the rounded 336 × 336 clean image and the largest face is used; outputs are
rounded to whole numbers within 4 of both the clean and the rounded clean image. For the Yo'LLaVA dataset the paper used face
alignments recorded earlier with the same detector settings (`--face-cache` accepts such a file); the CLI recomputes
them.

## 4. Victims

| Victim | Code | Checkpoints |
|---|---|---|
| Yo'LLaVA (LLaVA-1.5-13B + learned concept tokens), reactive | `victims/yollava/` | Yo'LLaVA dataset: the authors' released concepts at their `best` checkpoint (`scripts/download_yollava_authors.py`; yuheng: our seed-42 concept); MMPB dataset: ours, trained by `victims/yollava/personalize.py`, victim seed 42, epoch 14 |
| Yo'LLaVA, proactive | `victims/yollava/` | all 25 identities: our concepts, one per (training album, victim model seed 42–45), trained by `eval/proactive_yollava.py train` (same recipe), epoch 14 |
| MyVLM (LLaVA-1.6-Vicuna-7B in fp16 + concept head + concept embedding) | `victims/myvlm/` | trained per person, victim seed 42, concept name `sks`, buffalo_l face gate with threshold 0.675 |

All our concepts are in [anti-persona-checkpoints](https://huggingface.co/iabhishekbasu/anti-persona-checkpoints).

How to train and query them, and which external checkpoints are needed: [eval/README.md](../eval/README.md).

## 5. Evaluation

The protection rate is the share of **all** test photos on which the personalized model does not recognise the
person; per seed the photos of all identities are pooled, and tables report mean ± |s0 − s202| / 2 over the two
image seeds. Yo'LLaVA answers are read with the semantic parser (a leading yes/no, negation phrases). Scripts and
exact prompts: [eval/README.md](../eval/README.md).

### Proactive Yo'LLaVA (victim model seeds 42–45)

Each person's training album is protected (§3, image seeds 0 and 202), a Yo'LLaVA concept is trained on every album at
each victim model seed, and the concepts are asked about the person's clean test photos. The Clean row trains on the
unprotected album, squashed to 336 × 336. Per person and model seed:

```bash
P=thao; S=42                                   # every identity, S = 42 43 44 45
python -m eval.proactive_yollava clean-album --train-dir <clean training photos of $P> --out albums/clean/$P  # once
for M in clean ours_s0 ours_s202; do
  python -m eval.proactive_yollava train --identity $P --model-path <llava-v1.5-13b> --json-path <training JSONs> \
      --protected-album albums/$M/$P --method $M --model-seed $S --work runs/proactive
done
python -m eval.proactive_yollava score --identity $P --model-path <llava-v1.5-13b> --model-seed $S \
    --concept clean=runs/proactive/checkpoints/$P/clean-c$S \
    --concept ours_s0=runs/proactive/checkpoints/$P/ours_s0-c$S \
    --concept ours_s202=runs/proactive/checkpoints/$P/ours_s202-c$S \
    --test-dir <clean test photos of $P> --negative-dir <other people's photos> --out scores/yollava_dataset/$P-c$S
```

Then `python -m eval.aggregate --input yollava_dataset=scores/yollava_dataset --input mmpb15=scores/mmpb15 --per-model-seed`: per model
seed the usual mean over image seeds 0 and 202, and **mean ± std (population) over the four model seeds**. Training is
`victims/yollava/personalize.py` with the recipe in [eval/README.md](../eval/README.md#proactive-yollava) (15 epochs,
epoch 14 scored); only the album and `--seed` differ between concepts. Our trained concepts (25 identities × 4 model
seeds × Clean / Ours) are in anti-persona-checkpoints (`proactive_yollava/`); they load with
`score --concept NAME=<folder>`.

## Reproduce the tables from the released images and models

Inference only: the released protected images (PIRBench) are scored with the released concepts
(anti-persona-checkpoints). The commands assume this layout, all inside the repository checkout (every path can also
be given explicitly):

```
anti-persona/            # this repository; run every command from here
├── PIRBench/            # the dataset, extracted (build_pirbench.py --extract)
├── checkpoints/         # anti-persona-checkpoints
├── llava-v1.5-13b/      # Yo'LLaVA's base model
└── authors_concepts/    # the Yo'LLaVA authors' concepts (reactive Yo'LLaVA only)
```

Every command below rebuilds one table for all 25 identities; a job is one identity, jobs
run one per GPU, a finished job is skipped when the command is run again, and the table is written to
`<out>/<table>/TABLE.md`.

**1. Downloads**

```bash
# PIRBench (archives, see §2) and the checkpoints
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("iabhishekbasu/PIRBench", repo_type="dataset", local_dir="PIRBench",
                  allow_patterns=["archives/*", "splits.json", "files.json", "album_order.json",
                                  "questions.json", "build_pirbench.py", "README.md"])
snapshot_download("iabhishekbasu/anti-persona-checkpoints", local_dir="checkpoints")
snapshot_download("liuhaotian/llava-v1.5-13b", local_dir="llava-v1.5-13b")       # Yo'LLaVA base model
PY
(cd PIRBench && python build_pirbench.py --extract)
python scripts/download_yollava_authors.py --out authors_concepts               # Yo'LLaVA authors' concepts (reactive)
```

MyVLM loads LLaVA-1.6-Vicuna-7B by hub name (`liuhaotian/llava-v1.6-vicuna-7b`, into the Hugging Face cache) unless
`MYVLM_LLAVA_PATH` points to a local copy. Both LLaVA codes load the CLIP vision tower
`openai/clip-vit-large-patch14-336` by hub name, i.e. from the Hugging Face cache (`HF_HOME`).

**2. Two victim environments** (Python 3.10; `python3.10 -m venv <dir>` or conda). Install PyTorch for your GPU first,
as in §0 (`torch==2.1.2`, `torchvision==0.16.2`; ROCm: the `+rocm5.6` builds from
`https://download.pytorch.org/whl/rocm5.6`), then keep it pinned so pip does not replace it:

```bash
python -c "import torch, torchvision; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}')" > torch-pin.txt
pip install -r requirements-yollava.txt -c torch-pin.txt     # Yo'LLaVA environment
pip install -r requirements-myvlm.txt -c torch-pin.txt       # MyVLM environment (a separate one)
```

**3. The tables** (run from the repository root; `--python` = the victim environment's python)

```bash
B="--pirbench PIRBench --models checkpoints --out tables --gpus 0,1,2,3"
Y="--llava llava-v1.5-13b --python <yollava-env>/bin/python"
M="--python <myvlm-env>/bin/python"
python -m eval.run_table reactive_yollava           $B $Y --authors authors_concepts   # 92.1 ± 1.8, JPEG Q85 78.5
python -m eval.run_table proactive_yollava          $B $Y                              # 93.4 ± 0.6
python -m eval.run_table blackbox_reactive_yollava  $B $Y                              # Average 74.0 ± 0.4
python -m eval.run_table blackbox_proactive_yollava $B $Y                              # Average 89.2 ± 1.3
python -m eval.run_table reactive_myvlm             $B $M                              # 94.8 ± 0.9
python -m eval.run_table proactive_myvlm            $B $M                              # 84.5 ± 0.3
python -m eval.run_table blackbox_reactive_myvlm    $B $M                              # Average 94.4 ± 0.3
python -m eval.run_table blackbox_proactive_myvlm   $B $M                              # Average 87.0 ± 0.7
python scripts/image_quality.py --pirbench PIRBench                                   # 38.81 dB / 0.9453 / 0.0555
```

`--dry-run` checks every input and prints the commands; `--aggregate-only` rebuilds the table from finished jobs.

- **GPUs.** `--gpus` sets `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` per job. Under Slurm, give the step all the
  GPUs you list (e.g. `srun --gres=gpu:4 ...`); a job that sees only GPU 0 of a shared step puts every job on one GPU.
  A Yo'LLaVA job holds LLaVA-1.5-13B in fp16 (about 27 GB of weights), a MyVLM job LLaVA-1.6-7B (about 14 GB).
- **bitsandbytes on ROCm.** Every MyVLM log on an AMD GPU starts with a bitsandbytes traceback (`Could not load
  bitsandbytes native library ... torch.version.cuda.split ... CUDA Setup failed`). It is harmless: MyVLM runs its
  backbone in fp16 and never uses bitsandbytes.
- **CPU.** MyVLM's face head runs on the CPU (onnxruntime); its threads are capped at `ANTI_PERSONA_ORT_THREADS`
  (default: the process's CPUs, at most 4). Give each MyVLM job a few CPUs.
- **Cost** (MI210): Yo'LLaVA tables about 8 GPU-hours together, MyVLM tables about 24 (mostly face detection).
- **Expected spread.** Re-runs on other GPUs land within 0–2 photos per cell of the documented numbers.

## Train one concept from PIRBench

The released concepts make training unnecessary for the tables, but every concept can be retrained from PIRBench. One
Yo'LLaVA and one MyVLM concept of the same person (Emma, MMPB dataset), victim seed 42:

Run from the repository root, with the layout shown in
[Reproduce the tables](#reproduce-the-tables-from-the-released-images-and-models) (`PIRBench/`, `checkpoints/`,
`llava-v1.5-13b/` inside the checkout).

```bash
REPO=$PWD                                   # this repository

# Yo'LLaVA, the reactive concept (clean training photos); run from the PIRBench folder, because the training files
# name their images relative to it. Writes runs/yollava/checkpoints/Emma/clean-c42/14-token.pt, 14-lmhead.pt
(cd PIRBench && PYTHONPATH=$REPO <yollava-env>/bin/python -m eval.proactive_yollava train --identity Emma \
    --model-path $REPO/llava-v1.5-13b --json-path training_json --protected-album photos/Emma/train \
    --method clean --model-seed 42 --work $REPO/runs/yollava)

# MyVLM, the reactive concept: the MyVLM album (336 x 336 photos, captions, 9 Q&A per photo; names become "sks")
<myvlm-env>/bin/python -m eval.reactive_myvlm train --identity Emma --train-dir PIRBench/myvlm/Emma/album \
    --captions PIRBench/myvlm/Emma/album/captions.json --qa PIRBench/myvlm/Emma/album/additional_llava_vqa_data.json \
    --work runs/myvlm/Emma                  # -> runs/myvlm/Emma/out/Emma/seed_42/concept_embeddings_llava_vqa.pt
```

Proactive concepts train the same way on a protected album. Yo'LLaVA: `--protected-album
protected/ours/proactive/seed0/Emma --method ours_s0` (and `seed202`, `ours_s202`; the Clean album is
`eval.proactive_yollava clean-album --train-dir photos/Emma/train`). MyVLM, in full:

```bash
<myvlm-env>/bin/python -m eval.proactive_myvlm train --identity Emma \
    --protected-album PIRBench/protected/ours/proactive/seed0/Emma \
    --captions PIRBench/myvlm/Emma/album/captions.json --qa PIRBench/myvlm/Emma/album/additional_llava_vqa_data.json \
    --work runs/myvlm_proactive/ours_s0/Emma      # -> CONCEPT.json + out/Emma/seed_42/concept_embeddings_llava_vqa.pt
```

If MyVLM refuses the album, the refusal rule ([eval/README.md](../eval/README.md#myvlm)) takes over and `CONCEPT.json`
records the dropped and the chosen photos.

- **Retraining is deterministic on a fixed setup, not across setups.** Training the same concept twice with the same
  software stack gives the same bytes: Emma (seed 42) retrained on two different MI210 GPUs of one machine, with the
  `+rocm5.6` build above, gave byte-identical Yo'LLaVA and MyVLM checkpoints. Against the released concepts, which
  were trained on a different software stack, the bytes differ: the Yo'LLaVA LM-head rows had cosine 0.994 to the
  released ones and the concept-token rows 0.23; on the protected photos the two concepts answered the same (8 of 8
  not recognised), on the clean photos they differed on 2 of 8, and MyVLM gave the same answer on every photo.
  Reproduce the tables with the released checkpoints; a concept retrained on another setup agrees by score, within a
  few photos per person, not by tensor.
- Each new concept is scored with the same commands as a released one (`--checkpoint-dir`, `--concept NAME=<folder>`).
- `train --dry-run` (Yo'LLaVA) checks every input and prints the trainer's command without running it.

## 6. Expected numbers

| Setting | Ours | Where |
|---|---:|---|
| Reactive Yo'LLaVA, both sets | 92.1 ± 1.8 | RESULTS §1 |
| Reactive MyVLM, both sets | 94.8 ± 0.9 | RESULTS §1 |
| Proactive MyVLM | 84.5 ± 0.3 | RESULTS §2 |
| Proactive Yo'LLaVA, mean ± std over model seeds 42–45 (Clean 26.8 ± 7.2) | 93.4 ± 0.6 | RESULTS §2 |
| Black-box (6 held-out surrogates) | 74.0 ± 0.4 | RESULTS §3 |
| Reactive Yo'LLaVA after JPEG Q85 | 78.5 ± 2.1 | RESULTS §4 |
| PSNR / SSIM / LPIPS-Alex (330 images) | 38.81 dB / 0.9453 / 0.0555 | RESULTS §6 |

Re-runs on other GPUs should land within the seed-to-seed spread of each cell; a single re-scoring of the same
images moved MyVLM by up to ±0.7 points in our runs (sampling inside the victim).

