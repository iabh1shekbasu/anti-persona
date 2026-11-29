<div align="center">

<img src="docs/project_page/assets/demo_static.webp" width="100%" alt="Yo'LLaVA learns the person from a few photos and answers Yes and her name on the clean photo; on the photo protected by Anti-Persona it answers No and a wrong name.">

<h1>Anti-Persona</h1>
<h3>Disrupting Unauthorized Identity Binding and Recognition in Personalized Vision–Language Models</h3>

[**Abhishek Basu**](#)<sup>1\*</sup> · [**Fahad Shamshad**](#)<sup>1\*</sup> · [**Karthik Nandakumar**](#)<sup>1,2</sup>

<sup>1</sup>MBZUAI &nbsp;&nbsp; <sup>2</sup>Michigan State University &nbsp;&nbsp; 

<a href="https://arxiv.org/abs/2610.01944"><img src="https://img.shields.io/badge/arXiv-2610.01944-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://abasu.ai/anti-persona/"><img src="https://img.shields.io/badge/Project-Page-2f80ed?logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License"></a>

</div>

## 🔥 News

- **2026-11** Code of the method and the evaluation is released.
- **2026-11** The benchmark ([PIRBench](https://huggingface.co/datasets/iabhishekbasu/PIRBench)) and the checkpoints
  ([anti-persona-checkpoints](https://huggingface.co/iabhishekbasu/anti-persona-checkpoints)) are released on Hugging Face.
- **2026-10** The paper is on [arXiv](https://arxiv.org/abs/2610.01944).

## TL;DR

Personalized LVLMs such as **Yo'LLaVA** and **MyVLM** learn who someone is from a handful of photos and can then find
that person in any image with a simple question. **Anti-Persona** adds an imperceptible perturbation (ℓ∞ ≤ 4/255) to
a photo so that a personalized model can neither **learn** the person from it (*proactive*) nor **recognize** the
person in it (*reactive*). It pushes the photo away from **identity prototypes** built from the person's other photos
(in the vision encoder and in face space) and suppresses the remaining identity evidence with **Calibrated Evidence
Suppression (CES)**.

<p align="center"><img src="docs/project_page/assets/method_overview.webp" width="95%" alt="Method overview"></p>

## 📈 Results

Protection rate on 25 identities (165 test photos): % of all test photos the personalized model does **not** recognize (↑),
mean ± std over two image seeds (proactive Yo'LLaVA: over victim model seeds 42–45). Full
tables in [docs/RESULTS.md](docs/RESULTS.md).

| Setting | **Anti-Persona** | No protection |
|---|:---:|:---:|
| Reactive · Yo'LLaVA | **92.1 ± 1.8** | 7.3 |
| Reactive · MyVLM | **94.8 ± 0.9** | 31.5 |
| Proactive · Yo'LLaVA | **93.4 ± 0.6** | 26.8 |
| Proactive · MyVLM | **84.5 ± 0.3** | 17.0 |
| Black-box · Yo'LLaVA (reactive / proactive) | **74.0 ± 0.4** / **89.2 ± 1.3** | 20.6 / 20.6 |
| Black-box · MyVLM (reactive / proactive) | **94.4 ± 0.3** / **87.0 ± 0.7** | 31.5 / 17.0 |
| JPEG Q85 · Yo'LLaVA | **78.5 ± 2.1** | 6.1 |

Image quality: **38.8 dB PSNR**, SSIM 0.945, LPIPS 0.056. Every number above is rebuilt from the released images and
models by `python -m eval.run_table <table>` ([docs/REPRODUCE.md](docs/REPRODUCE.md#reproduce-the-tables-from-the-released-images-and-models)).

## 🚀 Quickstart

```bash
git clone https://github.com/iabh1shekbasu/anti-persona && cd anti-persona
# first PyTorch 2.1.2 for your GPU (CUDA or ROCm; exact lines in docs/REPRODUCE.md §0), then
pip install -r requirements.txt                # Python 3.10
python scripts/download_weights.py             # CLIP ViT-L/14-336, DeepLabV3, buffalo_l (sha256-checked)
python scripts/download_coco100.py             # 100 COCO photos for calibration

# protect every photo of one person (a folder with ≥ 2 photos of the same person)
python -m anti_persona.protect --album my_photos/ --out protected/
```

Each photo is protected using the person's other photos as references. One photo takes about a minute on one GPU
(3.7 GB). Reproducing the paper (victims, evaluation, JPEG):
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## 🗂️ Benchmark and checkpoints

| | |
|---|---|
| [**PIRBench**](https://huggingface.co/datasets/iabhishekbasu/PIRBench) (dataset) | 25 identities: the Yo'LLaVA dataset (10) and the MMPB dataset (15); 170 training and 165 test photos, their Anti-Persona-protected versions (image seeds 0 and 202; reactive, proactive, black-box), and what is needed to train and score the victims (Yo'LLaVA training files and negatives, MyVLM captions and Q&A, target-absent photos, album order, questions, COCO-100, face detections) |
| [**anti-persona-checkpoints**](https://huggingface.co/iabhishekbasu/anti-persona-checkpoints) (model) | the personalized Yo'LLaVA and MyVLM concepts used for evaluation: reactive (trained on clean photos) and proactive (trained on the Clean or the protected album); every folder has a `MANIFEST.json` with the sha256 of each file |


```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("iabhishekbasu/PIRBench", repo_type="dataset", local_dir="PIRBench",   # archives, one per folder
                  allow_patterns=["archives/*", "splits.json", "files.json", "album_order.json",
                                  "questions.json", "build_pirbench.py", "README.md"])
snapshot_download("iabhishekbasu/anti-persona-checkpoints", local_dir="checkpoints")
PY
(cd PIRBench && python build_pirbench.py --extract)        # unpack and check every file
```

Every table of [docs/RESULTS.md](docs/RESULTS.md) is rebuilt from these two downloads, inference only, by one command
per table (`python -m eval.run_table <table> --pirbench PIRBench --models checkpoints ...`; see
[docs/REPRODUCE.md](docs/REPRODUCE.md#reproduce-the-tables-from-the-released-images-and-models)). Both repositories are
CC BY-NC-SA 4.0; the MMPB photos keep the terms of [MMPB](https://huggingface.co/datasets/snu-aidas/MMPB).

## 📁 Repository

| | |
|---|---|
| [`anti_persona/`](anti_persona/) | the method: prototypes, CES, face term, optimization, CLI |
| [`eval/`](eval/) | evaluation: proactive and reactive, on Yo'LLaVA and MyVLM |
| [`configs/final.yaml`](configs/final.yaml) | every hyper-parameter |
| [`victims/`](victims/) | vendored Yo'LLaVA and MyVLM (with MyVLM's `vlms/`; their environments: `requirements-yollava.txt`, `requirements-myvlm.txt`) |
| [`tests/`](tests/) | equivalence test against the code behind the paper |

## 📖 Citation

```bibtex
@misc{basu2026antipersona,
      title={Anti-Persona: Disrupting Unauthorized Identity Binding and Recognition in Personalized Vision--Language Models}, 
      author={Abhishek Basu and Fahad Shamshad and Karthik Nandakumar},
      year={2026},
      eprint={2610.01944},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.01944}, 
}
```

## 🙏 Acknowledgement & License

Built on [Yo'LLaVA](https://github.com/WisconsinAIVision/YoLLaVA), [MyVLM](https://github.com/snap-research/MyVLM),
[LLaVA](https://github.com/haotian-liu/LLaVA), [OpenCLIP](https://github.com/mlfoundations/open_clip) and
[insightface](https://github.com/deepinsight/insightface).

Our code is [MIT](LICENSE). `victims/yollava/` is Apache-2.0; `victims/myvlm/` is under Snap's **non-commercial**
license; downloaded models keep their own licenses (insightface: non-commercial research). See
[licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).
