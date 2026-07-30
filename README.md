# Multi-Modal Vision-Language Learning for Gastrointestinal VQA and Synthetic Training Data Generation

Two-part work on the [Kvasir-VQA](https://huggingface.co/datasets/SimulaMet-HOST/Kvasir-VQA) gastrointestinal endoscopy dataset, built against the [ImageCLEFmed MEDVQA-GI 2025](https://github.com/simula/ImageCLEFmed-MEDVQA-GI-2025) challenge:

| Notebook | Task | Approach |
| --- | --- | --- |
| `Task1.ipynb` | **Visual Question Answering** — answer clinical questions about endoscopic images | Full fine-tune of Microsoft **Florence-2** with a frozen vision tower |
| `Task2.ipynb` | **Synthetic image generation** — produce caption-conditioned endoscopic images to augment training data | **LoRA** fine-tune of **Stable Diffusion 2.1** on caption-paired Kvasir images |

Both notebooks were developed in Colab-style environments and run end-to-end on an NVIDIA H100 NVL.

---

## Task 1 — Medical VQA with Florence-2

`Task1.ipynb` fine-tunes `microsoft/Florence-2-base-ft` to answer free-text questions about gastrointestinal endoscopy images.

**Data.** The `raw` split of Kvasir-VQA (58,849 image–question–answer triples) is split 80/20 with seed 42 → **47,079 train / 11,770 validation**. Each example carries an endoscopic image, a clinical question, and a reference answer (e.g. *"Are there any abnormalities in the image?"* → *"ulcerative colitis"*).

**Model setup.**
- Vision tower parameters are frozen (`model.vision_tower.parameters().requires_grad = False`) so only the language side is trained — cheaper and more stable on a small medical corpus.
- Questions are wrapped in a custom task prompt, `<MedVQA>{question}`, so Florence-2 routes them through a dedicated task head rather than one of its pretrained caption/detection prompts.
- A custom `collate_fn` builds image+text tensors and masks padding in the labels with `-100`.

**Training.** Hugging Face `Trainer`, fp16, per-device batch 2 with gradient accumulation 8 (effective batch 16), LR 2e-5 with cosine schedule and 200 warmup steps, weight decay 0.01. Up to 10 epochs with `EarlyStoppingCallback(patience=3)` on `eval_loss`; the run stopped early at **epoch ≈3.74** (~2h13m, 59.3 samples/s) with **train loss 0.0892 / eval loss 0.0816**.

**Evaluation.** Scored with BLEU, ROUGE and METEOR (`evaluate`) against the held-out `SimulaMet/Kvasir-VQA-test` validation split:

| Metric | Score |
| --- | --- |
| BLEU | 0.23 |
| ROUGE-1 | 0.85 |
| ROUGE-2 | 0.11 |
| ROUGE-L | 0.84 |
| METEOR | 0.46 |

Inference over the full validation split took **~89 s** (~1.04 GB model memory) on an H100 NVL. The high ROUGE-1/ROUGE-L against low ROUGE-2 is what you would expect here: answers are mostly short clinical terms, so unigram overlap is strong while bigram overlap stays sparse.

The notebook ends with the challenge submission harness — it writes `predictions_1.json` (predictions plus timing, memory, GPU and a full package/system manifest) and submits via:

```bash
medvqa validate_and_submit --competition=gi-2025 --task=1 --repo_id=<your-hf-repo>
```

> **Note:** the `SUBMISSION_INFO` block in `Task1.ipynb` has been redacted for publication. Fill in your own participant details before submitting.

## Task 2 — Synthetic endoscopic images with SD 2.1 + LoRA

`Task2.ipynb` builds a caption-conditioned text-to-image model so that additional, controllable training images can be generated for downstream GI models.

**Dataset construction.** Kvasir-VQA images are exported to disk and paired with the challenge's [`kvasir-captions.json`](https://github.com/simula/ImageCLEFmed-MEDVQA-GI-2025). Every caption is expanded into a consistent, class-anchored prompt:

> `A clinical colonoscopy image of {caption}. High-definition medical photograph with clear visibility of mucosal details and tissue characteristics.`

The fixed prefix/suffix acts as the DreamBooth-style class identifier, keeping the model anchored on "clinical colonoscopy photograph" while the caption supplies the varying finding. The result is shuffled (seed 42), sub-sampled to 10% for a tractable run, and pushed to the Hugging Face Hub.

**Training.** LoRA fine-tune of `stabilityai/stable-diffusion-2-1-base` via the `diffusers` `train_text_to_image_lora.py` example — 512×512 resolution, batch 4 with gradient accumulation 2, LR 1e-4 cosine with 500 warmup steps, 10 epochs, checkpoint every 500 steps (keeping 3), seed 42. The run completed **9,510 steps in ~2h46m**, with per-epoch validation renders from the prompt *"Colonoscopy image showing a polyp near the lower-left quadrant."*

LoRA rather than a full fine-tune is the point here: it adapts SD 2.1 to endoscopic appearance from a small medical corpus without the compute or catastrophic-forgetting cost of updating every UNet weight.

## Running these notebooks

Both are self-installing — the first cells `pip install` everything needed. A CUDA GPU is effectively required (Task 1 trains in ~2h and Task 2 in ~3h on an H100).

```
datasets  transformers  accelerate  evaluate  rouge_score  einops  timm
diffusers  torch  matplotlib  medvqa
```

You will need a Hugging Face account: both notebooks call `huggingface-cli login` / `login()` and push artefacts to the Hub. Replace the `sageofai/...` repo IDs with your own. Weights & Biases is set to offline mode by default (`WANDB_MODE=offline`) — remove that line to log runs.

**Known gotchas already handled in the notebooks:**
- Florence-2 requires `trust_remote_code=True` plus the `einops` and `timm` packages.
- After pushing Florence-2 to the Hub, `config.json` needs `"model_type": "davit"` (it uploads empty) before the model can be reloaded.
- A `PIL.Image.ExifTags` monkey-patch works around an incompatibility between the installed Pillow and `datasets` image decoding.

## Data and licensing

Kvasir-VQA and the MEDVQA-GI caption set are released by [SimulaMet](https://huggingface.co/SimulaMet-HOST) under their own terms — check those before redistributing images or derived weights. Nothing in this repository is a medical device or intended for clinical use; the synthetic images in particular are model output and must not be treated as real patient data.
