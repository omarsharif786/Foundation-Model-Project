# Adapting Small Vision-Language Models for Histopathology VQA

This project investigates prompt engineering, parameter-efficient fine-tuning, and retrieval-augmented generation (RAG) for open-ended histopathological visual question answering (VQA) using the ARCH dataset. It compares compact pretrained vision-language models before and after domain-specific adaptation, with an emphasis on response quality and inference efficiency.

## Models

| Model | Hugging Face checkpoint |
| --- | --- |
| SmolVLM-500M | `HuggingFaceTB/SmolVLM-500M-Instruct` |
| SmolVLM-2B | `HuggingFaceTB/SmolVLM-Instruct` |
| Qwen2.5-VL-3B | `Qwen/Qwen2.5-VL-3B-Instruct` |

## Repository files

| File | Description |
| --- | --- |
| [`ARCH_VQA_Prompt_Eng copy.ipynb`](ARCH_VQA_Prompt_Eng%20copy.ipynb) | Dataset inspection, zero-shot inference, one-shot and three-shot prompting pilot, caption-based metrics and plots, and the original three-epoch ARCH100 LoRA experiment. Generates the saved split and configuration required by subsequent experiments. |
| [`ARCH100_LoRA_Early_Stopping.ipynb`](ARCH100_LoRA_Early_Stopping.ipynb) | Reuses the original ARCH100 split, trains LoRA adapters with early stopping, and evaluates original and adapted models with and without RAG. |
| [`ARCH_Full_LoRA_RAG - Copy.py`](ARCH_Full_LoRA_RAG%20-%20Copy.py) | Command-line training and evaluation on an expanded or full ARCH training set while retaining the original validation and test partitions. Supports data checks, training-only runs, and single-model selection. |
| [`libre_pathology_rag copy.py`](libre_pathology_rag%20copy.py) | Downloads, caches, attributes, and chunks a fixed collection of Libre Pathology articles. Rename to `libre_pathology_rag.py` before running the RAG workflows. |

## Dataset and task

[ARCH](https://warwick.ac.uk/fac/cross_fac/tia/data/arch/) is a collection of histopathology images and captions from textbooks and scientific publications. The original dataset is described by Gamper and Rajpoot (CVPR 2021). This project adapts its image-caption pairs to VQA by asking three questions per image:

1. **Tissue identification:** What tissue or organ is shown?
2. **Morphology:** What histopathological features are visible?
3. **Diagnosis:** What diagnosis or disease process is supported by the image?

The ARCH100 experiment uses 100 images and 300 question records. The saved image-level split is:

| Split | Images | Question records |
| --- | ---: | ---: |
| Training | 70 | 210 |
| Validation | 15 | 45 |
| Test | 15 | 45 |

The full-data script defaults to 500 eligible images per source subset (1,000 training images). Passing `--images-per-subset 0` selects all eligible training images. The actual count depends on available files and exclusion checks. Both expanded-data and early-stopping experiments preserve the saved 15-image validation and 15-image test partitions.

The original image caption is used as the target for all three questions associated with an image. These are caption-derived targets, not independently verified question-specific gold answers.

## Methodology

### Prompt engineering

The prompting notebook compares zero-shot, one-shot, and few-shot (three demonstrations) inference without updating model weights. Demonstrations are selected by question type from distinct images using a fixed random seed. Demonstration image IDs are excluded from the prompting query pool. The three strategies use the same query image and question in the single-question pilot. A separate zero-shot experiment supports a five-image pilot or the complete 100-image collection.

### Supervised LoRA fine-tuning

Standard LoRA is implemented using Hugging Face PEFT. Base model parameters remain frozen; adapters are applied to language-model attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`). Visual components are excluded by the target-module selection in the expanded-data and early-stopping workflows. The training collator masks the user prompt and padding from the loss, supervising the assistant response rather than the input sequence.

| Setting | Value |
| --- | --- |
| LoRA rank / alpha | 8 / 16 |
| LoRA dropout | 0.05 |
| Learning rate | `1e-4` |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Seed | 42 |
| Precision | BF16 if supported; otherwise FP16 on CUDA |
| Quantization | No 4-bit quantization (standard LoRA, not QLoRA) |
| Original / expanded-data training | 3 epochs |
| Early-stopping training | Up to 10 epochs; patience of 2 validation evaluations |

The early-stopping and expanded-data workflows evaluate validation loss each epoch and save the best-validation adapter and processor. They use AdamW, gradient checkpointing, weight decay of 0.01, and approximately 10% warmup steps.

### Response-guided two-pass RAG

The external knowledge base is built from a fixed list of 30 Libre Pathology topics; the number of successfully downloaded articles and passages depends on the cached snapshot. The project’s earlier snapshot contained 29 articles and 276 passages.

1. Generate an initial answer using the image and question.
2. Encode the question and initial answer together with `sentence-transformers/all-mpnet-base-v2`.
3. Rank all normalized passage embeddings by cosine similarity using NumPy matrix multiplication.
4. Select up to two passages from distinct source URLs.
5. Generate a second answer using the original image, question, and retrieved text as background knowledge.

Passages contain up to 180 words with 35-word overlap; chunks shorter than 25 words are discarded. Up to 140 words per selected passage are inserted into the final prompt. The retriever runs on CPU, uses exhaustive search, and does not require FAISS or a learned reranker. Source URLs and retrieval scores are saved for inspection. Held-out ARCH captions are not passed to the retriever or generation prompt.

## Installation

Use a Python environment with CUDA-compatible PyTorch for fine-tuning. The training workflows require a CUDA GPU; the prompting notebook also supports CPU inference, which may be slow. A recent compatible Transformers/PEFT combination is needed for `AutoModelForImageTextToText`, the model-specific processors, and the Trainer APIs used here.

```bash
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows), install PyTorch appropriate for your CUDA setup using the [official installation instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
python -m pip install transformers peft accelerate sentence-transformers bert-score rouge-score sacrebleu numpy pandas pillow matplotlib tqdm jupyter ipykernel
python -m ipykernel install --user --name pywork --display-name "Python (pywork)"
```

Exact dependency versions are not pinned in the supplied files. Internet access is needed for the initial model downloads and for building an uncached knowledge base.

## Data preparation

Download the ARCH dataset separately and prepare the local ARCH100 manifest, question files, protocols, and demonstration annotations. The four source files do not automatically construct the original ARCH100 sample or its demonstrations from the raw archive.

Recommended layout (using `arch100` consistently for both notebooks and the script):

```text
Foundation-Model-Project/
├── ARCH_VQA_Prompt_Eng copy.ipynb
├── ARCH100_LoRA_Early_Stopping.ipynb
├── ARCH_Full_LoRA_RAG - Copy.py
├── libre_pathology_rag.py
├── arch100/
│   ├── images/
│   ├── metadata/
│   ├── manifest.jsonl
│   ├── questions.jsonl
│   ├── test_set.jsonl
│   ├── test_set.csv
│   ├── protocol.json
│   ├── test_protocol.json
│   ├── demonstrations.jsonl
│   ├── finetuning/                    # generated by original notebook
│   │   └── <pilot-run>/
│   │       ├── config.json
│   │       └── image_splits.jsonl
│   └── rag/libre_pathology/            # generated by corpus builder
│       └── documents.jsonl
└── full_arch_runs/                    # generated by full-data script
```

The extracted full ARCH archive may be stored elsewhere. Its root must contain:

```text
ARCH_SOURCE/
├── books_set/
│   ├── captions.json
│   └── images/
└── pubmed_set/
    ├── captions.json
    └── images/
```

Manifest records must include image IDs, image paths, source subsets, captions and the figure/panel metadata expected by the notebooks. Question records must provide `image_id`, `question_id` and `question`. Demonstration records must provide `image_id`, `image`, `question_type`, `question` and `answer`, with at least three distinct candidate images for the question type being evaluated.

## Running the experiments

### 1. Run the original prompting and ARCH100 notebook

Open `ARCH_VQA_Prompt_Eng.ipynb` from the project root and select the `pywork` kernel. Replace the placeholder `DATA_ROOT = Path(r"data path")` with `DATA_ROOT = Path("arch100")` or the actual dataset path. Run the dataset preparation, prompting, evaluation, and fine-tuning sections as needed. The original fine-tuning section saves a timestamped run under `arch100/finetuning/` containing the configuration and split required by the other workflows.

### 2. Build the Libre Pathology knowledge base

Rename `libre_pathology_rag.py` to `libre_pathology_rag.py` so that the imports in the other files resolve. Then run:

```bash
python libre_pathology_rag.py --build --directory arch100/rag/libre_pathology
```

The utility caches downloaded pages, checks robots.txt, records source and license information, and writes `documents.jsonl`, `chunks.jsonl`, `download_report.json`, and `ATTRIBUTION.txt`. Reuse the original corpus snapshot for exact experimental comparisons rather than downloading changing web content again.

### 3. Run ARCH100 with early stopping

Open `ARCH100_LoRA_Early_Stopping.ipynb` from the project root. Set `DATA_ROOT` and `PILOT_DIR` in its configuration cell to your actual ARCH100 directory and original saved run. The supplied notebook uses a hard-coded timestamped pilot directory; change it if your run differs. Execute the cells in order to train, retrieve, generate, score, and plot the results.

### 4. Run expanded or full-data LoRA and RAG

**Required fix:** The supplied full-data script declares `--model` twice in its argument parser. Delete either duplicate `parser.add_argument("--model", ...)` declaration before running it; otherwise `argparse` raises a conflicting-option error. The source files have not been modified by this README.

In the commands below, replace `PATH_TO_EXTRACTED_ARCH` and `PILOT_RUN` with your actual paths. First validate the data:

```bash
python "ARCH_Full_LoRA_RAG.py" --arch-source "PATH_TO_EXTRACTED_ARCH" --data-root arch100 --pilot-dir "arch100/finetuning/PILOT_RUN" --check-data
```

Train and evaluate all models on the default balanced selection:

```bash
python "ARCH_Full_LoRA_RAG.py" --arch-source "PATH_TO_EXTRACTED_ARCH" --data-root arch100 --pilot-dir "arch100/finetuning/PILOT_RUN" --images-per-subset 500
```

Use all eligible images:

```bash
python "ARCH_Full_LoRA_RAG.py" --arch-source "PATH_TO_EXTRACTED_ARCH" --data-root arch100 --pilot-dir "arch100/finetuning/PILOT_RUN" --images-per-subset 0
```

Add `--train-only` to skip evaluation, `--model SmolVLM-500M` to train one model, or `--output-root PATH` to change the output directory. The script limits execution to one visible GPU. A cached `documents.jsonl` is required before running the full training-and-RAG workflow.

## Evaluation

The early-stopping and expanded-data experiments compare four conditions on the same 45 held-out questions:

- Original zero-shot
- Original + RAG
- LoRA fine-tuned
- LoRA fine-tuned + RAG

The evaluation reports Exact Match, Token F1, cosine similarity (MPNet embeddings), BERTScore F1 (`roberta-large`), ROUGE-1, ROUGE-2, ROUGE-L, and sentence BLEU (SacreBLEU, effective order enabled, normalized to 0–1). Inference logging also records token counts, GPU memory and latency; RAG end-to-end latency includes both generation passes and retrieval.

Outputs include saved adapters and processors, training logs, prediction JSONL files, scored predictions, metric summaries (`summary.csv`), RAG score changes, and comparison plots. When saved pilot results and question/reference records match, the workflows can also produce pilot-versus-new-run comparisons. The early-stopping notebook writes timestamped outputs under `arch100/arch100_early_stopping_runs/`; the full-data script uses `full_arch_runs/` by default.

## Limitations and reproducibility

- The reference captions are not question-specific gold answers. Scores measure caption-reference alignment, not verified diagnostic accuracy or visual hallucination rates.
- The one-shot and three-shot comparison is a single-question pilot and should not be ranked directly against the 45-question held-out experiment.
- The expanded-data script excludes protected image IDs, normalized caption matches, available figure IDs and exact decoded-pixel duplicates. These checks do not guarantee exclusion of near-duplicates or publication-level overlap.
- An incorrect initial response can bias retrieval toward irrelevant pathology information. Retrieved text is background knowledge, not evidence that a finding is present in the image.
- Record software versions, dataset/split snapshots, and corpus versions when reporting results. The commands above were derived from the supplied source files, not verified by running GPU training.

## References and data attribution

- Gamper, J. & Rajpoot, N. (2021). [Multiple Instance Captioning: Learning Representations from Histopathology Textbooks and Articles](https://openaccess.thecvf.com/content/CVPR2021/html/Gamper_Multiple_Instance_Captioning_Learning_Representations_From_Histopathology_Textbooks_and_Articles_CVPR_2021_paper.html). CVPR.
- Hu, E. J. et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR.
- [Libre Pathology](https://librepathology.org/) — external textual knowledge source. Preserve per-document attribution and license notices; consult the [copyright information](https://librepathology.org/wiki/Libre_Pathology:Copyrights) before redistributing cached text.

This repository is intended for research and educational use, not clinical diagnosis. ARCH images, external text and pretrained model weights remain subject to their respective source licenses and terms. No repository-wide software license was supplied with these four files.
