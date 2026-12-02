# Multimodal Retrieval-Augmented Chest X-ray Report Generation

Retrieval-augmented chest X-ray report generation on MIMIC-CXR, extending **FactMM-RAG** (NAACL 2025) with a trained **cross-attention reranker**. ANCE retrieves candidate reports, the reranker matches image patches against report tokens to pick the best evidence, and LLaVA-1.5 writes the final report.

**Result:** the best configuration (ANCE top-100 → cross-attention reranking → top-3 context → LLaVA) improves **F1-RadGraph by 3.7%**, **F1-CheXpert by 1.8%** and **ROUGE-L by 4.9%** over the ANCE RAG baseline.

```text
Chest X-ray ──► ANCE retrieval (FAISS kNN) ──► Top-100 candidate reports
            ──► Cross-attention reranker ──► Top-1 / Top-3 / Adaptive context
            ──► LLaVA-1.5 (7B) ──► Generated radiology report
```

> This is a research prototype. It is not a medical device and does not replace radiologist review.

---

## Project Metadata

- **Author:** Mohammed Marij Hashmi — KFUPM ID `g202507950`
- **Supervisor:** Dr. Muzammil Bahzad
- **Affiliation:** King Fahd University of Petroleum and Minerals (KFUPM)
- **Course:** ICS 505 — Term Project
- **Reference paper:** [Fact-Aware Multimodal Retrieval Augmentation for Accurate Medical Radiology Report Generation (NAACL 2025)](https://aclanthology.org/2025.naacl-long.28/)
- **Base repository:** [cxcscmu/FactMM-RAG](https://github.com/cxcscmu/FactMM-RAG)
- **Dataset:** [MIMIC-CXR (PhysioNet)](https://physionet.org/content/mimic-cxr/)

---

## Problem

Vision-language models can write fluent chest X-ray reports that still omit findings, hallucinate devices or confuse anatomy. Retrieval-augmented generation grounds the generator in reports of similar studies, but only if the retrieved evidence actually matches the image.

| # | Problem | Our approach |
|---|---|---|
| 1 | Image-only generation omits important findings | Supply retrieved reports as evidence to LLaVA |
| 2 | ANCE can rank a less useful report above a clinically compatible one | Second-stage cross-attention reranker |
| 3 | A single report may not cover all findings | Compare top-1, top-3 and adaptive context |
| 4 | Several reports can add redundancy or contradictions | Keep context small (≤ 3 reports) and test an adaptive score-gap rule |
| 5 | Text-overlap metrics miss clinical correctness | Weight clinical metrics (F1-RadGraph, F1-CheXpert) highest |

**Research questions**

- Does retrieval improve factuality compared with image-only LLaVA?
- Does cross-attention reranking improve candidate ranking over ANCE alone?
- Does top-3 context improve generation compared with a single report?
- Which context strategy gives the best clinical and linguistic performance?

---

## Method

### 1. Candidate retrieval — ANCE

ANCE maps the query image and every training report into a shared embedding space. A FAISS nearest-neighbor index over the 29,720-report training corpus returns the **top 100 candidates** per image.

### 2. Cross-attention reranker (our addition)

- The image is represented as **49 visual patches (7 × 7)**; each candidate report as text tokens.
- Report tokens **attend to image patches**; the pooled pair representation produces an image–report compatibility score.
- **Training:** each example has 1 positive report + 2 ANCE hard negatives; cross-entropy loss with the positive at index 0.
- **Backbone:** ANCE encoder frozen; **7,679,233 trainable parameters**.
- Best validation accuracy: **73.45%** with finding + impression text (finding-only reached 76.11% but gave lower downstream clinical scores, so finding + impression was kept).

### 3. Context construction

The generator never sees all 100 candidates. The reranked list becomes a short text prompt:

| Strategy | Reports in prompt | Rationale |
|---|---|---|
| Top-1 | 1 | Minimal context, lowest noise |
| Top-3 | 3 | Complementary findings, still short and predictable |
| Adaptive | 1–3 (score-gap rule) | Adds reports only when their scores are close to the best one |

### 4. Generation — LLaVA-1.5

LLaVA generates the final report from the image plus selected evidence, using deterministic decoding (temperature 0).

### Models

| Model | Architecture / size | Role | Training |
|---|---|---|---|
| MARVEL retriever | T5-ANCE + Vision Transformer | Fact-aware multimodal retrieval | Fine-tuned on MIMIC-CXR with RadGraph/CheXbert factual positive pairs |
| **Cross-attention reranker** | Report-token → image-patch attention, 7.68M trainable params | Re-scores ANCE top-100 | **Trained in this project** |
| LLaVA-1.5 | ~7B multimodal LLM (Vicuna-7B-v1.5 + CLIP ViT-L/14-336) | Report generation | FactMM-RAG authors' released checkpoint, reused |

---

## Dataset

| Split | Studies | Purpose |
|---|---:|---|
| Train | 29,720 | Retrieval corpus, retriever and reranker training |
| Validation | 239 | Early stopping and model selection |
| Test | 3,229 | Inference and evaluation |

Generation scores below use a filtered evaluation set of **2,123 test cases**, identical for every method.

**Data is not included in this repository.** MIMIC-CXR requires credentialed PhysioNet access and a signed data use agreement; images, reports, prompt files and predictions containing report text must not be shared.

---

## Results

### Generation (2,123-case filtered test set)

| Method | F1-RadGraph | F1-CheXpert | ROUGE-L | BLEU-4 | BERTScore |
|---|---:|---:|---:|---:|---:|
| Non-RAG LLaVA (image only) | 0.112 | 0.012 | 0.219 | **0.049** | 0.437 |
| ANCE RAG, top-1 | 0.198 | 0.554 | 0.251 | 0.032 | 0.505 |
| ANCE RAG, top-3 | 0.197 | 0.548 | 0.254 | 0.031 | 0.504 |
| ANCE top-10 + reranker, top-1 | 0.199 | 0.556 | 0.252 | 0.032 | 0.505 |
| ANCE top-100 + reranker, top-1 | 0.199 | 0.555 | 0.252 | 0.032 | 0.506 |
| **ANCE top-100 + reranker, top-3 (best)** | **0.206** | **0.564** | **0.263** | 0.032 | **0.509** |

Higher is better for every metric. Clinical metrics (F1-RadGraph, F1-CheXpert) carry the most weight because they reflect factual and diagnostic correctness.

### Reranker vs. ANCE RAG baseline (top-1)

| Metric | Improvement |
|---|---:|
| F1-RadGraph | **+3.7%** |
| F1-CheXpert | **+1.8%** |
| ROUGE-L | **+4.9%** |
| BERTScore | **+0.7%** |

### Retrieval diagnostics

| Measure | Value |
|---|---:|
| Candidates per query | 100 |
| Top-100 positive coverage (training queries) | 30.38% (5,863 / 19,300) |
| Reranker best validation accuracy | 73.45% |

### Takeaways

1. **Retrieval is valuable.** Adding retrieved reports lifts every clinical metric far above image-only LLaVA.
2. **Better ranking plus richer context wins.** Reranking alone changes top-1 results little; reranked **top-3** context gives the best scores on four of five metrics.
3. **Recall is the bottleneck.** Only 30.38% of training queries have a positive report in ANCE's top 100, and a reranker cannot recover a report that retrieval missed.

---

## Outputs

Produced and archived during the project (not in this repository because they contain or derive from MIMIC-CXR data, or are too large for GitHub):

- ANCE embeddings and FAISS kNN indices
- Cross-attention reranker checkpoints
- Top-1, top-3 and top-100 prompt datasets for LLaVA
- LLaVA predictions and evaluation files
- Training logs and results

---

## Repository Structure

| Path | Description |
|---|---|
| `src/retriever/DPR/cross_attention_model.py` | **Added** — cross-attention reranker model |
| `src/retriever/DPR/train_cross_attention.py` | **Added** — reranker training script |
| `src/retriever/DPR/multi_model.py` | Original multimodal retriever |
| `src/retriever/ANCE/` | ANCE training and indexing |
| `src/generator/build_rag_dataset.py` | Builds retrieved-context prompts |
| `src/generator/build_nonrag_dataset.py` | Builds image-only baseline prompts |
| `LLaVA/` | LLaVA inference code |
| `src/evaluation.py` | Metric computation |
| `docs/CROSS_ATTENTION_ADDITIONS.md` | Details of the added code |

---

## How to Run

### 1. Clone and set up

```bash
git clone https://github.com/Marij10/multimodal-rag-chest-xray.git
cd multimodal-rag-chest-xray

conda create -n factmm python=3.10 -y
conda activate factmm
pip install -r requirements.txt
```

Obtain MIMIC-CXR from PhysioNet and the model checkpoints separately, then place them under `data/` and `checkpoints/`.

### 2. Train the reranker

```bash
python -u src/retriever/DPR/train_cross_attention.py \
  --out_path src/retriever/DPR/output/cross_attention_reranker.pt \
  --train_path data/mimic/train.json \
  --valid_path data/mimic/valid.json \
  --train_pos_path data/mimic/train_pos.pkl \
  --train_neg_path data/mimic/ance/train_hard_negatives.pkl \
  --valid_pos_path data/mimic/valid_pos.pkl \
  --valid_neg_path data/mimic/ance/valid_hard_negatives.pkl \
  --pretrained_model_path src/retriever/ANCE/output/ance_mimic.pt \
  --train_batch_size 32 \
  --valid_batch_size 32 \
  --max_candidates 3 \
  --num_train_epochs 10 \
  --early_stop 2
```

### 3. Generate reports

```bash
python -m llava.eval.model_vqa_loader \
  --model-path checkpoints/llava-factmm \
  --question-file data/mimic/rag_cross_attention_top3/llava_data_test.jsonl \
  --image-folder /path/to/mimic_images \
  --answers-file data/mimic/rag_cross_attention_top3/llava_predictions.jsonl \
  --temperature 0 \
  --conv-mode vicuna_v1
```

### 4. Evaluate

```bash
python src/evaluation.py \
  --ref_path data/mimic/rag_cross_attention_top3/test_eval_refs.json \
  --pred_path data/mimic/rag_cross_attention_top3/llava_predictions_eval_filtered.json \
  --device cuda \
  --radgraph_level partial
```

---

## Future Work

- Improve ANCE recall with stronger hard negatives or a larger candidate pool
- Train the retriever and reranker jointly
- Fine-tune LLaVA with grounded supervision so it reconciles multiple reports
- Add factual-consistency checks for devices, laterality and diagnoses
- Validate on larger cohorts with clinician review and confidence intervals

---

## Acknowledgments

- **Reference authors:** the FactMM-RAG paper authors and the official [`cxcscmu/FactMM-RAG`](https://github.com/cxcscmu/FactMM-RAG) repository, on which this code builds.
- **Dataset providers:** PhysioNet and the MIMIC-CXR team.
- **Open-source communities:** PyTorch, Hugging Face, LLaVA, CLIP, ANCE, FAISS, RadGraph, CheXbert and the evaluation libraries.
- **Resources:** KFUPM and the AWS GPU environment used for training and inference.
