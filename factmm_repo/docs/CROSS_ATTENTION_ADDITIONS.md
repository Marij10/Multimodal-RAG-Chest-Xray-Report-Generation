# Cross-attention reranker additions

This repository is based on the official FactMM-RAG codebase.

## Added files

- `src/retriever/DPR/cross_attention_model.py`
  - Preserves the original `MultiModal` dual-encoder interface.
  - Adds `CrossAttentionReranker` for direct query-image/report pair scoring.
  - Uses CLIP visual patch embeddings and report token embeddings.
  - Applies report-token-to-image-patch cross-attention and a scoring head.

- `src/retriever/DPR/train_cross_attention.py`
  - Loads the existing ANCE retriever checkpoint.
  - Initializes the cross-attention reranker.
  - Freezes the ANCE backbone by default.
  - Trains with positive and hard-negative candidates.
  - Uses cross-entropy ranking loss, validation accuracy, early stopping, and checkpoint saving.

## Pipeline

1. Train or load the original FactMM-RAG/ANCE retriever.
2. Retrieve a broad candidate pool with ANCE.
3. Score each query-image/report pair with the cross-attention reranker.
4. Select the highest-scoring report or top-k reports for the LLaVA prompt.
5. Generate the final radiology report.

## Excluded files

Model checkpoints, datasets, generated predictions, caches, AWS credentials, and private keys are excluded. They should be stored separately, for example in S3, and downloaded according to the project README.
