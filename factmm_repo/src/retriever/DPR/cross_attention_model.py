"""Multimodal retriever plus an optional image-report cross-attention reranker.

This file keeps the original MultiModal interface used by the repository and
adds CrossAttentionReranker.  The reranker deliberately uses the query image
and candidate report; it does not use the candidate image again.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPVisionModel


class MultiModal(nn.Module):
    """The original one-vector multimodal retriever."""

    def __init__(self, clip_model_name, t5_model, t5_tokenizer):
        super().__init__()

        self.clip_model = CLIPVisionModel.from_pretrained(clip_model_name)
        self.t5_model = t5_model
        self.t5_tokenizer = t5_tokenizer

        self.image_dims = self.clip_model.config.hidden_size
        self.text_dims = self.t5_model.config.hidden_size
        self.projector = nn.Linear(self.image_dims, self.text_dims)

        # Kept for compatibility with the original contrastive retriever.
        clip = CLIPModel.from_pretrained(clip_model_name)
        self.logit_scale = clip.logit_scale
        del clip

    def encode_images_only(self, images: torch.Tensor) -> torch.Tensor:
        """Return projected CLIP patch embeddings, excluding the CLS token."""
        outputs = self.clip_model(images, output_hidden_states=True)
        patch_embeddings = outputs.last_hidden_state[:, 1:, :]
        return self.projector(patch_embeddings)

    def get_text_inputs_embeds(
        self,
        text_inputs: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        input_ids = text_inputs["input_ids"].to(device)
        input_embedding_layer = self.t5_model.get_input_embeddings()
        return input_embedding_layer(input_ids)

    def get_images_with_caption_inputs_embeds(
        self,
        images: torch.Tensor,
        img_caps: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        image_embeddings = self.encode_images_only(images)
        caption_embeddings = self.get_text_inputs_embeds(img_caps, device)
        image_patch_count = image_embeddings.size(1)

        # The dataset reserves image_patch_count positions after the first
        # text position.  Replace those positions with image patch vectors.
        return torch.cat(
            (
                caption_embeddings[:, :1, :],
                image_embeddings,
                caption_embeddings[:, image_patch_count + 1 :, :],
            ),
            dim=1,
        )

    def get_rep(
        self,
        inputs_embeds: torch.Tensor,
        text_inputs: Optional[Dict[str, torch.Tensor]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if text_inputs is None:
            attention_mask = None
        else:
            attention_mask = text_inputs["attention_mask"].to(device)

        # One decoder start position is enough because this model uses the
        # resulting first decoder hidden state as a fixed-size representation.
        decoder_input_ids = torch.zeros(
            (inputs_embeds.shape[0], 1), dtype=torch.long, device=device
        )

        outputs = self.t5_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        representation = hidden[:, 0, :]
        return representation, hidden

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        text_inputs: Optional[Dict[str, torch.Tensor]] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if device is None:
            device = next(self.parameters()).device

        if images is not None and text_inputs is not None:
            merged = self.get_images_with_caption_inputs_embeds(
                images, text_inputs, device
            )
            representation, _ = self.get_rep(merged, text_inputs, device)
            return representation

        if images is not None and text_inputs is None:
            image_embeddings = self.encode_images_only(images)
            representation, _ = self.get_rep(image_embeddings, None, device)
            return representation

        if images is None and text_inputs is not None:
            text_embeddings = self.get_text_inputs_embeds(text_inputs, device)
            representation, _ = self.get_rep(
                text_embeddings, text_inputs, device
            )
            return representation

        raise ValueError("At least an image or text input is required.")


class CrossAttentionReranker(nn.Module):
    """A second-stage image-to-report reranker.

    For every query image and every candidate report in the batch:

        report tokens = queries
        query-image patches = keys and values

    The model outputs a score matrix with shape [num_queries, num_candidates].
    The original CLIP and T5 encoders are frozen by default.  Only the new
    cross-attention, fusion, and score layers are trainable.
    """

    def __init__(
        self,
        base_retriever: MultiModal,
        image_patch_token_size: int,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        strip_image_placeholders: bool = True,
    ):
        super().__init__()

        self.base_retriever = base_retriever
        self.image_patch_token_size = int(image_patch_token_size)
        self.strip_image_placeholders = strip_image_placeholders
        self.hidden_size = base_retriever.text_dims

        if self.hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"T5 hidden size {self.hidden_size} must be divisible by "
                f"num_attention_heads {num_attention_heads}."
            )

        # NEW: explicit report-token -> query-image-patch attention.
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )

        # NEW: residual fusion after cross-attention.
        self.cross_attention_norm = nn.LayerNorm(self.hidden_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(self.hidden_size, 4 * self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * self.hidden_size, self.hidden_size),
            nn.Dropout(dropout),
        )
        self.feed_forward_norm = nn.LayerNorm(self.hidden_size)

        # NEW: one scalar relevance score for one image/report pair.
        self.score_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, 1),
        )

        self._backbone_frozen = False
        self.freeze_backbone()

    def freeze_backbone(self) -> None:
        """Freeze the existing CLIP/T5 retriever and train only new layers."""
        for parameter in self.base_retriever.parameters():
            parameter.requires_grad = False
        self._backbone_frozen = True
        self.base_retriever.eval()

    def unfreeze_backbone(self) -> None:
        """Optional fine-tuning mode; use only after the frozen baseline works."""
        for parameter in self.base_retriever.parameters():
            parameter.requires_grad = True
        self._backbone_frozen = False

    def train(self, mode: bool = True):
        # nn.Module.train() would otherwise switch the frozen CLIP/T5 modules
        # back to train mode and enable their dropout.
        super().train(mode)
        if self._backbone_frozen:
            self.base_retriever.eval()
        return self

    @staticmethod
    def _masked_mean(
        hidden: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        mask = mask.to(dtype=hidden.dtype).unsqueeze(-1)
        total = (hidden * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp_min(1.0)
        return total / count

    def _report_embeddings_and_mask(
        self,
        report_inputs: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Embed reports and remove the image-placeholder positions.

        MedDataset tokenizes candidate reports in the format used by the
        original multimodal retriever: one initial text position, followed by
        image placeholder positions, followed by the real report tokens.
        Those placeholders must not be treated as report words by the new
        reranker.
        """
        input_ids = report_inputs["input_ids"]
        prepared_inputs = dict(report_inputs)
        if input_ids.dim() == 3:
            # Some collators keep the candidate dimension as [B, K, L],
            # while the original model receives the equivalent flattened
            # form [B*K, L].
            prepared_inputs["input_ids"] = input_ids.reshape(
                -1, input_ids.size(-1)
            )
            if "attention_mask" in prepared_inputs:
                prepared_inputs["attention_mask"] = prepared_inputs[
                    "attention_mask"
                ].reshape(-1, input_ids.size(-1))
            input_ids = prepared_inputs["input_ids"]
        elif input_ids.dim() != 2:
            raise ValueError(
                "Expected candidate report input_ids with shape [C, L] or "
                f"[B, K, L], got {tuple(input_ids.shape)}."
            )

        report_embeddings = self.base_retriever.get_text_inputs_embeds(
            prepared_inputs, device
        )
        report_mask = prepared_inputs.get("attention_mask")
        if report_mask is None:
            report_mask = torch.ones(
                input_ids.shape, dtype=torch.long, device=device
            )
        else:
            report_mask = report_mask.to(device)

        if self.strip_image_placeholders:
            start = self.image_patch_token_size + 1
            if report_embeddings.size(1) <= start:
                raise ValueError(
                    "The report sequence is shorter than the reserved image "
                    "placeholder region. Check image_patch_token_size."
                )
            report_embeddings = torch.cat(
                (report_embeddings[:, :1, :], report_embeddings[:, start:, :]),
                dim=1,
            )
            report_mask = torch.cat(
                (report_mask[:, :1], report_mask[:, start:]),
                dim=1,
            )

        return report_embeddings, report_mask

    def forward(
        self,
        query_images: torch.Tensor,
        candidate_report_inputs: Dict[str, torch.Tensor],
        return_attention: bool = False,
    ):
        device = query_images.device

        # [B, P, D]: patches from each query image.
        query_patches = self.base_retriever.encode_images_only(query_images)

        # [C, L, D]: token embeddings for each candidate report.
        report_embeddings, report_mask = self._report_embeddings_and_mask(
            candidate_report_inputs, device
        )

        num_queries, num_patches, hidden_size = query_patches.shape
        num_candidates, report_length, _ = report_embeddings.shape

        # Build all B x C image/report pairs.  This matches the original
        # score matrix and keeps the existing target indices valid.
        repeated_query_patches = (
            query_patches[:, None, :, :]
            .expand(num_queries, num_candidates, num_patches, hidden_size)
            .reshape(num_queries * num_candidates, num_patches, hidden_size)
        )
        repeated_reports = (
            report_embeddings[None, :, :, :]
            .expand(num_queries, num_candidates, report_length, hidden_size)
            .reshape(num_queries * num_candidates, report_length, hidden_size)
        )
        repeated_report_mask = (
            report_mask[None, :, :]
            .expand(num_queries, num_candidates, report_length)
            .reshape(num_queries * num_candidates, report_length)
        )

        # NEW: the actual cross-attention call.
        attended_reports, attention_weights = self.cross_attention(
            query=repeated_reports,
            key=repeated_query_patches,
            value=repeated_query_patches,
            need_weights=return_attention,
            average_attn_weights=False,
        )

        fused_reports = self.cross_attention_norm(
            repeated_reports + attended_reports
        )
        fused_reports = self.feed_forward_norm(
            fused_reports + self.feed_forward(fused_reports)
        )

        pooled_reports = self._masked_mean(
            fused_reports, repeated_report_mask
        )
        pair_scores = self.score_head(pooled_reports).view(
            num_queries, num_candidates
        )

        if return_attention:
            return pair_scores, attention_weights
        return pair_scores