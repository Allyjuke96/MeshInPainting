# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import torch
import torch.nn.functional as torch_functional
from peft import LoraConfig, get_peft_model

from meshpad.models.base import MeshPadBase
from meshpad.models.shape_opt_deletion import ShapeOPTConfig


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/models/single_gpt.py
# adapted to the deletion task of meshpad
# add LoRA for fine-tuning
class MeshPadDel(MeshPadBase):
    """MeshPad deletion task model with optional LoRA fine-tuning.

    Adapted from ``third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/models/single_gpt.py``
    and specialized for deletion tasks. This class optionally injects LoRA
    adapters for efficient fine-tuning and provides forward/predict methods
    for training and inference.
    """

    OPT_CONFIG_CLS = ShapeOPTConfig

    def build_lora(self):
        """Attach LoRA adapters to the transformer backbone.

        This method freezes the original transformer parameters and wraps the
        backbone with a PEFT LoRA model configured for causal language
        modeling. The LM head weights remain trainable.
        """
        self.transformer_backbone = self.transformer

        # disable gradient for transformer and condition encoder
        for param in self.transformer_backbone.parameters():
            param.requires_grad = False

        # add lora
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules="all-linear",
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.transformer = get_peft_model(self.transformer_backbone, lora_config)
        self.transformer.base_model.lm_head.weight.requires_grad = True

    def forward(self, data_dict: dict) -> dict:
        """Compute deletion loss for a batch.

        Expected ``data_dict`` keys: ``sequence``, ``id_sequence``,
        ``keep_label``, and ``image``. The method computes a per-vertex
        classification loss (keep vs delete) and appends ``loss`` (and
        ``acc``) to ``data_dict``.
        """

        ### Step1: Prepare input ###
        with torch.no_grad():
            assert "sequence" in data_dict
            input_ids = data_dict["sequence"].clone()
            face_ids = data_dict["id_sequence"].clone()
            keep_label = data_dict["keep_label"].clone()
            attention_mask = input_ids != self.pad_id

            sequence_max_length = attention_mask.sum(dim=1).max()

            input_ids = input_ids[:, :sequence_max_length]
            attention_mask = attention_mask[:, :sequence_max_length]
            face_ids = face_ids[:, :sequence_max_length]
            keep_label = keep_label[:, :sequence_max_length]
            keep_label[~attention_mask.bool()] = self.pad_token_id
            split_locations = face_ids == 3
            keep_label[split_locations] = self.pad_token_id

            input_ids, face_ids, attention_mask = self.pad_id_and_attn(
                input_ids, attention_mask, face_ids=face_ids
            )

        # add cond_length to attention mask
        pad_attention_mask = torch.ones(
            (attention_mask.shape[0], self.cond_length),
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        attention_mask = torch.concatenate((pad_attention_mask, attention_mask), dim=1)

        processed_image_feature = self.process_image(image=data_dict["image"])

        ### Step2: Forward pass through transformer ###
        output = self.transformer(
            inputs_embeds=processed_image_feature,
            input_ids=input_ids,
            face_ids=face_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        ### Step3: Compute loss ###
        # per vert loss
        logit = output.logits  # n_verts_in_batch x 2
        label = keep_label  # batch x ntoken
        # masks = attention_mask[:, self.cond_length+2:]  # batch x ntoken
        masks = label != self.pad_token_id
        label = label[masks].reshape(-1, 3)[:, 0]
        loss_per_token = torch_functional.cross_entropy(
            logit, label, reduction="none"  # batch x vocab x ntoken
        )  # batch x ntoken
        final_loss = torch.sum(loss_per_token) / (loss_per_token.numel() + 1e-8)
        data_dict["loss"] = final_loss

        with torch.no_grad():
            pred = torch.argmax(logit, dim=-1)  # 1 for keep, 0 for delete
            matched = pred == label
            acc = matched.sum() / (matched.numel() + 1e-8)
            data_dict["acc"] = acc

        return data_dict

    @torch.no_grad()
    def predict(self, data_dict) -> dict:
        """Predict per-vertex keep/delete labels from model outputs.

        The returned ``data_dict`` will contain a ``pred_keep_label`` key with
        the predicted binary labels arranged to match the input token
        structure.
        """
        with torch.no_grad():
            assert "sequence" in data_dict
            input_ids = data_dict["sequence"].clone()
            face_ids = data_dict["id_sequence"].clone()
            attention_mask = input_ids != self.pad_id

            sequence_max_length = attention_mask.sum(dim=1).max()

            input_ids = input_ids[:, :sequence_max_length]
            attention_mask = attention_mask[:, :sequence_max_length]
            face_ids = face_ids[:, :sequence_max_length]

            input_ids, face_ids, attention_mask = self.pad_id_and_attn(
                input_ids, attention_mask, face_ids=face_ids
            )

        # add cond_length to attention mask
        pad_attention_mask = torch.ones(
            (attention_mask.shape[0], self.cond_length),
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        attention_mask = torch.concatenate((pad_attention_mask, attention_mask), dim=1)

        processed_image_feature = self.process_image(image=data_dict["image"])
        output = self.transformer(
            inputs_embeds=processed_image_feature,
            input_ids=input_ids,
            face_ids=face_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        # per vert loss
        logit = output.logits
        per_vert_pred = torch.argmax(logit, dim=-1)
        id_sequence = data_dict["id_sequence"][:, :sequence_max_length]
        pred = torch.ones_like(id_sequence) * self.pad_id
        pad_mask = (id_sequence == self.pad_id).bool()
        split_mask = (id_sequence == 3).bool()
        vert_mask = ~pad_mask & ~split_mask
        pred[vert_mask] = per_vert_pred.unsqueeze(-1).expand(-1, 3).reshape(-1)
        split_locations_b, split_locations_n = torch.where(split_mask)
        pred[split_locations_b, split_locations_n] = (
            pred[split_locations_b, split_locations_n - 1]
            | pred[split_locations_b, split_locations_n + 1]
        )
        data_dict["pred_keep_label"] = pred

        return data_dict
