# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import torch
import torch.nn.functional as torch_functional

from meshpad.models.base import MeshPadBase
from meshpad.models.shape_opt_addition import ShapeOPTConfig


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/models/single_gpt.py
# adapted to the addition task of meshpad
class MeshPadAdd(MeshPadBase):
    """MeshPad addition task model.

    Adapted from ``third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/models/single_gpt.py``
    and specialized for mesh addition tasks in MeshPad. This class wires a
    vision conditioning tower together with an OPT-style transformer to
    compute training loss and to generate meshes from conditional inputs.

    Attributes
    - OPT_CONFIG_CLS: configuration class used to build the transformer.
    """

    OPT_CONFIG_CLS = ShapeOPTConfig

    def forward(self, data_dict: dict, with_speculator=False) -> dict:
        """Compute model loss for a batch and optionally return speculator data.

        Parameters
        - data_dict (dict): expected keys include ``sequence``, ``id_sequence``,
          ``conditional_sequence``, ``conditional_id_sequence``, and ``image``.
        - with_speculator (bool): if True, include transformer hidden states and
          auxiliary labels in the returned ``data_dict`` for speculator training.

        Returns
        - data_dict (dict): the same dictionary augmented with a ``loss`` entry
          and — when ``with_speculator`` is True — keys ``hidden_states``,
          ``label``, ``face_label``, and ``logit``.
        """

        ### Step1: Prepare input ###
        with torch.no_grad():
            assert "sequence" in data_dict
            input_ids = data_dict["sequence"]
            face_ids = data_dict["id_sequence"]
            input_conditional_ids = data_dict["conditional_sequence"]
            conditional_face_ids = data_dict["conditional_id_sequence"]

            input_ids, face_ids, attention_mask = self.cut_pad_attn(input_ids, face_ids)
            input_conditional_ids, conditional_face_ids, conditional_attn = (
                self.cut_pad_attn(input_conditional_ids, conditional_face_ids)
            )

        # add cond_length to attention mask
        pad_attention_mask = torch.ones(
            (attention_mask.shape[0], self.cond_length),
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        attention_mask = torch.concatenate(
            (conditional_attn, pad_attention_mask, attention_mask), dim=1
        )

        processed_image_feature = self.process_image(image=data_dict["image"])

        ### Step2: Forward pass through transformer ###
        output = self.transformer(
            inputs_embeds=processed_image_feature,
            input_ids=input_ids,
            face_ids=face_ids,
            input_conditional_ids=input_conditional_ids,
            input_conditional_face_ids=conditional_face_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=with_speculator,  # for training speculator
        )

        ### Step3: Compute loss ###
        # compute loss with shift token right
        cond_length = self.cond_length + input_conditional_ids.shape[1]
        logit = output.logits[:, cond_length - 1 : -1]  # batch x ntoken x vocab
        label = input_ids[:, 0:]  # batch x ntoken
        masks = attention_mask[:, cond_length - 1 : -1]  # batch x ntoken
        # also predict bos token
        loss_per_token = torch_functional.cross_entropy(
            logit.permute(0, 2, 1), label, reduction="none"  # batch x vocab x ntoken
        )  # batch x ntoken
        final_loss = torch.sum(loss_per_token * masks) / (torch.sum(masks) + 1e-8)
        data_dict["loss"] = final_loss

        if with_speculator:
            data_dict["hidden_states"] = output.hidden_states
            data_dict["label"] = label
            face_label = face_ids[:, 0:]
            data_dict["face_label"] = face_label
            data_dict["logit"] = logit

        return data_dict

    @torch.no_grad()
    def generate(self, data_dict, speculator=None, **kwargs) -> dict:
        """Generate a mesh from conditional inputs.

        Parameters
        - data_dict (dict): must contain ``conditional_sequence``,
          ``conditional_id_sequence`` and ``image`` keys used as conditioning.
        - speculator: optional speculator passed through to the transformer's
          generate method.
        - **kwargs: forwarded to the transformer's generate call when present.

        Returns
        - gen_mesh: the detokenized mesh produced by ``loop_detokenize``. In
          addition, ``data_dict["gen_sequence"]`` will be populated with the
          raw generated token ids (post-processing applied).
        """
        with torch.no_grad():
            input_conditional_ids = data_dict["conditional_sequence"]
            conditional_face_ids = data_dict["conditional_id_sequence"]
            input_conditional_ids, conditional_face_ids, conditional_attn = (
                self.cut_pad_attn(input_conditional_ids, conditional_face_ids)
            )

        pad_attention_mask = torch.ones(
            (conditional_attn.shape[0], self.cond_length),
            device=conditional_attn.device,
            dtype=conditional_attn.dtype,
        )
        attention_mask = torch.concatenate(
            (conditional_attn, pad_attention_mask), dim=1
        )

        processed_point_feature = self.process_image(image=data_dict["image"])
        generate_length = self.max_generation_length - self.cond_length
        net_device = next(self.parameters()).device
        outputs = (
            torch.ones(data_dict["image"].shape[0], generate_length)
            .long()
            .to(net_device)
            * self.eos_token_id
        )
        # batch x ntokens
        if len(kwargs) > 0:
            results = self.transformer.generate(
                inputs_embeds=processed_point_feature,
                max_new_tokens=generate_length,  # all faces plus two
                bos_token_id=self.bos_token_id,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                input_conditional_ids=input_conditional_ids,
                input_conditional_face_ids=conditional_face_ids,
                attention_mask=attention_mask,
                speculator=speculator,
                **kwargs
            )
        else:
            results = self.transformer.generate(
                inputs_embeds=processed_point_feature,
                max_new_tokens=generate_length,  # all faces plus two
                do_sample=True,
                top_k=50,
                top_p=0.95,
                bos_token_id=self.bos_token_id,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                input_conditional_ids=input_conditional_ids,
                input_conditional_face_ids=conditional_face_ids,
                attention_mask=attention_mask,
                speculator=speculator,
            )

        outputs[:, : results.shape[1]] = results[:, :generate_length]
        # batch x ntokens ====> batch x ntokens x D
        outputs = outputs[:, 1:-1]  # eos and bos removed

        outputs[outputs == self.bos_token_id] = self.pad_id
        outputs[outputs == self.eos_token_id] = self.pad_id
        outputs[outputs == self.pad_token_id] = self.pad_id

        outputs[outputs != self.pad_id] -= 3
        data_dict["gen_sequence"] = outputs
        gen_mesh = self.loop_detokenize(outputs)

        return gen_mesh
