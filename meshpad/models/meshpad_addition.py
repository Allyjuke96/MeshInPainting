# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import torch
import torch.nn.functional as torch_functional

from meshpad.models.base import MeshPadBase
#from meshpad.models.shape_opt_addition import ShapeOPTConfig
from meshpad.models.shape_llama_addition import ShapeLlamaConfig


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

    SHAPE_LLAMA_CONFIG_CLS = ShapeLlamaConfig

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

        processed_image_feature = self.condition(data_dict)


        ### Step2: Forward pass through transformer ###

        mesh_embeds = self.transformer.model.embed_tokens(input_ids)
        cond_tokens_embeds = self.transformer.model.embed_tokens(input_conditional_ids)
        
        mesh_pos_embeds = self.transformer.token_embed_positions(
            input_ids=input_ids, face_ids=face_ids
        )
        cond_pos_embeds = self.transformer.token_embed_positions(
            input_ids=input_conditional_ids, face_ids=conditional_face_ids
        )
        mesh_embeds = mesh_embeds + mesh_pos_embeds
        cond_tokens_embeds = cond_tokens_embeds + cond_pos_embeds
        
        
        full_inputs_embeds = torch.cat(
            [processed_image_feature, cond_tokens_embeds, mesh_embeds], 
            dim=1
        )
        output = self.transformer(
            inputs_embeds=full_inputs_embeds,
            input_ids=None, # input_ids,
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
        data_dict["logit"] = logit
        data_dict["label"] = label
        face_label = face_ids[:, 0:]
        data_dict["face_label"] = face_label

        if with_speculator:
            data_dict["hidden_states"] = output.hidden_states

        return data_dict


    @torch.no_grad()
    def generate(self, data_dict, speculator=None, **kwargs) -> dict:
        """Generate a mesh from conditional inputs.

        Parameters
        - data_dict (dict): must contain ``conditional_sequence``,
          ``conditional_id_sequence`` and ``image`` keys used as conditioning.
        - speculator: optional speculator passed through to the transformer's
          generate methods.
        - **kwargs: forwarded to the transformer's generated call when present.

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

       
        cond_tokens_embeds = self.transformer.model.embed_tokens(input_conditional_ids)
        

        cond_pos_embeds = self.transformer.token_embed_positions(input_ids=input_conditional_ids, face_ids=conditional_face_ids)
        cond_tokens_embeds = cond_tokens_embeds + cond_pos_embeds

        processed_point_feature = self.condition(data_dict)


        batch_size = processed_point_feature.shape[0]
        device = processed_point_feature.device
        bos_tokens = torch.full((batch_size, 1), self.bos_token_id, dtype=torch.long, device=device)
        bos_embeds = self.transformer.model.embed_tokens(bos_tokens)

        bos_face_ids = torch.full((batch_size, 1), self.bos_token_id, dtype=torch.long, device=device)
        bos_pos_embeds = self.transformer.token_embed_positions(input_ids=bos_tokens, face_ids=bos_face_ids)
        bos_embeds = bos_embeds + bos_pos_embeds

        full_inputs_embeds = torch.cat(
            [processed_point_feature, cond_tokens_embeds, bos_embeds], 
            dim=1
        )
        prompt_length = full_inputs_embeds.shape[1]

        pad_attention_mask = torch.ones(
            (batch_size, self.cond_length),
            device=device,
            dtype=conditional_attn.dtype,
        )

        bos_attention_mask = torch.ones(
            (batch_size, 1), 
            device=device, 
            dtype=conditional_attn.dtype
        )

        attention_mask = torch.concatenate(
            #(pad_attention_mask, conditional_attn, bos_attention_mask),
            ( conditional_attn, pad_attention_mask, bos_attention_mask), 
            dim=1
        )

        generate_length = self.max_generation_length - self.cond_length
        
        net_device = next(self.parameters()).device
        outputs = (
            torch.ones(data_dict["image"].shape[0], generate_length)
            .long()
            .to(net_device)
            * self.eos_token_id
        )


        bos_input_ids = torch.full(
            (batch_size, 1), 
            self.bos_token_id, 
            dtype=torch.long, 
            device=device
        )

        
        # batch x ntokens
        if len(kwargs) > 0:
            results = self.transformer.generate(
                input_ids=bos_input_ids,
                inputs_embeds=full_inputs_embeds,
                max_new_tokens=generate_length,  # all faces plus two
                pad_token_id=self.pad_token_id,
                input_conditional_ids=input_conditional_ids,
                input_conditional_face_ids=conditional_face_ids,
                attention_mask=attention_mask,
                use_cache=True,
                speculator=speculator,
                **kwargs
            )
        else:
            results = self.transformer.generate(
                inputs_embeds=full_inputs_embeds,
                max_new_tokens=generate_length,  # all faces plus two
                input_ids=bos_input_ids,
                do_sample=False,
                top_k=50,
                top_p=0.95,
                pad_token_id=self.pad_token_id,
                input_conditional_ids=input_conditional_ids,
                input_conditional_face_ids=conditional_face_ids,
                attention_mask=attention_mask,
                use_cache=True,
                speculator=speculator,
            )


        outputs[:, : results.shape[1]] = results[:, :generate_length]
        # batch x ntokens ====> batch x ntokens x D
        outputs = outputs[:, 1:-1]  # eos and bos removed

        outputs[outputs == self.bos_token_id] = self.pad_id
        outputs[outputs == self.eos_token_id] = self.pad_id
        outputs[outputs == self.pad_token_id] = self.pad_id
        invalid_token_mask = (outputs == 1)
        outputs[invalid_token_mask] = self.pad_id
        outputs[outputs != self.pad_id] -= 3
        data_dict["gen_sequence"] = outputs
        gen_mesh = self.loop_detokenize(outputs)

        return gen_mesh