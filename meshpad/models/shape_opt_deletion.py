# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

from typing import List, Optional, Tuple, Union

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, OPTConfig
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.models.opt.modeling_opt import (
    OPTDecoder,
    OPTDecoderLayer,
    OPTForCausalLM,
    OPTLearnedPositionalEmbedding,
    OPTModel,
)
from transformers.utils import logging, replace_return_docstrings

from meshpad.models.base import OPTLoopEmbedding

logger = logging.get_logger(__name__)


class ShapeOPTConfig(OPTConfig):
    model_type = "shape_opt"


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/models/shape_opt.py
# changed to feed forward label prediction
class ShapeOPT(OPTForCausalLM):
    """ShapeOPT is a modified OPT causal language model for autoregressive mesh label prediction.

    This model replaces the standard language modeling head with a vertex-label
    prediction head. It processes sequences of mesh tokens and predicts labels
    for vertices based on face connectivity.
    """

    config_class = ShapeOPTConfig

    def __init__(self, config: ShapeOPTConfig):
        """Initializes the ShapeOPT model.

        Args:
            config (ShapeOPTConfig): Model configuration containing embedding sizes,
                number of discrete tokens, and maximum number of vertices.
        """
        super(OPTForCausalLM, self).__init__(config)
        self.model = ShapeOPTModel(config)
        self.n_discrete_size = config.n_discrete_size
        self.cat_token = self.n_discrete_size + 4
        self.switch_token = self.n_discrete_size + 3
        self.max_vertices = config.max_vertices
        self.lm_head = nn.Linear(config.word_embed_proj_dim * 3, 2, bias=False)
        # Initialize weights and apply final processing
        self.post_init()

    def init_weights(self):
        """
        If needed prunes and maybe initializes weights. If using a custom `PreTrainedModel`, you need to implement any
        initialization logic in `_init_weights`.
        """
        # Prune heads if needed
        if self.config.pruned_heads:
            self.prune_heads(self.config.pruned_heads)

        # Initialize weights
        self.apply(self._initialize_weights)

    @replace_return_docstrings(
        output_type=CausalLMOutputWithPast, config_class="OPTConfig"
    )
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        face_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""Runs a forward pass through the ShapeOPT model.

        Args:
            input_ids (torch.LongTensor, optional): Input token IDs of shape `(batch_size, seq_length)`.
            face_ids (torch.LongTensor, optional): Face connectivity IDs of shape `(batch_size, seq_length)`.
            attention_mask (torch.Tensor, optional): Attention mask of shape `(batch_size, seq_length)`.
            head_mask (torch.Tensor, optional): Head mask for selective attention masking.
            past_key_values (List[torch.FloatTensor], optional): Cached key/value states for faster decoding.
            inputs_embeds (torch.FloatTensor, optional): Precomputed input embeddings.
            labels (torch.LongTensor, optional): Not used; loss is computed elsewhere.
            use_cache (bool, optional): Whether to return past key values for autoregressive generation.
            output_attentions (bool, optional): Whether to return attention weights.
            output_hidden_states (bool, optional): Whether to return hidden states from all layers.
            return_dict (bool, optional): Whether to return a ModelOutput or a tuple.

        Returns:
            Union[Tuple, CausalLMOutputWithPast]: A tuple or ModelOutput containing:
                - logits (torch.FloatTensor): Vertex label logits.
                - past_key_values (tuple): Cached key/value states if `use_cache=True`.
                - hidden_states (tuple): Optional hidden states.
                - attentions (tuple): Optional attention weights.
        """
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model.decoder(
            input_ids=input_ids,
            face_ids=face_ids,
            attention_mask=attention_mask,
            head_mask=head_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        vert_mask = face_ids >= 4
        len_verts = vert_mask.shape[1]
        vert_outputs = outputs[0][:, -len_verts:][vert_mask].view(
            -1, 3, self.config.word_embed_proj_dim
        )
        vert_outputs = vert_outputs.reshape(-1, 3 * self.config.word_embed_proj_dim)
        logits = self.lm_head(vert_outputs).contiguous()

        loss = None

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ShapeOPTModel(OPTModel):
    config_class = ShapeOPTConfig

    def __init__(self, config: ShapeOPTConfig):
        super(OPTModel, self).__init__(config)
        self.decoder = ShapeOPTDecoder(config)
        # Initialize weights and apply final processing
        self.post_init()


class ShapeOPTDecoder(OPTDecoder):
    """A modified OPT decoder with mesh-specific embeddings.

    Adds loop embeddings (based on face connectivity) and conditional embeddings
    to the standard OPT decoding stack, enabling mesh-structured token sequences.
    """

    config_class = ShapeOPTConfig

    def __init__(self, config: ShapeOPTConfig):
        """Initializes the ShapeOPTDecoder.

        Args:
            config (ShapeOPTConfig): Configuration object containing embedding
                dimensions, vocabulary size, layer configuration, and mesh parameters.
        """
        super(OPTDecoder, self).__init__(config)
        self.config = config
        self.dropout = config.dropout
        self.layerdrop = config.layerdrop
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        assert config.word_embed_proj_dim == config.hidden_size
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.word_embed_proj_dim, self.padding_idx
        )
        self.hidden_size = config.hidden_size
        self.word_embed_proj_dim = config.word_embed_proj_dim
        self.n_discrete_size = config.n_discrete_size

        self.embed_positions = OPTLearnedPositionalEmbedding(
            config.max_position_embeddings, config.hidden_size
        )
        self.token_embed_positions = OPTLoopEmbedding(
            10, config.word_embed_proj_dim, self.n_discrete_size
        )  # padding_idx=self.padding_idx)

        self.face_per_token = config.face_per_token
        self.cond_length = config.cond_length
        self.cond_embed = nn.Embedding(2, config.word_embed_proj_dim)
        # Note that the only purpose of `config._remove_final_layer_norm` is to keep backward compatibility
        # with checkpoints that have been fine-tuned before transformers v4.20.1
        # see https://github.com/facebookresearch/metaseq/pull/164
        if config.do_layer_norm_before and not config._remove_final_layer_norm:
            self.final_layer_norm = nn.LayerNorm(
                config.hidden_size,
                elementwise_affine=config.layer_norm_elementwise_affine,
            )
        else:
            self.final_layer_norm = None

        self.layers = nn.ModuleList(
            [OPTDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"

        for layer in self.layers:
            layer.self_attn.is_causal = False

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        face_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        r"""Runs the ShapeOPTDecoder forward pass.

        This method handles three cases:
            1. Training: combines `inputs_embeds` and `input_ids` to form full embeddings.
            2. Generation: uses `input_ids` only, appending embeddings to existing sequences.
            3. Start of generation: uses `inputs_embeds` only.

        Args:
            input_ids (torch.LongTensor, optional): Input token IDs `(batch_size, seq_length)`.
            face_ids (torch.LongTensor, optional): Face connectivity indices `(batch_size, seq_length)`.
            attention_mask (torch.Tensor, optional): Attention mask `(batch_size, seq_length)`.
            head_mask (torch.Tensor, optional): Head mask `(num_layers, num_heads)`.
            past_key_values (List[torch.FloatTensor], optional): Cached key/value states for fast decoding.
            inputs_embeds (torch.FloatTensor, optional): Optional precomputed embeddings.
            use_cache (bool, optional): Whether to return past key values for autoregressive generation.
            output_attentions (bool, optional): Whether to return attention weights.
            output_hidden_states (bool, optional): Whether to return hidden states from each layer.
            return_dict (bool, optional): Whether to return a ModelOutput or a tuple.

        Returns:
            Union[Tuple, BaseModelOutputWithPast]: A tuple or ModelOutput containing:
                - last_hidden_state (torch.FloatTensor): Final hidden states `(batch_size, seq_length, hidden_dim)`.
                - past_key_values (tuple): Cached states if `use_cache=True`.
                - hidden_states (tuple): Optional tuple of intermediate states.
                - attentions (tuple): Optional tuple of attention weights per layer.
        """
        # OPT Decoder
        # print("used my Trans")
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        # Transformer Decoder
        if (
            input_ids is not None and inputs_embeds is not None
        ):  # when  train and first generate
            # assert self.training
            # assert False, "Not implemented"
            embeds_from_id = self.embed_tokens(input_ids)
            face_embeds = self.token_embed_positions(
                attention_mask=None,
                face_ids=face_ids,
                input_ids=input_ids,
                face_per_token=self.face_per_token,
            )  # when generation input_ids is bos here
            embeds_from_id += face_embeds

            inputs_embeds_length = inputs_embeds.shape[1]
            inputs_embeds = torch.concatenate([inputs_embeds, embeds_from_id], dim=1)
            total_length = inputs_embeds.shape[1]  # B x length x embeding
            cond_embed_query = torch.ones(
                (inputs_embeds.shape[0], total_length),
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            ).long()
            cond_embed_query[:, :inputs_embeds_length] = 0
            inputs_embeds = inputs_embeds + self.cond_embed(cond_embed_query)
        elif input_ids is not None:  # during generation
            assert not self.training
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
            inputs_embeds = self.embed_tokens(input_ids)
            face_embeds = self.token_embed_positions(
                attention_mask[:, self.cond_length :],
                face_ids,
                input_ids,
                self.face_per_token,
            )
            inputs_embeds += face_embeds
            cond_embed_query = torch.ones(
                (inputs_embeds.shape[0], inputs_embeds.shape[1]),
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            ).long()
            inputs_embeds = inputs_embeds + self.cond_embed(cond_embed_query)

        elif inputs_embeds is not None:  # start of generation
            # assert self.cond and not self.training
            assert not self.training
            self.token_embed_positions.init_state(inputs_embeds)
            total_length = inputs_embeds.shape[1]  # B x length x embeding
            cond_embed_query = torch.zeros(
                (inputs_embeds.shape[0], total_length),
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            ).long()
            inputs_embeds = inputs_embeds + self.cond_embed(cond_embed_query)
        else:
            raise ValueError(
                "You have to specify either decoder_input_ids or decoder_inputs_embeds"
            )

        past_key_values_length = (
            past_key_values[0][0].shape[2] if past_key_values is not None else 0
        )
        # required mask seq length can be calculated via length of past

        # embed positions
        assert attention_mask is not None
        causal_attention_mask = attention_mask if 0 in attention_mask else None

        pos_embeds = self.embed_positions(attention_mask, past_key_values_length)

        hidden_states = inputs_embeds + pos_embeds
        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        # check if head_mask has a correct number of layers specified if desired
        for attn_mask, mask_name in zip([head_mask], ["head_mask"]):
            if attn_mask is not None:
                if attn_mask.size()[0] != (len(self.layers)):
                    raise ValueError(
                        f"The `{mask_name}` should be specified for {len(self.layers)} layers, but it is for"
                        f" {head_mask.size()[0]}."
                    )

        for idx, decoder_layer in enumerate(self.layers):
            # add LayerDrop (see https://arxiv.org/abs/1909.11556 for description)
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.training:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:
                    continue

            past_key_value = (
                past_key_values[idx] if past_key_values is not None else None
            )

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_attention_mask,
                    head_mask[idx] if head_mask is not None else None,
                    None,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_attention_mask,
                    layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if self.final_layer_norm is not None:
            hidden_states = self.final_layer_norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache, all_hidden_states, all_self_attns]
                if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


AutoConfig.register("shape_opt", ShapeOPTConfig)
AutoModelForCausalLM.register(ShapeOPTConfig, ShapeOPT)
