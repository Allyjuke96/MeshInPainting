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

    def __init__(
        self,
        vocab_size=50272,
        hidden_size=768,
        num_hidden_layers=12,
        ffn_dim=3072,
        max_position_embeddings=2048,
        max_condition_length=1024,
        do_layer_norm_before=True,
        _remove_final_layer_norm=False,
        word_embed_proj_dim=None,
        dropout=0.1,
        attention_dropout=0.0,
        num_attention_heads=12,
        activation_function="relu",
        layerdrop=0.0,
        init_std=0.02,
        use_cache=True,
        pad_token_id=1,
        bos_token_id=2,
        eos_token_id=2,
        enable_bias=True,
        layer_norm_elementwise_affine=True,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            ffn_dim=ffn_dim,
            max_position_embeddings=max_position_embeddings,
            do_layer_norm_before=do_layer_norm_before,
            _remove_final_layer_norm=_remove_final_layer_norm,
            word_embed_proj_dim=word_embed_proj_dim,
            dropout=dropout,
            attention_dropout=attention_dropout,
            num_attention_heads=num_attention_heads,
            activation_function=activation_function,
            layerdrop=layerdrop,
            init_std=init_std,
            use_cache=use_cache,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            enable_bias=enable_bias,
            layer_norm_elementwise_affine=layer_norm_elementwise_affine,
            **kwargs,
        )
        self.max_condition_length = max_condition_length


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/models/shape_opt.py
# add speculator support
class ShapeOPT(OPTForCausalLM):
    """Autoregressive mesh prediction model based on OPT.

    Replaces the standard language modeling head with vertex-label prediction.
    Supports face-conditioned inputs and optional speculator-based token generation.

    Args:
        config (ShapeOPTConfig): Model configuration.
    """

    config_class = ShapeOPTConfig

    def __init__(self, config: ShapeOPTConfig):
        super(OPTForCausalLM, self).__init__(config)
        self.model = ShapeOPTModel(config)
        self.n_discrete_size = config.n_discrete_size
        self.cat_token = self.n_discrete_size + 4
        self.switch_token = self.n_discrete_size + 3
        self.max_vertices = config.max_vertices
        self.lm_head = nn.Linear(
            config.word_embed_proj_dim, config.vocab_size, bias=False
        )
        # Initialize weights and apply final processing
        self.post_init()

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
        input_conditional_ids: Optional[torch.LongTensor] = None,
        input_conditional_face_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        speculator=None,
        break_trigger=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""Forward pass for ShapeOPT.

        Args:
            input_ids (torch.LongTensor, optional): Input token IDs `(batch_size, sequence_length)`.
            face_ids (torch.LongTensor, optional): Face connectivity indices `(batch_size, sequence_length)`.
            attention_mask (torch.Tensor, optional): Attention mask `(batch_size, sequence_length)`.
            head_mask (torch.Tensor, optional): Head mask `(num_layers, num_heads)`.
            past_key_values (list, optional): Cached key/value states for fast decoding.
            inputs_embeds (torch.FloatTensor, optional): Precomputed embeddings.
            input_conditional_ids (torch.LongTensor, optional): Conditional input token IDs.
            input_conditional_face_ids (torch.LongTensor, optional): Conditional face IDs.
            labels (torch.LongTensor, optional): Labels for loss computation.
            use_cache (bool, optional): Whether to return past key values.
            output_attentions (bool, optional): Whether to return attention weights.
            output_hidden_states (bool, optional): Whether to return hidden states.
            return_dict (bool, optional): Whether to return a ModelOutput.
            speculator (object, optional): Optional speculator for vertex-aligned token prediction.
            break_trigger (dict, optional): Dictionary to signal early stopping of generation.

        Returns:
            Union[Tuple, CausalLMOutputWithPast]: Model logits, past key values,
            hidden states, and attention maps.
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
            input_conditional_ids=input_conditional_ids,
            input_conditional_face_ids=input_conditional_face_ids,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        logits = self.lm_head(outputs[0]).contiguous()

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

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor,
        stopping_criteria,
        generation_config,
        synced_gpus: bool,
        streamer,
        break_trigger={"value": False, "callback": None},
        **model_kwargs,
    ):
        r"""Generates sequences using multinomial sampling with optional speculator.

        Args:
            input_ids (torch.LongTensor): Initial input token IDs `(batch_size, sequence_length)`.
            logits_processor (LogitsProcessorList): Modifies prediction scores at each generation step.
            stopping_criteria (StoppingCriteriaList): Criteria to stop the generation loop.
            generation_config (GenerationConfig): Decoding configuration.
            synced_gpus (bool): Whether to synchronize GPUs in distributed generation.
            streamer (BaseStreamer, optional): Optional streamer to receive generated tokens.
            break_trigger (dict, optional): Dict with keys `value` and `callback` for early stopping.
            **model_kwargs: Additional arguments forwarded to `forward()`.

        Returns:
            Union[torch.LongTensor, dict]: Generated sequences and optionally scores,
            logits, attentions, hidden states, and past key values depending on
            `generation_config.return_dict_in_generate`.
        """
        # init values
        pad_token_id = generation_config._pad_token_tensor
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        return_dict_in_generate = generation_config.return_dict_in_generate
        max_length = generation_config.max_length
        has_eos_stopping_criteria = any(
            hasattr(criteria, "eos_token_id") for criteria in stopping_criteria
        )
        do_sample = generation_config.do_sample

        if "speculator" in model_kwargs and model_kwargs["speculator"] is not None:
            use_speculator = True
            speculator = model_kwargs["speculator"]
        else:
            use_speculator = False
            speculator = None

        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = (
            () if (return_dict_in_generate and output_attentions) else None
        )
        cross_attentions = (
            () if (return_dict_in_generate and output_attentions) else None
        )
        decoder_hidden_states = (
            () if (return_dict_in_generate and output_hidden_states) else None
        )

        # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
        if return_dict_in_generate and self.config.is_encoder_decoder:
            encoder_attentions = (
                model_kwargs["encoder_outputs"].get("attentions")
                if output_attentions
                else None
            )
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states")
                if output_hidden_states
                else None
            )

        # keep track of which sequences are already finished
        batch_size, cur_len = input_ids.shape
        this_peer_finished = False
        unfinished_sequences = torch.ones(
            batch_size, dtype=torch.long, device=input_ids.device
        )
        model_kwargs = self._get_initial_cache_position(input_ids, model_kwargs)

        while self._has_unfinished_sequences(
            this_peer_finished,
            synced_gpus,
            device=input_ids.device,
            cur_len=cur_len,
            max_length=max_length,
        ):
            if break_trigger["value"]:
                break
            # prepare model inputs
            if "past_key_values" in model_kwargs:
                past_kv_len = model_kwargs["past_key_values"][0][0].shape[2]
                current_input_len = (
                    model_kwargs["input_conditional_face_ids"].shape[1]
                    if "input_conditional_face_ids" in model_kwargs
                    else 0
                )
                current_input_len += (
                    model_kwargs["inputs_embeds"].shape[1] + input_ids.shape[1]
                )
                diff = current_input_len - past_kv_len
                # model_inputs:
                # past_key_values, input_ids, inputs_embeds=None, attention_mask, input_conditional_ids, input_conditional_face_ids, use_cache
                if diff == 1:
                    model_inputs = self.prepare_inputs_for_generation(
                        input_ids, **model_kwargs
                    )
                elif diff > 1:
                    model_inputs = self.prepare_inputs_for_generation(
                        input_ids, **model_kwargs
                    )
                    new_attention_mask = torch.cat(
                        [
                            model_inputs["attention_mask"],
                            torch.ones(
                                (batch_size, diff - 1),
                                device=model_inputs["attention_mask"].device,
                                dtype=model_inputs["attention_mask"].dtype,
                            ),
                        ],
                        dim=1,
                    )
                    model_inputs["attention_mask"] = new_attention_mask
                    model_kwargs["attention_mask"] = new_attention_mask
                    # new_input_ids = torch.cat([model_inputs["input_ids"], torch.zeros((batch_size, diff-1), device=model_inputs["input_ids"].device, dtype=model_inputs["input_ids"].dtype)], dim=1)
                    # new_input_ids[:, -diff:] = input_ids[:, -diff:]
                    new_input_ids = input_ids[:, -diff:]
                    model_inputs["input_ids"] = new_input_ids
                else:
                    raise ValueError(
                        "Past key values are longer than the current input"
                    )
            else:
                model_inputs = self.prepare_inputs_for_generation(
                    input_ids, **model_kwargs
                )

            # prepare variable output controls (note: some models won't accept all output controls)
            model_inputs.update(
                {"output_attentions": output_attentions} if output_attentions else {}
            )
            model_inputs.update(
                {"output_hidden_states": output_hidden_states}
                if output_hidden_states
                else {}
            )

            # forward pass to get next token
            outputs = self(
                **model_inputs, return_dict=True, output_hidden_states=use_speculator
            )

            # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )
            if synced_gpus and this_peer_finished:
                continue

            # Clone is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
            # (the clone itself is always small)
            next_token_logits = outputs.logits.clone()[:, -1, :].float()
            next_token_logits = next_token_logits.to(input_ids.device)

            # pre-process distribution
            next_token_scores = logits_processor(input_ids, next_token_logits)

            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,)
                        if self.config.is_encoder_decoder
                        else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            # token selection
            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                # TODO (joao): this OP throws "skipping cudagraphs due to ['incompatible ops']", find solution
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            # finished sentences should have their next token be a padding token
            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (
                    1 - unfinished_sequences
                )

            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            # run speculator
            if use_speculator:
                input_ids = self.speculator_append(
                    input_ids, next_tokens, speculator, outputs
                )
            if break_trigger["callback"] is not None:
                break_trigger["callback"](input_ids)
            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(
                input_ids, scores
            )
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
            del outputs

        if streamer is not None:
            streamer.end()

        if return_dict_in_generate:
            if self.config.is_encoder_decoder:
                return dict(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    encoder_attentions=encoder_attentions,
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_attentions=decoder_attentions,
                    cross_attentions=cross_attentions,
                    decoder_hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
            else:
                return dict(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
        else:
            return input_ids

    # vertex aligned speculator
    def speculator_append(self, input_ids, next_tokens, speculator, outputs):
        """Appends predicted tokens from a speculator to input sequence.

        Only supports batch size 1.

        Args:
            input_ids (torch.LongTensor): Current sequence `(1, seq_length)`.
            next_tokens (torch.LongTensor): Next predicted token IDs `(1,)`.
            speculator (object): Speculator model that generates vertex-aligned suffixes.
            outputs (dict): Model outputs containing hidden states.

        Returns:
            torch.LongTensor: Input sequence with appended speculator predictions.
        """
        assert input_ids.shape[0] == 1, "speculator supports only batch size 1"
        if torch.isin(
            next_tokens, torch.tensor([0, 1, 2, 131], device=next_tokens.device)
        ).any():
            return input_ids

        embeds = torch.cat(
            list(outputs["hidden_states"][k] for k in [6, 12, 18, 24]), dim=-1
        )
        label = next_tokens.unsqueeze(1)  # B x 1
        embeds = embeds[:, -1:]  # B x 1 x  4*embed_dim
        topk = [1] * speculator.n_predict
        n = 1
        preds = speculator.generate_suffixes(
            embeds.detach(), label, topk=topk, n=n
        )  # B x n x h
        preds = preds[:, 0]  # B x h
        input_ids = torch.cat([input_ids, preds], dim=1)
        return input_ids

    # # free speculator
    # def speculator_append(self, input_ids, next_tokens, speculator, outputs):
    #     embeds = torch.cat(list(outputs['hidden_states'][k] for k in [6,12,18,24]), dim=-1)
    #     label = next_tokens.unsqueeze(1) # B x 1
    #     embeds = embeds[:, -1:] # B x 1 x  4*embed_dim
    #     topk = [1] * speculator.n_predict
    #     n = 1
    #     preds = speculator.generate_suffixes(embeds.detach(), label,
    #             topk=topk, n=n) # B x n x h
    #     preds = preds[:, 0] # B x h
    #     is_eos = preds == 1
    #     is_eos[:, 0] = label == 1
    #     eos_mask = is_eos.cumsum(dim=1) >= 1
    #     preds[eos_mask] = 1
    #     input_ids = torch.cat([input_ids, preds], dim=1)
    #     return input_ids


class ShapeOPTModel(OPTModel):
    config_class = ShapeOPTConfig

    def __init__(self, config: ShapeOPTConfig):
        super(OPTModel, self).__init__(config)
        self.decoder = ShapeOPTDecoder(config)
        # Initialize weights and apply final processing
        self.post_init()


class ShapeOPTDecoder(OPTDecoder):
    """OPT decoder extended for mesh tokens and conditional embeddings.

    Handles face-based token embeddings, conditional sequence embeddings,
    and integrates positional embeddings for mesh generation.

    Args:
        config (ShapeOPTConfig): Model configuration.
    """

    config_class = ShapeOPTConfig

    def __init__(self, config: ShapeOPTConfig):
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
        self.embed_conditional_sequence_positions = OPTLearnedPositionalEmbedding(
            config.max_condition_length, config.hidden_size
        )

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

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def embed_positions_func(
        self, attention_mask, past_key_values_length, len_conditional_ids
    ):
        if len_conditional_ids == 0:
            return self.embed_positions(attention_mask, past_key_values_length)

        if past_key_values_length != 0:  # during generation
            return self.embed_positions(
                attention_mask[:, len_conditional_ids:],
                past_key_values_length - len_conditional_ids,
            )

        conditional_pos_embeds = self.embed_conditional_sequence_positions(
            attention_mask[:, :len_conditional_ids], 0
        )
        pos_embeds = self.embed_positions(attention_mask[:, len_conditional_ids:], 0)
        pos_embeds = torch.cat([conditional_pos_embeds, pos_embeds], dim=1)

        return pos_embeds

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        face_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        input_conditional_ids: Optional[torch.LongTensor] = None,
        input_conditional_face_ids: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        r"""Forward pass through the ShapeOPT decoder.

        Args:
            input_ids (torch.LongTensor, optional): Input token IDs `(batch_size, seq_length)`.
            face_ids (torch.LongTensor, optional): Face connectivity indices.
            attention_mask (torch.Tensor, optional): Attention mask `(batch_size, seq_length)`.
            head_mask (torch.Tensor, optional): Head mask for attention layers.
            past_key_values (list, optional): Cached key/value states for fast decoding.
            inputs_embeds (torch.FloatTensor, optional): Precomputed embeddings.
            input_conditional_ids (torch.LongTensor, optional): Conditional input tokens.
            input_conditional_face_ids (torch.LongTensor, optional): Conditional face IDs.
            use_cache (bool, optional): Whether to return past key values.
            output_attentions (bool, optional): Whether to return attention weights.
            output_hidden_states (bool, optional): Whether to return hidden states.
            return_dict (bool, optional): Whether to return a ModelOutput.

        Returns:
            Union[Tuple, BaseModelOutputWithPast]: Last hidden state, past key values,
            hidden states, and attention maps.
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

        len_conditional_ids = (
            0 if input_conditional_ids is None else input_conditional_ids.shape[1]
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

            if input_conditional_ids is not None:
                cond_sequence_embeds = self.embed_tokens(input_conditional_ids)
                cond_face_embeds = self.token_embed_positions(
                    attention_mask=None,
                    face_ids=input_conditional_face_ids,
                    input_ids=input_conditional_ids,
                    face_per_token=self.face_per_token,
                )
                cond_sequence_embeds += cond_face_embeds
                inputs_embeds = torch.cat([cond_sequence_embeds, inputs_embeds], dim=1)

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
        elif input_ids is not None:
            assert not self.training
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
            inputs_embeds = self.embed_tokens(input_ids)
            face_embeds = self.token_embed_positions(
                attention_mask[:, len_conditional_ids + self.cond_length :],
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

        elif inputs_embeds is not None:
            # assert self.cond and not self.training
            assert not self.training

            if input_conditional_ids is not None:
                cond_sequence_embeds = self.embed_tokens(input_conditional_ids)
                cond_face_embeds = self.token_embed_positions(
                    attention_mask=None,
                    face_ids=input_conditional_face_ids,
                    input_ids=input_conditional_ids,
                    face_per_token=self.face_per_token,
                )
                cond_sequence_embeds += cond_face_embeds
                inputs_embeds = torch.cat([cond_sequence_embeds, inputs_embeds], dim=1)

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

        pos_embeds = self.embed_positions_func(
            attention_mask, past_key_values_length, len_conditional_ids
        )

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
