import os as _os
import torch
from torch import nn
from typing import Optional, List, Union, Tuple
from transformers import LlamaConfig, LlamaForCausalLM, AutoConfig, AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import logging
from transformers import LlamaModel

# We import MeshPad specific embedding (if present in your base.py)
from meshpad.models.base import OPTLoopEmbedding 
from transformers.utils import logging, replace_return_docstrings

logger = logging.get_logger(__name__)


def face_ids_from_sequence(seq, n_discrete_size, vertex_indices_enabled=False):
    """Compute face categories for each token, matching the training tokenizer.

    A vertex reference occupies one token, while a new vertex uses three coordinates.
    """
    switch_token = n_discrete_size + 3          # 131: separator
    base_index = n_discrete_size + 6           # 134: first token index
    states = [0] * len(seq)
    v, c = 0, 0          # vertex in the strip, coordinated at the summit
    for pos, t in enumerate(seq):
        t = int(t)
        if t in (0, 1, 2):
            states[pos] = t
            v, c = 0, 0
        elif t == switch_token:
            states[pos] = 3
            v, c = 0, 0
        elif vertex_indices_enabled and t >= base_index:
            states[pos] = 16 + min(v, 3)
            v += 1
            c = 0
        else:
            states[pos] = 4 + 3 * min(v, 3) + c
            c += 1
            if c == 3:
                c = 0
                v += 1
    return states


class ShapeLlamaConfig(LlamaConfig):
    model_type = "shape_llama"

    def __init__(
        self,
        hidden_size=576, # remove if oom
        num_hidden_layers=24, # 12,#
        intermediate_size= 1536, # 2304,#
        num_attention_heads=12,# 9,#12,#
        num_key_value_heads=3,
        pad_token_id=2,
        bos_token_id=0,
        eos_token_id=1,
        attention_bias=True,
        mlp_bias=True,
        max_condition_length=1024,
        **kwargs,
    ):
        super().__init__(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            intermediate_size=intermediate_size,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            attention_bias = attention_bias,
            mlp_bias=mlp_bias,
            **kwargs,
        )
        self.max_condition_length = max_condition_length

class ShapeLlamaModel(LlamaModel):
    def __init__(self, config: ShapeLlamaConfig):
        super().__init__(config)
        # Replace language embedding with 3D coordinates
        self.post_init()

class ShapeLlama(LlamaForCausalLM):
    config_class = ShapeLlamaConfig

    def __init__(self, config: ShapeLlamaConfig):
        super().__init__(config)
        self.model = ShapeLlamaModel(config) # probably doesn't need it because the decoder is not manageable in llama
        # Replace or add embedding logic for faces Note: SmolLM2-135M ha hidden_size = 576
        self.n_discrete_size = config.n_discrete_size
        self.cat_token = self.n_discrete_size + 4
        self.switch_token = self.n_discrete_size + 3
        self.max_vertices = config.max_vertices
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        # 16 categories of face_id (0..15) with coordinates; 20 with vertex indices, which use
        # 16..19. getattr: old checkpoint configs don't have key, and changing the shape would
        # always make them load silently with random weights (strict=False).
        self.token_embed_positions = OPTLoopEmbedding(
            20 if getattr(config, "vertex_indices_enabled", False) else 16,
            config.hidden_size, config.n_discrete_size
        )
        
        
        # Layer to distinguish conditional tokens from generated
        self.cond_embed = nn.Embedding(2, config.hidden_size)
        
        # Alignment with MeshPad
        self.cond_length = config.cond_length
        self._mesh_pos_offset = None
        self._prompt_len = None
        self.post_init()


    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

        cache_length = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                cache_length = past_key_values.get_seq_length()
            else:
                cache_length = past_key_values[0][0].shape[2]

        # STEP 0: Initialization Prompt
        if cache_length == 0:
            # Save the exact length of the prompt (Image + Condition + BOS)
            self._prompt_len = inputs_embeds.shape[1] if inputs_embeds is not None else 0
            model_inputs["face_ids"] = None
            model_inputs["speculator"] = getattr(self, "_temp_speculator", None)
            return model_inputs

        # STEP > 0: Strict calculation of untried tokens How many tokens have been generated in
        # the KV Cache?
        tokens_in_cache = cache_length - getattr(self, "_prompt_len", 0)
        
        # How many new tokens (LLaMA + Speculator) do we have to process now?
        diff = input_ids.shape[1] - tokens_in_cache

        if diff > 0:
            # 1. OVERRID INPUT_IDS (We cut the new tokens exactly)
            sliced_input_ids = input_ids[:, -diff:]
            model_inputs["input_ids"] = sliced_input_ids

            # 2. Override WARNING MASK (Resolve Crash 206 vs 203) Let's create a pure mask of
            # only '1' long exactly what SGPA needs
            total_len = cache_length + diff
            model_inputs["attention_mask"] = torch.ones(
                (input_ids.shape[0], total_len),
                dtype=attention_mask.dtype if attention_mask is not None else torch.long,
                device=input_ids.device
            )

            # 3. Override Position IDS (Resolves the Time Drift and model loop)
            start_pos = cache_length
            new_pos_ids = torch.arange(start_pos, start_pos + diff, dtype=torch.long, device=input_ids.device)
            model_inputs["position_ids"] = new_pos_ids.unsqueeze(0).expand(input_ids.shape[0], -1)
        else:
            sliced_input_ids = model_inputs.get("input_ids", input_ids)
            diff = sliced_input_ids.shape[1]

        # STATENESS OF FACE_IDS
        batch_size = input_ids.shape[0]
        full_face_ids = torch.full_like(sliced_input_ids, self.config.pad_token_id)
        switch_token = self.n_discrete_size + 3  # 131

        # With --vertex_indices_enabled the count can NOT be N//3: a re-used vertex occupies a
        # position instead of three, so arithmetic on tokens desynchronizes the vertex index and
        # the model receives the wrong categories for the rest of the strip. You walk on the
        # VERTIC, exactly as it does "tokenize_did with its "split_flag" .
        vertex_indices_enabled = bool(getattr(self.config, "vertex_indices_enabled", False))

        start_index = input_ids.shape[1] - diff
        for b in range(batch_size):
            # A single pass over the entire sequence instead of a search for each position: same
            # result, linear cost instead of quadratic.
            states = face_ids_from_sequence(
                input_ids[b].tolist(), self.n_discrete_size, vertex_indices_enabled
            )
            for i in range(diff):
                full_face_ids[b, i] = states[start_index + i]

        model_inputs["face_ids"] = full_face_ids
        model_inputs["speculator"] = getattr(self, "_temp_speculator", None)

        return model_inputs
    
   
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class="LlamaConfig")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        face_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        input_conditional_ids: Optional[torch.LongTensor] = None,
        input_conditional_face_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        speculator: Optional[torch.nn.Module] = None,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""Forward pass for ShapeLlama.
        Args:
            input_ids (torch.LongTensor, optional): Input token IDs `(batch_size, sequence_length)`.
            face_ids (torch.LongTensor, optional): Face connectivity indices `(batch_size, sequence_length)`.
            attention_mask (torch.Tensor, optional): Attention mask `(batch_size, sequence_length)`.
            past_key_values (list, optional): Cached key/value states for fast decoding.
            inputs_embeds (torch.FloatTensor, optional): Precomputed embeddings.
            input_conditional_ids (torch.LongTensor, optional): Conditional input token IDs.
            input_conditional_face_ids (torch.LongTensor, optional): Conditional face IDs.
            labels (torch.LongTensor, optional): Labels for loss computation.
            use_cache (bool, optional): Whether to return past key values.
            output_attentions (bool, optional): Whether to return attention weights.
            output_hidden_states (bool, optional): Whether to return hidden states.
            return_dict (bool, optional): Whether to return a ModelOutput.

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
            else self.training # True# False #self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        has_cache = past_key_values is not None
        has_embeds = inputs_embeds is not None
        has_ids = input_ids is not None
        has_faces = face_ids is not None
        

        if not has_cache:
            # We only use input_ids or inputs_embeds to extract batch_size and device
            tensor_for_init = input_ids if input_ids is not None else inputs_embeds
            if tensor_for_init is not None:
                self.token_embed_positions.init_state(tensor_for_init)
        if input_ids is not None:
            # Let's see the first 10 tokens: are they sensible numbers (e.g. 4, 150, 200) or
            # always the same (e.g. 0, 0, 0)?

            if inputs_embeds is not None:
                # Let's see the mean and the variance: if the average is 0 and the variance is
                # 0, the embeddings are "dead" Let's see if there are any NaNs before even
                # entering the transformer
                if inputs_embeds.shape[1] == 0:
                    inputs_embeds = None
                
                if torch.isnan(inputs_embeds).any():
                    print("!! Inputs_embeds they already contain NaN before the model !!!")
        # ADD THIS CONTROL
        if inputs_embeds is None and input_ids is not None:
                # Absolute security fallback: If the state is still None, initialize it
            if self.token_embed_positions.state is None:
                self.token_embed_positions.init_state(input_ids)

            # We create embeddings
            inputs_embeds = self.model.embed_tokens(input_ids)
            
            pos_embeds = self.token_embed_positions(input_ids=input_ids, face_ids=face_ids)
            inputs_embeds = inputs_embeds + pos_embeds

            
            # ADD THIS:
            if self.training:
                inputs_embeds.requires_grad_(True)
            
            # Hide Llama Input_ids

        outputs = self.model(
            input_ids=None if inputs_embeds is not None else input_ids, # input_ids,
            face_ids=face_ids,
            attention_mask=attention_mask,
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
    
    def generate(self, *args, **kwargs):
        # 1. Let's take the speculator from the parameters (as OPT did)
        speculator = kwargs.pop("speculator", None)
        
        # 2. Hide it inside kwargs so HuggingFace doesn't get angry
        if speculator is not None:
            kwargs["speculator"] = speculator

        self._temp_speculator = speculator
        self._temp_accumulated_embeds = None  # Reset accumulation at each generated call
        # 3. Call the original LLAMA generate Now it will pass kwargs to
        # prepare_inputs_for_generation
        return super().generate(*args, **kwargs)
    
    def is_real_x(self, token_id):
        # A token is a real X if it is in the coordinate range (3-127) and is not a special
        # token (0.1.2) or separator (131)
        t = token_id.item()
        return 3 <= t < self.n_discrete_size

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor,
        stopping_criteria,
        generation_config,
        synced_gpus: bool,
        streamer,
        break_trigger=None,
        **model_kwargs,
    ):


        if break_trigger is None:
            break_trigger = {"value": False, "callback": None}
            
        pad_token_id = generation_config.pad_token_id
        if pad_token_id is None and hasattr(generation_config, "_pad_token_tensor"):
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


        # TEST NO-SPECULATOR: LLAMA generates all three axes on its own. Put USE_SPECULATOR =
        # True to return to original behavior. Attention: with the speculator off, the
        # generation makes 3x forward passes (one token at a time instead of X + Y/Z mirrored),
        # so inference becomes about 3 times slower. Enable it with the environment variable
        # MESHPAD_SPECULATOR=1 and pass a speculator to generate(). The default remains
        # off, so the validation in progress within the training does not change meter in half
        # run.
        USE_SPECULATOR = _os.environ.get("MESHPAD_SPECULATOR", "0") == "1"

        if USE_SPECULATOR and "speculator" in model_kwargs and model_kwargs["speculator"] is not None:
            use_speculator = True
            speculator = model_kwargs["speculator"]
        else:
            use_speculator = False
            speculator = None

        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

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
            
            # Llama compatible cache management (DynamicCache)
            
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
            # -------------------------------------------------------


            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            
            model_inputs["output_hidden_states"] = True  # Always, if we use the speculator
            outputs = self(**model_inputs, return_dict=True)

            # EMBEDDINGS ACCUMULUM (SPIPLATOR RULLIN)
            hidden_states = outputs.hidden_states if hasattr(outputs, "hidden_states") else outputs["hidden_states"]
            new_embeds = torch.cat([hidden_states[-4], hidden_states[-3], hidden_states[-2], hidden_states[-1]], dim=-1)
            
            if getattr(self, "_temp_accumulated_embeds", None) is None:
                self._temp_accumulated_embeds = new_embeds
            else:
                self._temp_accumulated_embeds = torch.cat([self._temp_accumulated_embeds, new_embeds], dim=1)
            # ----------------------------------------------------------

            model_kwargs = self._update_model_kwargs_for_generation(
                outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
            )
            if synced_gpus and this_peer_finished:
                continue

            next_token_logits = outputs.logits.clone()[:, -1, :].float()
            next_token_logits = next_token_logits.to(input_ids.device)


            next_token_scores = logits_processor(input_ids, next_token_logits)


            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (outputs.attentions,)
                if output_hidden_states:
                    decoder_hidden_states += (outputs.hidden_states,)

            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            
            # CALLED TO THE SPECULATOR
            if use_speculator:
                              
                input_ids = self.speculator_append(input_ids, next_tokens, speculator, outputs)


            if break_trigger is not None and break_trigger.get("callback") is not None:
                break_trigger["callback"](input_ids)
                
            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1

            del outputs

        if streamer is not None:
            streamer.end()

        if return_dict_in_generate:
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


    def speculator_append(self, input_ids, next_tokens, speculator, outputs):
        assert input_ids.shape[0] == 1, "speculator supports only batch size 1"
        
        # We do not apply the speculator on special tokens
        special_tokens = torch.tensor([0, 1, 2, 131], device=next_tokens.device)
        if torch.isin(next_tokens, special_tokens).any():
            return input_ids

        # 1. Hidden states recovery of the last generated token (X)
        hidden_states = outputs.hidden_states if hasattr(outputs, "hidden_states") else outputs["hidden_states"]
        embeds_X = torch.cat([
            hidden_states[-4], hidden_states[-3], hidden_states[-2], hidden_states[-1]
        ], dim=-1)[:, -1:]  # Shape [1, 1, 576*4]

        # 2. We build the label exactly like in training: [X, pad, pad]
        pad_tokens = torch.full((1, 2), 2, dtype=next_tokens.dtype, device=next_tokens.device)
        spec_label = torch.cat([next_tokens.unsqueeze(1), pad_tokens], dim=1)  # Shape [1, 3]

        # 3. One forward pass, identical to the training
        with torch.no_grad():
            preds = speculator(embeds_X.detach(), spec_label)
        # preds[0]: logs for Y, shape [1, seq, vocab] preds[1]: logs for Z, shape [1, seq,
        # vocab]

        y_logits = preds[0][0, 0]  # batch 0, position 0 → logits Y
        z_logits = preds[1][0, 0]  # batch 0, position 0 → logits Z

        # 4. Greedy decoding (deterministic, consistent with overfitting)
        y_pred = torch.argmax(y_logits).view(1, 1)
        z_pred = torch.argmax(z_logits).view(1, 1)

        # 5. Debug
        temperature = 0.8
        y_probs = torch.nn.functional.softmax(y_logits/ temperature, dim=-1)
        z_probs = torch.nn.functional.softmax(z_logits/ temperature, dim=-1)
        y_top_val, y_top_idx = torch.topk(y_probs, 5)
        z_top_val, z_top_idx = torch.topk(z_probs, 5)
        if _os.environ.get("MESHPAD_SPEC_DEBUG", "0") == "1":
            print(f"Y top5: idx={y_top_idx.tolist()} prob={[round(p, 3) for p in y_top_val.tolist()]}")
            print(f"Z top5: idx={z_top_idx.tolist()} prob={[round(p, 3) for p in z_top_val.tolist()]}")


        # 6. We attach Y and Z to the sequence.
        full_preds = torch.cat([y_pred, z_pred], dim=1)
        input_ids = torch.cat([input_ids, full_preds], dim=1)

        return input_ids


# Registration to allow loading via AutoModel
AutoConfig.register("shape_llama", ShapeLlamaConfig)
AutoModelForCausalLM.register(ShapeLlamaConfig, ShapeLlama)