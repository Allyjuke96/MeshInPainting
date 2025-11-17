# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import torch
from einops import rearrange, repeat
from third_party.MeshAnythingV2.meshanything_train.models.single_gpt import coor_discretize, undiscretize
from torch import nn
from transformers import AutoModelForCausalLM


class OPTLoopEmbedding(nn.Embedding):
    """Learned loop-aware positional embeddings.

    This module provides a positional embedding that supports the "loop"
    tokenization scheme used by the mesh tokenizer. It extends ``nn.Embedding``
    with internal state used to emit different category ids depending on the
    current loop progress. The implementation is adapted from
    ``third_party/MeshAnythingV2/meshanything_train/models/shape_opt.py`` and
    adjusted to support batch sizes greater than one.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, n_discrete_size: int):
        super().__init__(num_embeddings, embedding_dim)
        self.state = None
        self.loop_state = None
        self.n_discrete_size = n_discrete_size

    # adapted from third_party/MeshAnythingV2/meshanything_train/models/shape_opt.py
    # adapted to batch size > 1
    def forward(
        self, attention_mask=None, face_ids=None, input_ids=None, face_per_token=None
    ):
        """Return positional embeddings for token sequences.

        The function accepts either explicit ``face_ids`` (precomputed category
        ids) or a sequence of ``input_ids`` from which face/category ids are
        derived using internal loop state. ``input_ids`` is expected to have
        shape ``[batch_size, seq_len]``. When ``face_ids`` is provided the
        module simply forwards to the parent ``nn.Embedding``.
        """
        if face_ids is not None:
            return super().forward(face_ids)

        # assert input_ids.shape[1] == 1, "Only one token is allowed for loop embedding"
        assert self.state is not None, "State is not initialized"
        # zero as beginning
        batch_size = input_ids.shape[0]
        face_ids = input_ids.clone().detach()

        for current_sample_index_in_batch in range(batch_size):
            current_input_tokens = input_ids[current_sample_index_in_batch]

            idx_in_extra = torch.isin(
                current_input_tokens, torch.LongTensor([0, 1, 2]).to(input_ids.device)
            )
            for i in range(len(idx_in_extra)):
                if idx_in_extra[i]:
                    self.state[current_sample_index_in_batch] = 9  # init
                    self.loop_state[current_sample_index_in_batch] = 0
                else:
                    if current_input_tokens[i] == self.n_discrete_size + 3:
                        face_ids[current_sample_index_in_batch, i] = 3
                        self.state[current_sample_index_in_batch] = 9  # init
                        self.loop_state[current_sample_index_in_batch] = 0
                    else:
                        if self.state[current_sample_index_in_batch] == 0:
                            face_ids[current_sample_index_in_batch, i] = (
                                7 + self.loop_state[current_sample_index_in_batch] % 3
                            )
                        else:
                            self.state[current_sample_index_in_batch] -= 1
                            face_ids[current_sample_index_in_batch, i] = (
                                4 + self.loop_state[current_sample_index_in_batch] % 3
                            )
                        self.loop_state[current_sample_index_in_batch] += 1

        return super().forward(face_ids)

    def init_state(self, template_tensor):
        """Initialize internal loop state for a given batch template.

        The provided ``template_tensor`` is used only for its ``.device`` and
        batch size. This prepares ``self.state`` and ``self.loop_state`` so
        the forward path can compute categorical face ids for each batch
        element.
        """
        batch_size = template_tensor.shape[0]
        self.state = torch.zeros(
            (batch_size, 1), dtype=torch.long, device=template_tensor.device
        )
        self.state[...] = 9
        self.loop_state = torch.zeros(
            (batch_size, 1), dtype=torch.long, device=template_tensor.device
        )


# adapted from third_party/MeshAnythingV2/meshanything_train/models/single_gpt.py
# changed pcd conditioning network to image conditioning network
class MeshPadBase(nn.Module):
    """Base module for meshpad models.

    This class centralizes shared configuration, token handling, and utility
    routines used by higher-level model classes. The implementation is
    adapted from ``third_party/MeshAnythingV2/meshanything_train/models/single_gpt.py``
    and the conditioning network was switched from point-cloud to an image
    conditioning tower in this project.
    """

    OPT_CONFIG_CLS = None

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.vision_tower = torch.hub.load(
            "NVlabs/RADIO",
            "radio_model",
            version="radio_v2.5-h",
            progress=True,
            skip_validation=True,
        )
        #self.vision_tower = self.vision_tower.half()
        self.vision_tower.requires_grad_(False)
        self.cond_length = 199
        self.cond_dim = 1280

        self.n_discrete_size = args.n_discrete_size
        self.max_seq_ratio = self.args.max_seq_ratio
        self.face_per_token = 9
        self.pad_id = -1
        self.max_vertices = args.max_vertices

        self.max_length = int(
            args.n_max_triangles * self.face_per_token * self.max_seq_ratio
            + 3
            + self.cond_length
        )
        self.max_generation_length = int(
            args.gen_n_max_triangles * self.face_per_token * self.max_seq_ratio
            + 3
            + self.cond_length
        )
        self.max_condition_length = int(
            args.n_max_triangles * 0.5 * self.face_per_token * self.max_seq_ratio + 3
        )

        self.coor_continuous_range = (-0.5, 0.5)

        vocab_size = self.n_discrete_size + 4  # 4 for bos, eos, pad, &

        use_flash_attention_2 = True
        attn_implementation = "flash_attention_2"

        # use this if flash_attention_2 is not supported:
        # use_flash_attention_2 = False
        # attn_implementation = "sdpa"

        self.config = self.OPT_CONFIG_CLS.from_pretrained(
            args.llm,
            n_positions=self.max_length,
            max_position_embeddings=self.max_length,
            vocab_size=vocab_size,
            _attn_implementation=attn_implementation,
            max_condition_length=self.max_condition_length,
        )

        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2

        self.config.bos_token_id = self.bos_token_id
        self.config.eos_token_id = self.eos_token_id
        self.config.pad_token_id = self.pad_token_id
        self.config._attn_implementation = attn_implementation
        self.config.n_discrete_size = self.n_discrete_size
        self.config.face_per_token = self.face_per_token
        self.config.cond_length = self.cond_length
        self.config.max_vertices = args.max_vertices
        self.config.word_embed_proj_dim = self.config.hidden_size

        self.transformer = AutoModelForCausalLM.from_config(
            config=self.config, attn_implementation=attn_implementation
        )

        self.cond_head_proj = nn.Linear(self.cond_dim, self.config.word_embed_proj_dim)
        self.cond_proj = nn.Linear(self.cond_dim, self.config.word_embed_proj_dim)

        self.train()

    def loop_detokenize(self, input_ids, keep_label=None):
        """Convert a discrete token stream back into continuous coordinates.

        Given ``input_ids`` shaped ``[B, L]`` this routine reconstructs a
        dense tensor of continuous vertex coordinates using the inverse
        discretization function ``undiscretize``. The optional ``keep_label``
        mask can zero-out coordinates that should not be retained.

        Returns a tensor with shape ``[B, nf, nv, 3]`` where ``nv`` is 3
        (per-triangle) and ``nf`` is derived from the token length.
        """
        input_ids = input_ids.reshape(input_ids.shape[0], -1)  # B x L
        batch_size = input_ids.shape[0]
        continuous_coors = torch.zeros(
            (batch_size, self.args.n_max_triangles * 3 * 10, 3), device=input_ids.device
        )
        continuous_coors[...] = float("nan")
        for i in range(batch_size):
            current_input_tokens = input_ids[i]
            coor_loop_check = 0
            vertice_count = 0
            continuous_coors[i, :3, :] = torch.tensor(
                [[-0.1, 0.0, 0.1], [-0.1, 0.1, 0.2], [-0.3, 0.3, 0.2]],
                device=input_ids.device,
            )
            error_judge = 0
            for j, id in enumerate(current_input_tokens):
                if id == self.pad_id:
                    if coor_loop_check < 9:
                        error_judge = 1
                    if coor_loop_check % 3 != 0:
                        error_judge = 1
                    break
                elif id == self.n_discrete_size:
                    if coor_loop_check < 9:
                        error_judge = 1
                        break
                    if coor_loop_check % 3 != 0:
                        error_judge = 1
                        break
                    coor_loop_check = 0
                else:

                    if coor_loop_check % 3 == 0 and coor_loop_check >= 9:
                        continuous_coors[i, vertice_count] = continuous_coors[
                            i, vertice_count - 2
                        ]
                        continuous_coors[i, vertice_count + 1] = continuous_coors[
                            i, vertice_count - 1
                        ]
                        vertice_count += 2
                    continuous_coors[i, vertice_count, coor_loop_check % 3] = (
                        undiscretize(
                            id,
                            self.coor_continuous_range[0],
                            self.coor_continuous_range[1],
                            self.n_discrete_size,
                        )
                    )
                    if keep_label is not None and keep_label[i, j] == 0:
                        continuous_coors[i, vertice_count, coor_loop_check % 3] = float(
                            "nan"
                        )
                    if coor_loop_check % 3 == 2:
                        vertice_count += 1
                    coor_loop_check += 1
            if vertice_count <= 3:
                error_judge = 1

            if coor_loop_check % 3 != 0:
                error_judge = 1

            if error_judge:
                continuous_coors[i, -1, -1] = 0

        continuous_coors = rearrange(
            continuous_coors, "b (nf nv) c -> b nf nv c", nv=3, c=3
        )

        return continuous_coors  # b, nf, 3, 3

    def train(self, mode: bool = True):
        """Set training mode for model and freeze vision tower if present.

        The vision tower is used as a frozen feature extractor; when entering
        training mode we ensure the tower remains in evaluation mode so its
        parameters are not updated.
        """
        super().train(mode)
        if hasattr(self, "vision_tower"):
            self.vision_tower.eval()

    def pad_id_and_attn(self, input_ids, attention_mask, face_ids=None):  # same
        """Prepare input ids, face ids and attention mask for the transformer.

        This helper converts raw token ids into the format expected by the
        underlying Hugging Face transformer: it shifts visible token ids by
        +3 (reserving small ids for special tokens), inserts BOS/PAD tokens
        at the start/end, and constructs a matching ``face_ids`` tensor that
        selects positional/category embeddings. ``face_ids`` may be provided
        explicitly or computed from the token sequence.
        """
        input_ids = input_ids.clone()
        if face_ids is not None:
            face_ids = face_ids.clone()

        # reserve one space for `bos`, the pad_id will be replaced to `bos`
        batch_size = input_ids.shape[0]
        # place_holder = torch.ones_like(input_ids[:, [0]])   # batch x 1
        place_holder = torch.ones(
            (batch_size, 1), device=input_ids.device, dtype=input_ids.dtype
        )
        # prepare input_ids and attention_mask for transformers
        input_ids[
            attention_mask.bool()
        ] += 3  # 0 - num_tokens to 3 - num_tokens + 3, total: 0 - num_tokens + 3, num: numtokens + 4
        input_ids[~attention_mask.bool()] = (
            self.pad_token_id
        )  # in transformers pad token id is only used for init nn.embedding which we won't use
        if face_ids is None:
            face_ids = (
                repeat(
                    torch.arange(0, self.face_per_token, device=input_ids.device),
                    "f -> b (k f)",
                    b=input_ids.shape[0],
                    k=input_ids.shape[1] // self.face_per_token,
                )
                + 3
            )

        input_ids = torch.cat(
            (
                place_holder * self.bos_token_id,
                input_ids,
                place_holder * self.pad_token_id,
            ),
            dim=1,
        )
        input_ids[
            torch.arange(0, input_ids.shape[0]), attention_mask.sum(dim=1).long() + 1
        ] = self.eos_token_id

        face_ids[~attention_mask.bool()] = self.pad_token_id
        face_ids = torch.cat(
            (
                place_holder * self.bos_token_id,
                face_ids,
                place_holder * self.pad_token_id,
            ),
            dim=1,
        )
        face_ids[
            torch.arange(0, face_ids.shape[0]), attention_mask.sum(dim=1).long() + 1
        ] = self.eos_token_id

        attention_mask = torch.cat(
            (
                place_holder,
                place_holder,
                attention_mask,
            ),
            dim=1,
        )
        # length
        return input_ids, face_ids, attention_mask

    def process_image(self, image):
        """Encode input images using the frozen vision tower.

        Expects an image tensor of shape ``[B, 3, H, W]`` in ``[0., 1.]`` range.
        Returns a per-example conditioning embedding of shape
        ``[B, cond_length, proj_dim]`` where the first three positions are
        populated with a projected global feature and the remainder with the
        spatial projection.
        """
        # image: B x 3 x H x W, in [0., 1.]
        b = image.shape[0]
        global_feature, spatial_features = self.vision_tower(image)
        global_feature = global_feature.reshape(b, 3, 1280)

        encode_feature = torch.zeros(
            b,
            self.cond_length,
            self.config.word_embed_proj_dim,
            device=self.cond_head_proj.weight.device,
            dtype=self.cond_head_proj.weight.dtype,
        )
        encode_feature[:, :3] = self.cond_head_proj(global_feature)
        encode_feature[:, 3:] = self.cond_proj(spatial_features)

        return encode_feature

    def cut_pad_attn(self, input_ids, face_ids):
        """Truncate/pad input and return attention mask.

        This routine trims ``input_ids`` and ``face_ids`` to the maximum non-pad
        length present in the batch, then calls ``pad_id_and_attn`` to add the
        special tokens (BOS/EOS/PAD) and produce the final attention mask.
        Returns the tuple ``(input_ids, face_ids, attention_mask)`` ready for
        feeding into the transformer.
        """
        attention_mask = input_ids != self.pad_id

        sequence_max_length = attention_mask.sum(dim=1).max()

        input_ids = input_ids[:, :sequence_max_length]
        attention_mask = attention_mask[:, :sequence_max_length]
        face_ids = face_ids[:, :sequence_max_length]

        input_ids, face_ids, attention_mask = self.pad_id_and_attn(
            input_ids, attention_mask, face_ids=face_ids
        )
        return input_ids, face_ids, attention_mask
