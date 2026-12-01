# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import os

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
        # Restore wrong face_id scheme (coincidence with dataset 20%) to compare before/after
        # correction without re-adding.
        self.legacy_face_ids = os.environ.get("MESHPAD_LEGACY_FACE_IDS", "0") == "1"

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
        # WARNING: in generation this branch is ALWAYS the one taken. Face_ids come from
        # preparing_inputs_for_generation in shape_llama_addition.py, which calculates them
        # without status and coincides with the dataset scheme on 100% of positions (verified on
        # 35.710 token, October 9, 2026). The state machine below is NOT ever performed: it is
        # dead code inherited from MeshAnythingV2. Don't deduce anything about behavior in
        # generation without first instrumentalizing it.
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
                        # CORRECTION (October 8, 2026) The dataset writes 4.12 for the three
                        # vertices of the opening face and 13.15 for the continuous vertices.
                        # This machine produced 4,5,6 repeats and then 7,8,9: measured,
                        # coinciding with the dataset on 20% of positions. In generation, the
                        # model was then given categories that had another meaning in training
                        # -- in particular, each continuous vertex was labeled as "second vertex
                        # of a new face." With correction: 100%. only for comparison A/B.
                        _st = self.state[current_sample_index_in_batch]
                        _lp = self.loop_state[current_sample_index_in_batch] % 3
                        if getattr(self, "legacy_face_ids", False):
                            if _st == 0:
                                face_ids[current_sample_index_in_batch, i] = 7 + _lp
                            else:
                                self.state[current_sample_index_in_batch] -= 1
                                face_ids[current_sample_index_in_batch, i] = 4 + _lp
                        else:
                            if _st == 0:
                                face_ids[current_sample_index_in_batch, i] = 13 + _lp
                            else:
                                face_ids[current_sample_index_in_batch, i] = (
                                    4 + 3 * ((9 - _st) // 3) + _lp
                                )
                                self.state[current_sample_index_in_batch] -= 1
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

    SHAPE_LLAMA_CONFIG_CLS = None
    def __init__(self, args):
        super().__init__()

        self.args = args
        # Point-cloud conditioning uses the frozen MeshAnything encoder.
        self.cond_mode = getattr(args, "cond_mode", "sketch")
        self.use_point_cloud = self.cond_mode == "point_cloud"
        if self.use_point_cloud:
            # RADIO isn't even built: 2486 MiB of weights are not useful in this regime.
            from meshpad.models.point_encoder import load_point_encoder
            self.point_encoder = load_point_encoder(
                getattr(args, "point_encoder_weights", None))
            self.cond_length = 257          # the length of their encoder
            self.cond_dim = 768
        else:
            self.vision_tower = torch.hub.load(
                "NVlabs/RADIO",
                "radio_model",
                version="radio_v2.5-h",
                progress=True,
                skip_validation=True,
            )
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
        
        
        # Normal: 0 bos, 1 eos, 2 pad, 3..130 coordinates, 131 separator -> 132. With
        # --vertex_indices_enabled you add max_token index for vertex indices, which in the
        # dataset space start from n_discrete_size+3 and in the model space from
        # n_discrete_size+6.
        self.vertex_indices_enabled = bool(getattr(args, "vertex_indices_enabled", False))
        self.max_index = int(getattr(args, "max_index", 512))
        vocab_size = self.n_discrete_size + 4  # 4 for bos, eos, pad, &
        if self.vertex_indices_enabled:
            vocab_size = self.n_discrete_size + 6 + self.max_index

        use_flash_attention_2 = True
        attn_implementation = "flash_attention_2"


        # IMPORTANT: Here you will have to load the pre-trained VQ-VAE weights!
        
        # Lock the autoencoder, you don't have to train with LLAMA

        # use this if flash_attention_2 is not supported:

        attn_implementation = "sdpa"

        self.config = self.SHAPE_LLAMA_CONFIG_CLS(
            vocab_size=vocab_size,                # Your vocabulary (128 + special)
            # MODEL SIZE, parameterizable by command line 152,8M parameters, test 51.5% on 9998
            # mesh. getattr serves to not break the loading of old checkpoints, whose args.yaml
            # do not have these keys. Tested and discarded: 18 layers x ffn 3072 (156M) -> test
            # 50.5% vs 51.5%, 22 comparisons, mean delta -0,83. With equal parameters the depth
            # beats width.
            hidden_size=getattr(args, "hidden_size", 768),
            num_hidden_layers=getattr(args, "n_layers", 30),
            intermediate_size=getattr(args, "ffn_size", 1536),
            num_attention_heads=getattr(args, "n_heads", 12),
            num_key_value_heads=getattr(args, "n_kv_heads", 3),
            max_position_embeddings=2048,         # 2048 is more than enough for a pyramid
            attention_bias=True,
            mlp_bias=True,
            max_condition_length=self.max_condition_length,
        )

        # CRUCIAL UPDATE: We extend the position limit to avoid warning/error of 8192 tokens We
        # set a security value (e.g. 12288) or use self.max_length


#--------MINE----------
        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2

        self.config.bos_token_id = self.bos_token_id
        self.config.eos_token_id = self.eos_token_id
        self.config.pad_token_id = self.pad_token_id
        self.config._attn_implementation = attn_implementation
        self.config.n_discrete_size = self.n_discrete_size
        self.config.vertex_indices_enabled = self.vertex_indices_enabled
        self.config.max_index = self.max_index
        self.config.face_per_token = self.face_per_token
        self.config.cond_length = self.cond_length
        self.config.max_vertices = args.max_vertices
        self.config.word_embed_proj_dim = self.config.hidden_size

        self.transformer = AutoModelForCausalLM.from_config(
            config=self.config, attn_implementation=attn_implementation
        )

        self.cond_head_proj = nn.Linear(self.cond_dim, self.config.word_embed_proj_dim)
        # with clouds the projection receives [latent, latent form] concatenated, as
        # MeshAnything does: double input
        self.cond_proj = nn.Linear(self.cond_dim * (2 if self.use_point_cloud else 1),
                                   self.config.word_embed_proj_dim)
        self.vision_norm = nn.LayerNorm(self.config.word_embed_proj_dim)

        # Match image and mesh token scales A LayerNorm produces unit-variation
        # output per size, then standard for token ~sqrt(768) = 27.6. Embedded mesh tokens,
        # initialized with initializer_range=0.02, have ~0.79 norm. Without scaling, the 199
        # token image enter the residual stream with ~35x the magnitude of those meshes and, as
        # cond_proj to init is random, they are noise at high amplitude: the fastest way to
        # lower the loss becomes suppressing them instead of using them. Once the gradient to
        # the visual branch is removed, the projections remain at the init and the conditioning
        # no longer recovers. Measured on the run train_08_10-28-09: swapping sketches in the
        # batch changed the loss of 0.3%, and vision_norm.weight was still 0.996 after 530
        # steps. The weight remains learning: the model can raise it if needed.
        with torch.no_grad():
            self.vision_norm.weight.fill_(self.config.initializer_range)

        self.train()

    def loop_detokenize(self, input_ids, keep_label=None):
        """Convert a discrete token stream back into continuous coordinates.

        Given ``input_ids`` shaped ``[B, L]`` this routine reconstructs a
        dense tensor of continuous vertex coordinates using the inverse
        discretization function ``undiscretize``. The optional ``keep_label``
        mask can zero-out coordinates that should not be retained.

        Returns a tensor with shape ``[B, nf, nv, 3]`` where ``nv`` is 3
        (per-triangle) and \"nfÂ" is derived from the token length.
        """
        input_ids = input_ids.reshape(input_ids.shape[0], -1)  # B x L
        batch_size = input_ids.shape[0]
        continuous_coors = torch.zeros(
            (batch_size, self.args.n_max_triangles * 3 * 10, 3), device=input_ids.device
        )
        continuous_coors[...] = float("nan")
        # The vertex table follows the tokenizer. Only explicit coordinates add an entry.
        vertex_indices_enabled = bool(getattr(self, "vertex_indices_enabled", False))
        base_index = self.n_discrete_size + 3      # 131 in the dataset space
        for i in range(batch_size):
            current_input_tokens = input_ids[i]
            coor_loop_check = 0
            vertex_count = 0
            tab = []          # continuous coordinates of the emitted vertices, in order
            tab_views = {}    # bin tern -> index, not to record twice
            bin_current = []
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
                elif vertex_indices_enabled and id >= base_index:
                    k = int(id) - base_index
                    # An index can only reach full vertex and must aim for an already recorded
                    # vertex: if not, the sequence is malformed and the mesh should be
                    # discarded, not guessed.
                    if coor_loop_check % 3 != 0 or k >= len(tab):
                        error_judge = 1
                        break
                    if coor_loop_check >= 9:
                        continuous_coors[i, vertex_count] = continuous_coors[
                            i, vertex_count - 2
                        ]
                        continuous_coors[i, vertex_count + 1] = continuous_coors[
                            i, vertex_count - 1
                        ]
                        vertex_count += 2
                    continuous_coors[i, vertex_count] = tab[k]
                    if keep_label is not None and keep_label[i, j] == 0:
                        continuous_coors[i, vertex_count] = float("nan")
                    vertex_count += 1
                    coor_loop_check += 3
                else:

                    if coor_loop_check % 3 == 0 and coor_loop_check >= 9:
                        continuous_coors[i, vertex_count] = continuous_coors[
                            i, vertex_count - 2
                        ]
                        continuous_coors[i, vertex_count + 1] = continuous_coors[
                            i, vertex_count - 1
                        ]
                        vertex_count += 2
                    continuous_coors[i, vertex_count, coor_loop_check % 3] = (
                        undiscretize(
                            id,
                            self.coor_continuous_range[0],
                            self.coor_continuous_range[1],
                            self.n_discrete_size,
                        )
                    )
                    if keep_label is not None and keep_label[i, j] == 0:
                        continuous_coors[i, vertex_count, coor_loop_check % 3] = float(
                            "nan"
                        )
                    if vertex_indices_enabled:
                        bin_current.append(int(id))
                    if coor_loop_check % 3 == 2:
                        if vertex_indices_enabled:
                            key = tuple(bin_current)
                            bin_current = []
                            if key not in tab_views:
                                tab_views[key] = len(tab)
                                tab.append(continuous_coors[i, vertex_count].clone())
                        vertex_count += 1
                    coor_loop_check += 1
            if vertex_count <= 3:
                error_judge = 1

            if coor_loop_check % 3 != 0:
                error_judge = 1

            if error_judge:
                continuous_coors[i, -1, -1] = 0

        continuous_coors = rearrange(
            continuous_coors, "b (nf nv) c -> b nf nv c", nv=3, c=3
        )

        return continuous_coors  # b, nf, 3, 3

    def loop_detokenize_vq(self, input_ids, keep_label=None):
        """
        Decoding the sequences generated using MeshAutoencoder.
        Input tokens have already been cleaned and shifted (-3) by MeshPadAdd.generated().
        """
        device = input_ids.device
        batch_size = input_ids.shape[0]
        
        # 1. Filter: MeshPadAdd set invalid/padding tokens to -1 (self.pad_id) We only hold
        # tokens < 0 and below the VQ-VAE vocabulary size
        valid_mask = (input_ids >= 0) & (input_ids < self.autoencoder.codebook_size)
        
        continuous_coors_list = []
        max_faces = 0
        
        for b in range(batch_size):
            # 2. Let's extract the pure token sequence for the single mesh
            codes_b = input_ids[b][valid_mask[b]].unsqueeze(0)
            
            if codes_b.shape[1] == 0:
                continuous_coors_list.append(torch.zeros((0, 3, 3), device=device))
                continue
                
            with torch.no_grad():
                try:
                    # 3. VQ-VAE decoding
                    continuous_coors, _ = self.autoencoder.decode(codes_b)
                    # meshgpt-pytorch returns [1, num_faces, 3, 3]. Let's remove the batch dim.
                    mesh_coors = continuous_coors.squeeze(0)
                except Exception as e:
                    print(f"VQ-VAE decoding error: {e}")
                    mesh_coors = torch.zeros((1, 3, 3), device=device)
            
            if mesh_coors.shape[0] > max_faces:
                max_faces = mesh_coors.shape[0]
                
            continuous_coors_list.append(mesh_coors)

        # 4. Batch reconstruction [B, max_faces, 3, 3] expected by the system
        max_faces = max(max_faces, 1) 
        batched_continuous_coors = torch.zeros((batch_size, max_faces, 3, 3), device=device)
        
        for b, coors in enumerate(continuous_coors_list):
            num_f = coors.shape[0]
            if num_f > 0:
                batched_continuous_coors[b, :num_f] = coors
                
        return batched_continuous_coors

    def train(self, mode: bool = True):
        """Set training mode for model and freeze vision tower if present.

        The vision tower is used as a frozen feature extractor; when entering
        training mode we ensure the tower remains in evaluation mode so its
        parameters are not updated.
        """
        super().train(mode)
        if hasattr(self, "point_encoder"):
            self.point_encoder.eval()
        if hasattr(self, "vision_tower"):
            self.vision_tower.eval()
            # = model.eval() is assigned None (eval() returns the value of train()).
        return self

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

    def debug_radio_to_text(self, spatial_features, filename="demo/outputs/train_sample_0.txt"):
        """
        Analyze RADIO's features and write a representation 
        intensity in the file train_sample.txt.
        """
        import torch
        
        # 1. We calculate the energy of the (normal) spatial_features: [B, N, C]
        feat = spatial_features[0].detach().cpu()
        energy = feat.pow(2).mean(dim=-1).sqrt()
        
        # 2. Normalize between 0 and 9 for quick text visualization
        energy_norm = (energy - energy.min()) / (energy.max() - energy.min() + 1e-6)
        energy_ints = (energy_norm * 9).int()
        
        # 3. Suppose a square grid (e.g. 32x32)
        grid_size = int(energy_ints.shape[0]**0.5)
        grid = energy_ints.view(grid_size, grid_size).tolist()
        
        # 4. Hang to Train_Sample.txt file
        with open(filename, "a") as f:
            f.write("\n\n=== RADIO FEATURE MAP (DEBUG) ===\n")
            f.write(f"Grid Size: {grid_size}x{grid_size}\n")
            for row in grid:
                # We create a row of numbers (0=empty, 9=maximum activation)
                line = "".join(str(v) for v in row)
                f.write(line + "\n")
            f.write("=================================\n")

    def debug_radio_to_image(self, spatial_features, iteration):
        """
        Transform RADIO's features into a real PNG image.
        """
        try:
            import torch
            import numpy as np
            from PIL import Image
            import os

            # 1. Calculation of energy and standardisation
            feat = spatial_features[0].detach().cpu()
            energy = feat.pow(2).mean(dim=-1).sqrt()
            
            # Standardisation 0-255
            energy_min = energy.min()
            energy_max = energy.max()
            energy_norm = (energy - energy_min) / (energy_max - energy_min + 1e-6)
            energy_255 = (energy_norm * 255).byte().numpy()

            # 2. Reshape in grid (14x14)
            grid_size = int(energy_255.shape[0]**0.5)
            img_array = energy_255.reshape(grid_size, grid_size)

            # 3. Create image and resize to see it better (e.g. 140x140 instead of 14x14)
            img = Image.fromarray(img_array, mode='L')
            img = img.resize((224, 224), resample=Image.NEAREST)

            # 4. Saving
            os.makedirs("demo/outputs/radio_viz", exist_ok=True)
            img_path = f"demo/outputs/radio_viz/feature_step_{iteration}.png"
            img.save(img_path)
            
            # Optional: Save the color version if you want to see it better Use a viridis
            # colormap or hot if you have matplotlib installed
        except Exception as e:
            print(f"RADIO display error: {e}")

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

        #    cond_length: {} \
        #    word_embed_proj_dim: {}".format(b, self.cond_length, self.config.word_embed_proj_dim))
        encode_feature[:, :3] = self.cond_head_proj(global_feature)
        encode_feature[:, 3:] = self.cond_proj(spatial_features)
        encode_feature = self.vision_norm(encode_feature)
        return encode_feature

    def process_points(self, point_cloud):
        """Encode normalized point coordinates and normals with the frozen MeshAnything encoder.

        Apply the same projection and normalization used by the sketch branch.
        """
        b = point_cloud.shape[0]
        with torch.no_grad():
            lat = self.point_encoder.encode_latents(point_cloud)
            shape_info = self.point_encoder.to_shape_latents(lat[:, 1:])
        encode_feature = torch.zeros(
            b, self.cond_length, self.config.word_embed_proj_dim,
            device=self.cond_head_proj.weight.device,
            dtype=self.cond_head_proj.weight.dtype,
        )
        encode_feature[:, 0] = self.cond_head_proj(lat[:, 0].to(encode_feature.dtype))
        encode_feature[:, 1:] = self.cond_proj(
            torch.cat([lat[:, 1:], shape_info], dim=-1).to(encode_feature.dtype))
        return self.vision_norm(encode_feature)

    def condition(self, data_dict):
        """Only point of entry of the conditioning, whatever the mode."""
        if getattr(self, "use_point_cloud", False):
            return self.process_points(data_dict["point_cloud"])
        return self.process_image(image=data_dict["image"])


    def cut_pad_attn(self, input_ids, face_ids):
        """Truncate/pad input and return attention mask.

        This routine trims ``input_ids`` and ``face_idsTo the maximum non-pad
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
