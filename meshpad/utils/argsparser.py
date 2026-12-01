# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import argparse


def make_args_parser(cli=None):
    parser = argparse.ArgumentParser("meshpad")

    parser.add_argument("--max_vertices", default=800, type=int)

    parser.add_argument("--warm_lr_epochs", default=1, type=int)
    parser.add_argument("--num_beams", default=1, type=int)
    parser.add_argument("--max_seq_ratio", default=0.70, type=float)

    parser.add_argument(
        "--llm", default="facebook/opt-350m", type=str, help="The LLM backend"
    )
    parser.add_argument(
        "--gen_n_max_triangles", default=1600, type=int, help="max number of triangles"
    )

    parser.add_argument("--eval_every_iteration", default=2000, type=int)
    parser.add_argument("--save_every", default=250, type=int)
    parser.add_argument(
        "--generation_prob",
        default=0.25,
        type=float,
        help="probability of generation/completion task",
    )

    parser.add_argument(
        "--clip_gradient", default=1.0, type=float, help="Max L2 norm of the gradient"
    )
    parser.add_argument("--pad_id", default=-1, type=int, help="padding id")
    parser.add_argument(
        "--dataset", default="obj_folder_dataset", help="dataset module"
    )
    parser.add_argument(
        "--n_discrete_size", default=128, type=int, help="discretized 3D space"
    )
    parser.add_argument(
        "--data_n_max_triangles", default=1600, type=int, help="max number of triangles"
    )
    parser.add_argument(
        "--data_root", default="data/dummy", type=str, help="dataset root"
    )
    parser.add_argument(
        "--classes",
        default=None,
        type=str,
        help="Comma-separated ShapeNet class IDs.",
    )
    parser.add_argument(
        "--max_samples",
        default=None,
        type=int,
        help="Maximum number of meshes to keep after filtering.",
    )
    parser.add_argument(
        "--select",
        default="first",
        choices=["first", "largest", "smallest", "random", "balanced", "curriculum"],
        help="Dataset selection policy. Balanced sampling uses a minimum class size and a per-class cap.",
    )
    parser.add_argument(
        "--fixed_view",
        action="store_true",
        help="Render training sketches from a fixed camera.",
    )
    parser.add_argument(
        "--cond_mode",
        default="sketch",
        choices=["sketch", "depth", "point_cloud"],
        help="Condition on a sketch, a depth image, or a point cloud.",
    )
    parser.add_argument("--point_encoder_weights", default=None, type=str,
                        help="Path to the frozen point-cloud encoder weights.")

    parser.add_argument(
        "--n_max_triangles", default=1600, type=int, help="max number of triangles"
    )
    parser.add_argument(
        "--n_min_triangles", default=4, type=int, help="max number of triangles"
    )

    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)

    parser.add_argument("--validation_script", default=None, type=str,
                        help="Run this validator at each evaluation checkpoint.")
    parser.add_argument("--validation_classes", default=None, type=str,
                        help="File containing class IDs for mesh validation.")
    parser.add_argument("--validation_count", default=16, type=int,
                        help="Number of objects to generate for checkpoint validation.")
    parser.add_argument("--attachment_weight", default=0.0, type=float,
                        help="Loss weight for attaching new strips to existing vertices.")
    parser.add_argument("--vertex_indices_enabled", action="store_true",
                        help="Represent previously emitted vertices by index.")
    parser.add_argument("--tree_encoding_enabled", action="store_true",
                        help="Use a tree traversal to encode each mesh.")
    parser.add_argument("--max_steps", default=1024, type=int,
                        help="Maximum number of tree traversal steps.")
    parser.add_argument("--repair_manifold", action="store_true",
                        help="Repair winding before checking manifold eligibility.")
    parser.add_argument("--manifold_only", action="store_true",
                        help="Keep only meshes suitable for tree encoding.")
    parser.add_argument("--manifold_cache", default=None,
                        help="Path to cached manifold eligibility checks.")
    parser.add_argument("--index_weight", default=1.0, type=float,
                        help="Loss weight for vertex-index predictions.")
    parser.add_argument("--max_index", default=512, type=int,
                        help="Maximum number of vertex indices in the vocabulary.")
    parser.add_argument("--ss_max", default=0.0, type=float,
                        help="Maximum scheduled-sampling probability.")
    parser.add_argument("--min_faces", default=0, type=int,
                        help="Minimum number of raw OBJ faces. Zero disables the lower bound.")
    face_limits = parser.add_mutually_exclusive_group()
    face_limits.add_argument("--max_faces", type=int, help="Maximum number of OBJ faces (inclusive)")
    face_limits.add_argument("--face_limit_exclusive", default=0, type=int,
                        help="Keep OBJ meshes with strictly fewer faces than this limit. Zero disables the limit.")
    parser.add_argument("--max_per_class", default=25, type=int,
                        help="Maximum number of eligible objects to keep per class.")
    parser.add_argument("--min_per_class", default=8, type=int,
                        help="Exclude classes with fewer eligible objects than this minimum.")
    parser.add_argument("--base_face_threshold", default=300, type=int,
                        help="Lower bound of the new complexity band in curriculum sampling.")
    parser.add_argument("--band_quota", default=20, type=int,
                        help="Number of objects sampled from the new complexity band per class.")
    parser.add_argument("--base_manifest", default=None, type=str,
                        help="Paths from the original curriculum stage, one per line.")
    parser.add_argument("--distill_root", default=None, type=str,
                        help="Dataset root containing distilled training meshes.")
    parser.add_argument("--distill_per_class", default=0, type=int,
                        help="Maximum number of distilled objects per class. Zero keeps all objects.")
    parser.add_argument("--max_token", default=0, type=int,
                        help="Maximum tokenized sequence length. Zero disables the filter.")
    parser.add_argument("--validation_face_limit", default=0, type=int,
                        help="Face cutoff for checkpoint validation.")
    parser.add_argument("--validation_band", default=None, type=str,
                        help="Face-count band used for checkpoint validation.")
    parser.add_argument("--token_cache", default="tools/token_lengths.csv", type=str,
                        help="CSV cache of tokenized mesh lengths.")
    parser.add_argument("--seed", default=0, type=int)

    parser.add_argument("--base_lr", default=1e-4, type=float)
    parser.add_argument("--final_lr", default=1e-6, type=float)
    parser.add_argument("--lr_scheduler", default="cosine", type=str)
    parser.add_argument("--weight_decay", default=0.1, type=float)
    parser.add_argument("--optimizer", default="AdamW", type=str)
    parser.add_argument("--warm_lr", default=1e-6, type=float)

    parser.add_argument("--no_aug", default=False, action="store_true")
    parser.add_argument(
        "--checkpoint_dir", default="train", type=str, help="output folder name"
    )
    parser.add_argument("--log_every", default=10, type=int)

    parser.add_argument("--start_epoch", default=-1, type=int)
    parser.add_argument("--max_epoch", default=128, type=int)
    parser.add_argument("--start_eval_after", default=-1, type=int)
    parser.add_argument("--precision", default="fp16", type=str)
    parser.add_argument("--batchsize_per_gpu", default=1, type=int)

    parser.add_argument(
        "--pretrained_weights", default=None, type=str, help="resume training"
    )
    parser.add_argument(
        "--pretrained_transformer_weights", default=None, type=str, help="resume training"
    )
    parser.add_argument(
        "--pretrained_speculator_weights", default=None, type=str, help="resume training"
    )
    parser.add_argument("--no_strict", default=False, action="store_true")

    parser.add_argument( "--w_x", default=1.0, type=float, help="weight for x coordinate loss")
    parser.add_argument( "--w_y", default=1.0, type=float, help="weight for y coordinate loss")
    parser.add_argument( "--w_z", default=1.0, type=float, help="weight for z coordinate loss")
    parser.add_argument( "--w_llama", default=1.0, type=float, help="weight for llama loss")
    parser.add_argument("--label_smooth_sigma", default=0.0, type=float,
                        help="Standard deviation for smoothing coordinate targets.")
    parser.add_argument("--w_continuity", default=0.0, type=float,
                        help="Weight of the strip continuity loss.")
    parser.add_argument("--stop_acc", default=0.0, type=float,
                        help="Stop after an epoch whose mean accuracy exceeds this threshold.")
    parser.add_argument("--stop_loss", default=0.0, type=float,
                        help="Stop after an epoch whose mean loss falls below this threshold.")
    parser.add_argument("--joint_speculator", action="store_true",
                        help="Train the decoder and coordinate heads together.")
    parser.add_argument("--lr_scale_speculator", default=1.0, type=float,
                        help="Speculator learning-rate multiplier.")
    parser.add_argument("--speculator_only", action="store_true",
                        help="Freeze the decoder and train the speculator alone.")
    parser.add_argument("--hidden_size", default=768, type=int, help="Transformer hidden size.")
    parser.add_argument("--n_layers", default=30, type=int, help="Number of transformer layers.")
    parser.add_argument("--ffn_size", default=1536, type=int, help="Feed-forward hidden size.")
    parser.add_argument("--n_heads", default=12, type=int, help="Number of attention heads.")
    parser.add_argument("--n_kv_heads", default=3, type=int, help="Number of key/value heads for grouped-query attention.")
    parser.add_argument("--lora", action="store_true", help="use LoRA")
    parser.add_argument("--lora_r", default=4, type=int, help="LoRA rank")
    args = parser.parse_args(cli)

    return args
