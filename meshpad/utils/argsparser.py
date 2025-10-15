# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import argparse


def make_args_parser(cli=None):
    parser = argparse.ArgumentParser("meshpad", add_help=False)

    parser.add_argument("--max_vertices", default=800, type=int)

    parser.add_argument("--warm_lr_epochs", default=1, type=int)
    parser.add_argument("--num_beams", default=1, type=int)
    parser.add_argument("--max_seq_ratio", default=0.70, type=float)

    ##### Model Setups #####
    parser.add_argument(
        "--llm", default="facebook/opt-350m", type=str, help="The LLM backend"
    )
    parser.add_argument(
        "--gen_n_max_triangles", default=1600, type=int, help="max number of triangles"
    )

    ##### Training #####
    parser.add_argument("--eval_every_iteration", default=2000, type=int)
    parser.add_argument("--save_every", default=250, type=int)
    parser.add_argument(
        "--generation_prob",
        default=0.25,
        type=float,
        help="probability of generation/completion task",
    )

    ##### Testing #####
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
        "--n_max_triangles", default=1600, type=int, help="max number of triangles"
    )
    parser.add_argument(
        "--n_min_triangles", default=4, type=int, help="max number of triangles"
    )

    parser.add_argument("--gradient_accumulation_steps", default=1, type=int)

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
    parser.add_argument("--no_strict", default=False, action="store_true")

    args = parser.parse_args(cli)

    return args
