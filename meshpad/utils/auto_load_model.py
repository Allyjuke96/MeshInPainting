# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

from argparse import Namespace
from pathlib import Path

import torch
import yaml

from third_party.fms_extras.fms_extras.models.speculator import MLPSpeculator

from meshpad.models.meshpad_addition import MeshPadAdd
from meshpad.models.meshpad_deletion import MeshPadDel


def read_args_file(file_path):
    args_dict = yaml.safe_load(open(file_path))
    args = Namespace(**args_dict)
    return args


def load_add_model(ckpt_path):
    ckpt_path = Path(ckpt_path)
    args_path = ckpt_path.parent / "args.yaml"
    args = read_args_file(args_path)

    model = MeshPadAdd(args)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model = model.half()
    return model


def load_del_model(ckpt_path):
    ckpt_path = Path(ckpt_path)
    args_path = ckpt_path.parent / "args.yaml"
    args = read_args_file(args_path)

    model = MeshPadDel(args)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model = model.half()
    return model


def load_speculator(ckpt_path):
    ckpt_path = Path(ckpt_path)
    args_path = ckpt_path.parent / "args.yaml"
    args = read_args_file(args_path)

    speculator = MLPSpeculator(
        emb_dim=1024 * 4,
        inner_dim=0,
        vocab_size=args.n_discrete_size + 4,
        n_predict=2,
        tie_weights=False,
        scale_input=False,
    )

    speculator.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

    return speculator
