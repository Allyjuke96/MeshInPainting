# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import datetime
import importlib
import logging
import os

import torch
import yaml
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from fms_extras.models.speculator import MLPSpeculator

from meshpad.engine_addition import do_train_spec
from meshpad.models.meshpad_addition import MeshPadAdd
from meshpad.utils.argsparser import make_args_parser


def main():
    args = make_args_parser()

    logging.basicConfig(level=logging.INFO)
    logger = get_logger("generation")

    current_datetime = datetime.datetime.now().strftime("%d_%H-%M-%S")
    wandb_name = args.checkpoint_dir + "_" + current_datetime
    args.checkpoint_dir = os.path.join("output", wandb_name)
    print("checkpoint_dir:", args.checkpoint_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # save the args as yaml
    with open(os.path.join(args.checkpoint_dir, "args.yaml"), "w") as f:
        yaml.dump(vars(args), f)

    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.precision,
        log_with="wandb",
        project_dir=args.checkpoint_dir,
        kwargs_handlers=[kwargs],
    )
    accelerator.init_trackers(
        project_name="meshpad",
        config=vars(args),
        init_kwargs={"wandb": {"name": wandb_name}},
    )

    set_seed(args.seed, device_specific=True)

    dataset_module = importlib.import_module(f"meshpad.dataset.{args.dataset}")

    train_dataset = dataset_module.Dataset(args, split_set="train")
    test_dataset = dataset_module.Dataset(args, split_set="test")

    dataloaders = {}

    dataloaders["train"] = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batchsize_per_gpu,
        drop_last=True,
        shuffle=True,
    )

    dataloaders["test"] = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batchsize_per_gpu,
        drop_last=True,
        shuffle=False,
    )

    model = MeshPadAdd(args)

    pretrained_transformer_weights = torch.load(
        "pretrained/addition/addition.pth", map_location="cpu"
    )
    fb = model.load_state_dict(pretrained_transformer_weights, strict=False)
    print("load_state_dict:", fb)

    speculator = MLPSpeculator(
        emb_dim=model.config.word_embed_proj_dim * 4,
        inner_dim=model.config.word_embed_proj_dim * 4,
        vocab_size=model.n_discrete_size + 4,
        n_predict=2,
        tie_weights=False,
        scale_input=False,
    )
    speculator.reset_parameters()

    pretrained_speculator_weights = torch.load(
        "pretrained/addition/speculator.pth", map_location="cpu"
    )
    speculator.load_state_dict(pretrained_speculator_weights)

    do_train_spec(
        args,
        model,
        speculator,
        dataloaders,
        logger,
        accelerator,
    )


if __name__ == "__main__":
    main()
