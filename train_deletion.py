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

from meshpad.engine_deletion import do_train
from meshpad.models.meshpad_deletion import MeshPadDel
from meshpad.utils.argsparser import make_args_parser


def main():
    args = make_args_parser()

    logging.basicConfig(level=logging.INFO)
    logger = get_logger("train_selection")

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
    test_dataset = dataset_module.Dataset(args, split_set="val")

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

    model = MeshPadDel(args)
    pretrained_weights = torch.load(
        "pretrained/deletion/deletion.pth", map_location="cpu"
    )
    fb = model.load_state_dict(pretrained_weights, strict=False)
    print("load_state_dict:", fb)

    model.build_lora()  # You can train a LoRA instead, suggested for fine-tuning

    do_train(
        args,
        model,
        dataloaders,
        logger,
        accelerator,
    )


if __name__ == "__main__":
    main()
