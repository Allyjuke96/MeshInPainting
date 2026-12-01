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
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, set_seed
from fms_extras.models.speculator import MLPSpeculator

from meshpad.engine_addition import do_train_spec
from meshpad.models.meshpad_addition import MeshPadAdd
from meshpad.utils.argsparser import make_args_parser
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def main():
    torch.cuda.empty_cache()
    args = make_args_parser()
    # TF32 ABILITY FOR THE RTX 3090
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("TF32 enabled.")
    # ------------------------------------
    print("Maximum number of triangles: {}".format(args.gen_n_max_triangles))

    logging.basicConfig(level=logging.INFO)
    logger = get_logger("generation")

    if args.checkpoint_dir == "train":
        current_datetime = datetime.datetime.now().strftime("%d_%H-%M-%S")
        wandb_name = args.checkpoint_dir + "_" + current_datetime
        args.checkpoint_dir = os.path.join("output", wandb_name)
        print("checkpoint_dir:", args.checkpoint_dir)
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)


    # save the args as yaml
    with open(os.path.join(args.checkpoint_dir, "args.yaml"), "w") as f:
        yaml.dump(vars(args), f)

    # Multi-GPU (with a GPU only none of this comes into play). Gradients DO NOT sync DDP:
    # do_train_spec average them by hand after the backward (mean_gradients), because DDP hook
    # with this pattern failed. RADIO) are identical on each GPU, and broadcast to each forward
    # is a collective that the main process did even by itself (debug batch).
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=False, broadcast_buffers=False)
    # While the valid main process (72-199 s on 3090, more on Titans) others wait: the default
    # limit of NCCL is 10 minutes.
    wait_time = InitProcessGroupKwargs(timeout=datetime.timedelta(hours=2))

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.precision,
        log_with="tensorboard",
        project_dir=args.checkpoint_dir,
        kwargs_handlers=[kwargs, wait_time],
    )
    accelerator.init_trackers(
        project_name="meshpad",
        config=vars(args),
    )

    set_seed(args.seed, device_specific=True)

    dataset_module = importlib.import_module(f"meshpad.dataset.{args.dataset}")

    train_dataset = dataset_module.Dataset(args, split_set="train")
    val_dataset = dataset_module.Dataset(args, split_set="val")
    dataloaders = {}

    dataloaders["train"] = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batchsize_per_gpu,
        drop_last=True,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
    )
    

    dataloaders["val"] = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batchsize_per_gpu,
        drop_last=False,# True,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # Tree encoding has different entrances and heads, so its own model. The backbone,
    # conditioning and optimism remain the same: a comparison between the two is the encoding
    # and nothing else.
    if getattr(args, "tree_encoding_enabled", False):
        from meshpad.models.meshpad_tree import MeshPadTree

        model = MeshPadTree(args)
        print("MeshPadTree: tree encoding, three heads in cascade")
    else:
        model = MeshPadAdd(args)
    
    # ADD BY MEMORY SAVE (Gradient Checkpointing)
    if hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing_enable"):
        model.model.gradient_checkpointing_enable()

        print("Gradient Checkpointing enabled on the OPT backbone.")
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        print("Gradient Checkpointing enabled on the MeshPadAdd model.")
    
    if hasattr(model, "vision_tower"):
        try:
            # Some versions of RADIO display it like this
            model.vision_tower.gradient_checkpointing_enable()
        except AttributeError:
            # If it is a VisionTransformer standard Timm/Openclip, it often activates via an
            # internal attribute
            if hasattr(model.vision_tower.model, 'set_grad_checkpointing'):
                model.vision_tower.model.set_grad_checkpointing(True)
            else:
                print("RADIO does not support automatic checkpointing, proceed without.")

    if hasattr(model, "transformer"):
        model.transformer.model.gradient_checkpointing_enable()
        model.transformer.model.enable_input_require_grads()
        print("Gradient Checkpointing and Input Grads activated on LLAMA.")
    # ---------------------------------------------------------------

    model.cuda()


    print("lora = ", args.lora)
    
    if args.pretrained_transformer_weights is not None:
        print(f"Loading transformer pre-trained weights from {args.pretrained_transformer_weights}...")
        pretrained_transformer_weights = torch.load(args.pretrained_transformer_weights, map_location="cpu")
        lora_a_keys = [k for k in pretrained_transformer_weights.keys() if "lora_A" in k]
        checkpoint_rank = None
        if lora_a_keys:
            frst_key = lora_a_keys[0]
            matrix_shape = pretrained_transformer_weights[frst_key].shape
            checkpoint_rank = matrix_shape[0]

            lora_config = LoraConfig(
                r=checkpoint_rank,               # The "Rank." 16 or 32 are great for complex geometry.
                lora_alpha=32,      # It usually sets to twice the Rank.
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
                lora_dropout=0.05,  # A pinch of regularization
                bias="none",
                task_type="CAUSAL_LM" # Autogressive Generation Task
            )


            model.transformer.model = get_peft_model(model.transformer.model, lora_config)
            model.transformer.model.print_trainable_parameters()

    
        if not args.lora and checkpoint_rank is not None:
            print(f"Warning: Loaded checkpoint contains LoRA weights with rank {checkpoint_rank}, but the option --lora is not active. LoRA weights will be combined and unloaded in the main model.")
            model.transformer.model = model.transformer.model.merge_and_unload() 
        elif args.lora and checkpoint_rank is not None and checkpoint_rank != args.lora_r:
            print(f"Warning: Loaded checkpoint contains LoRA weights with rank {checkpoint_rank}, but the option --lora is active with rank {args.lora_r} Merging the checkpoint adapter and applying the configured rank.")
            model.transformer.model = model.transformer.model.merge_and_unload()
            lora_config = LoraConfig(
                r=args.lora_r,               # The "Rank." 16 or 32 are great for complex geometry.
                lora_alpha=32,      # It usually sets to twice the Rank.
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
                lora_dropout=0.05,  # A pinch of regularization
                bias="none",
                task_type="CAUSAL_LM" # Autogressive Generation Task
            )


            model.transformer.model = get_peft_model(model.transformer.model, lora_config)
            model.transformer.model.print_trainable_parameters()
        elif args.lora and checkpoint_rank is None:
            print(f"Warning: the loaded checkpoint does not contain LoRA weights, but the option --lora is active with rank {args.lora_r}. Applying a new adapter.")
            lora_config = LoraConfig(
                r=args.lora_r,               # The "Rank." 16 or 32 are great for complex geometry.
                lora_alpha=32,      # It usually sets to twice the Rank.
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
                lora_dropout=0.05,  # A pinch of regularization
                bias="none",
                task_type="CAUSAL_LM" # Autogressive Generation Task
            )


            model.transformer.model = get_peft_model(model.transformer.model, lora_config)
            model.transformer.model.print_trainable_parameters()
        
        # FILTER BY STRAIGHT FORM=False ignores missing or extra keys, NOT those with a
        # different shape: those make loading fail. It happens when you change the conditioning
        # (--cond_mode points: the projections go from 1280 to 768 and 1536 input) or the
        # vocabulary (--vertex_indices_enabled: 134 to 646). Getting rid of them here is right
        # -- those weights aren't transferable -- but it has to be said out loud, because a
        # decoder that starts from scratch without realizing it is the easiest way to burn a day
        # of GPU.
        _att = model.state_dict()
        _discarded = {k: (tuple(v.shape), tuple(_att[k].shape))
                     for k, v in pretrained_transformer_weights.items()
                     if k in _att and v.shape != _att[k].shape}
        if _discarded:
            print(f"[!] {len(_discarded)} discarded weights for different shapes "
                  f"(will be initialized from scratch):")
            for k, (a, b) in list(_discarded.items())[:8]:
                print(f"      {k}: checkpoint {a} counter-model {b}")
            pretrained_transformer_weights = {
                k: v for k, v in pretrained_transformer_weights.items()
                if k not in _discarded}
        fb = model.load_state_dict(pretrained_transformer_weights, strict=False)
        _tr = [k for k in fb.missing_keys if k.startswith("transformer.")]
        print(f"Weights: {len(fb.missing_keys)} missing ({len(_tr)} in the transformer), "
              f"{len(fb.unexpected_keys)} unexpected_keys")
        if _tr:
            print(f"[!] WARNING: {len(_tr)} DECODER weights not loaded: "
                  f"It's not a warm start. {_tr[:5]}")
    else:
        if args.lora:
            lora_config = LoraConfig(
                r=args.lora_r,               # The "Rank." 16 or 32 are great for complex geometry.
                lora_alpha=32,      # It usually sets to twice the Rank.
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
                lora_dropout=0.05,  # A pinch of regularization
                bias="none",
                task_type="CAUSAL_LM" # Autogressive Generation Task
            )


            model.transformer.model = get_peft_model(model.transformer.model, lora_config)
            model.transformer.model.print_trainable_parameters()


    # emb_dim must be worth hidden_size * 4, because compute_loss_and_acc links the last four
    # hidden states. It was hardcoded at 768*4 and failed any configuration with hidden_size
    # other than 768.
    _cfg = getattr(model, "module", model).config
    speculator = MLPSpeculator(
        emb_dim=_cfg.hidden_size * 4,   # 4 hiddens are concatenated
        inner_dim=0,       # <-- Let's put 0 as in auto_load_model.py
        vocab_size=model.module.n_discrete_size + 4 if hasattr(model, 'module') else model.n_discrete_size + 4,
        n_predict=2,
        tie_weights=False,
        scale_input=False,
    )
#
    speculator.cuda()
    speculator.reset_parameters()

    if args.pretrained_speculator_weights is not None:
        pretrained_speculator_weights = torch.load(args.pretrained_speculator_weights, map_location="cpu")
        speculator.load_state_dict(pretrained_speculator_weights)
        
    for param in speculator.parameters():
        param.requires_grad = True

    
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
