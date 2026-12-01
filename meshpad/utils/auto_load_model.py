# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

from meshpad.utils.checkpoint_config import read_args_file
from pathlib import Path

import torch


from meshpad.models.meshpad_addition import MeshPadAdd
from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training

def load_tree_model(ckpt_path):
    """Load a tree encoding template (MeshPadAlbero).

    Separated from load_add_model because the class is another: entrance to
    The rest -- backbone, conditioning,
    reading of args.yaml -- it's identical.
    """
    from meshpad.models.meshpad_tree import MeshPadTree
    ckpt_path = Path(ckpt_path)
    args = read_args_file(ckpt_path.parent / "args.yaml")
    args.tree_encoding_enabled = True
    model = MeshPadTree(args)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing_keys_list, unexpected_keys = model.load_state_dict(sd, strict=False)
    # The frozen towers are not in the checkpoint: it is expected. Any other missing key means
    # random weights in silence, so it prints out.
    other_keys = [k for k in missing_keys_list
             if not k.startswith(("vision_tower", "point_encoder"))]
    print(f"[*] Tree: {len(missing_keys_list)} missing keys "
          f"({len(other_keys)} out of frozen towers), {len(unexpected_keys)} unexpected")
    for k in other_keys[:10]:
        print(f"    FAILURE {k}")
    return model.eval()


def load_add_model(ckpt_path):
    ckpt_path = Path(ckpt_path)
    args_path = ckpt_path.parent / "args.yaml"
    args = read_args_file(args_path)

    model = MeshPadAdd(args)


    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    lora_a_keys = [k for k in state_dict.keys() if "lora_A" in k]
    if not lora_a_keys:
        print("[*] Inference: checkpoint without LoRA, no PEFT wrap applied.")
    if lora_a_keys:
        frst_key = lora_a_keys[0]
        checkpoint_rank = state_dict[frst_key].shape[0]
        print(f"[*] Inference: LoRA found with Rank = {checkpoint_rank}")
        
        lora_config = LoraConfig(
            r=checkpoint_rank,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model.transformer.model = get_peft_model(model.transformer.model, lora_config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # Compact summary: If the transformer did not load, here you see it immediately.
    miss_tr = [k for k in missing if k.startswith("transformer.")]
    unexp_tr = [k for k in unexpected if k.startswith("transformer.")]
    print(f"Weights: {len(missing)} missing ({len(miss_tr)} in the transformer), "
          f"{len(unexpected)} unexpected ({len(unexp_tr)} in the transformer)")
    if miss_tr:
        print(f"    WARNING: the transformer did not load completely. Example: {miss_tr[:3]}")
    print("Model loaded.")
    model = model.half()
    return model


def load_del_model(ckpt_path):
    from meshpad.models.meshpad_deletion import MeshPadDel

    ckpt_path = Path(ckpt_path)
    args_path = ckpt_path.parent / "args.yaml"
    args = read_args_file(args_path)

    model = MeshPadDel(args)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model = model.half()
    return model


def load_speculator(ckpt_path):
    from third_party.fms_extras.fms_extras.models.speculator import MLPSpeculator

    ckpt_path = Path(ckpt_path)
    args_path = ckpt_path.parent / "args.yaml"
    args = read_args_file(args_path)


    # same tie of train_addition.py: hidden_size * 4. getattr for old run, whose args.yaml do
    # not have the key and used hidden_size 768.
    speculator = MLPSpeculator(
        emb_dim=getattr(args, "hidden_size", 768) * 4,
        inner_dim=0,
        vocab_size= args.n_discrete_size + 4,
        n_predict=2,
        tie_weights=False,
        scale_input=False,
    )


    speculator.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

    return speculator
