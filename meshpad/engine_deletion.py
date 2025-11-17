# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import datetime
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from third_party.MeshAnythingV2.meshanything_train.engine import adjust_learning_rate, compute_learning_rate
from third_party.MeshAnythingV2.meshanything_train.misc import SmoothedValue
from scipy.ndimage import maximum_filter

from meshpad.utils.data_utils import normalize_vertices
from meshpad.utils.pyrender_sketch import (
    get_edge_pcd,
    get_random_location,
    init_renderer,
)


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/engine.py
# change savename
def save_checkpoint(
    checkpoint_dir,
    model,
    optimizer,
    epoch,
    args,
    filename=None,
):

    checkpoint_name = os.path.join(checkpoint_dir, filename)
    try:
        weight_ckpt = model.module.state_dict()
    except Exception as e:
        weight_ckpt = model.state_dict()
    torch.save(weight_ckpt, os.path.join(checkpoint_dir, "deletion.pth"))

    sd = {
        "model": weight_ckpt,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "args": args,
    }
    torch.save(sd, checkpoint_name)


def get_submesh_with_masked_vertices(mesh, vertex_mask):
    """
    Extract a submesh from a trimesh object that contains triangles with any vertices masked.

    Parameters:
        mesh (trimesh.Trimesh): The input mesh.
        vertex_mask (np.ndarray or list): A boolean mask or list of indices specifying the vertices to include.

    Returns:
        trimesh.Trimesh: A submesh containing all triangles with at least one masked vertex.
    """
    # Find the triangles that contain any of the masked vertices
    triangles = mesh.faces
    mask_triangles = np.any(vertex_mask[triangles], axis=1)

    # Get the faces and vertices for the submesh
    # submesh_faces = triangles[mask_triangles]
    submesh = mesh.submesh([mask_triangles], append=True)

    return submesh


def get_submeshes_cond_target(mesh, cond_vertex_mask, target_vertex_mask):
    """
    Extract conditional, target-only, and full submeshes from a mesh given vertex masks.

    Args:
        mesh (trimesh.Trimesh): Input mesh.
        cond_vertex_mask (np.ndarray): Boolean mask for conditional vertices.
        target_vertex_mask (np.ndarray): Boolean mask for target vertices.

    Returns:
        tuple: (cond_submesh, target_submesh, full_submesh)
            - cond_submesh (trimesh.Trimesh): Submesh containing conditional vertices only.
            - target_submesh (trimesh.Trimesh): Submesh containing target-only vertices.
            - full_submesh (trimesh.Trimesh): Submesh containing all target vertices.
    """
    # Find the triangles that contain any of the masked vertices
    triangles = mesh.faces
    cond_mask_triangles = np.any(cond_vertex_mask[triangles], axis=1)
    full_mask_triangles = np.any(target_vertex_mask[triangles], axis=1)
    target_only_vertex_mask = target_vertex_mask & ~cond_vertex_mask
    target_mask_triangles = np.any(target_only_vertex_mask[triangles], axis=1)
    cond_mask_triangles = cond_mask_triangles & ~target_mask_triangles

    # Get the faces and vertices for the submesh
    # submesh_faces = triangles[mask_triangles]
    cond_submesh = mesh.submesh([cond_mask_triangles], append=True)
    target_submesh = mesh.submesh([target_mask_triangles], append=True)
    full_submesh = mesh.submesh([full_mask_triangles], append=True)

    return cond_submesh, target_submesh, full_submesh


def postprocess_data_dict(data_dict, dataset, renderer, **kwargs):
    """
    Convert a batch of raw data into normalized meshes, submeshes, sketches, and sequences
    suitable for training with MeshPad. Handles cropping, masking, and augmentation.

    Args:
        data_dict (dict): Batch containing vertices and sequences.
        dataset (Dataset): Dataset object providing `tokenize` and `pad_id`.
        renderer: Mesh renderer used for generating edge-based sketches.
        **kwargs: Optional parameters for data augmentation and cropping:
            - location (np.ndarray): Location for rendering.
            - up_vec (np.ndarray): Up vector for rendering.
            - generation_prob (float): Probability to perform generation augmentation.
            - do_generation_first, do_generation_last (bool): Flags for first/last generation.
            - crop_dir, crop_method, crop_center, crop_width: First crop parameters.
            - crop_dir2, crop_method2, crop_center2, crop_width2: Second crop parameters.

    Returns:
        dict: Updated `data_dict` including:
            - 'image': batch of augmented sketches
            - 'conditional_sequence': token sequence for conditional mesh
            - 'conditional_id_sequence': token IDs for conditional sequence
            - 'sequence': token sequence for target mesh
            - 'id_sequence': token IDs for target sequence
            - 'keep_label': labels indicating which tokens to keep/delete
    """
    # This function has hardcoded token ids
    pad_id = dataset.pad_id
    slip_id = 3

    meshes = dataset.get_meshes(data_dict)
    data_device = data_dict["vertices"].device

    images = []
    conditional_sequence = torch.ones_like(data_dict["sequence"]) * pad_id
    conditional_id_sequence = torch.ones_like(data_dict["id_sequence"]) * pad_id
    keep_label = torch.ones_like(data_dict["sequence"]) * pad_id
    target_sequence = torch.ones_like(data_dict["sequence"]) * pad_id
    target_id_sequence = torch.ones_like(data_dict["id_sequence"]) * pad_id

    for i, mesh in enumerate(meshes):
        location = (
            get_random_location() if "location" not in kwargs else kwargs["location"]
        )
        up_vec = np.array([0, 1, 0]) if "up_vec" not in kwargs else kwargs["up_vec"]
        renders = get_edge_pcd(
            mesh, renderer, location, up_vec=up_vec
        )  # mesh get normalized to sphere

        # random cropping
        generation_prob = (
            0.25 if "generation_prob" not in kwargs else kwargs["generation_prob"]
        )
        do_generation_first = False
        do_generation_last = np.random.rand() < generation_prob
        if "do_generation_first" in kwargs:
            do_generation_first = kwargs["do_generation_first"]
        if "do_generation_last" in kwargs:
            do_generation_last = kwargs["do_generation_last"]

        mesh_vertices = np.array(mesh.vertices).copy()
        mesh_vertices = (mesh_vertices - mesh_vertices.min(0)) / (
            mesh_vertices.max(0) - mesh_vertices.min(0) + 1e-8
        )
        if do_generation_first:
            mesh_cond_mask = np.zeros(
                len(mesh_vertices), dtype=bool
            )  # nothing in condition mesh
            sketch_mask_cond = np.ones_like(
                renders["points_world"][:, :, 0], dtype=bool
            )
        else:
            crop_dir = (
                np.random.randint(3) if "crop_dir" not in kwargs else kwargs["crop_dir"]
            )
            crop_method = (
                random.choice(["up", "down", "middle", "outside"])
                if "crop_method" not in kwargs
                else kwargs["crop_method"]
            )
            crop_center = 0.5
            crop_width = 0.0

            if crop_method in ["up", "down"]:
                crop_center = (
                    np.random.uniform(0.2, 0.8)
                    if "crop_center" not in kwargs
                    else kwargs["crop_center"]
                )
                if crop_method == "up":
                    mesh_cond_mask = mesh_vertices[:, crop_dir] > crop_center
                else:
                    mesh_cond_mask = mesh_vertices[:, crop_dir] < crop_center
            else:
                crop_center = (
                    np.random.uniform(0.4, 0.6)
                    if "crop_center" not in kwargs
                    else kwargs["crop_center"]
                )
                crop_width = (
                    np.random.uniform(0.1, 0.4)
                    if "crop_width" not in kwargs
                    else kwargs["crop_width"]
                )
                if crop_method == "middle":
                    mesh_cond_mask = (
                        mesh_vertices[:, crop_dir] > crop_center - crop_width
                    ) & (mesh_vertices[:, crop_dir] < crop_center + crop_width)
                else:
                    mesh_cond_mask = (
                        mesh_vertices[:, crop_dir] < crop_center - crop_width
                    ) | (mesh_vertices[:, crop_dir] > crop_center + crop_width)
            crop_dir_label = crop_dir
            crop_method_label = crop_method
            crop_center_label = crop_center
            crop_width_label = crop_width

        if not do_generation_last:
            crop_dir = (
                np.random.randint(3)
                if "crop_dir2" not in kwargs
                else kwargs["crop_dir2"]
            )
            crop_method = (
                random.choice(["up", "down", "middle", "outside"])
                if "crop_method2" not in kwargs
                else kwargs["crop_method2"]
            )
            crop_center = 0.5
            crop_width = 0.0

            if crop_method in ["up", "down"]:
                crop_center = (
                    np.random.uniform(0.2, 0.8)
                    if "crop_center2" not in kwargs
                    else kwargs["crop_center2"]
                )
                if crop_method == "up":
                    mesh_comp_mask = mesh_vertices[:, crop_dir] > crop_center
                else:
                    mesh_comp_mask = mesh_vertices[:, crop_dir] < crop_center
            else:
                crop_center = (
                    np.random.uniform(0.4, 0.6)
                    if "crop_center2" not in kwargs
                    else kwargs["crop_center2"]
                )
                crop_width = (
                    np.random.uniform(0.1, 0.4)
                    if "crop_width2" not in kwargs
                    else kwargs["crop_width2"]
                )
                if crop_method == "middle":
                    mesh_comp_mask = (
                        mesh_vertices[:, crop_dir] > crop_center - crop_width
                    ) & (mesh_vertices[:, crop_dir] < crop_center + crop_width)
                else:
                    mesh_comp_mask = (
                        mesh_vertices[:, crop_dir] < crop_center - crop_width
                    ) | (mesh_vertices[:, crop_dir] > crop_center + crop_width)
            mesh_comp_mask = mesh_comp_mask | mesh_cond_mask

            # check if need to generate
            do_generation_last = mesh_comp_mask.sum() <= mesh_cond_mask.sum()

        if do_generation_last:
            mesh_comp_mask = np.ones(
                len(mesh_vertices), dtype=bool
            )  # target mesh is the whole mesh
            sketch_mask_comp = np.ones_like(
                renders["points_world"][:, :, 0], dtype=bool
            )

        # reminder:
        # mesh_cond_mask: true for part that exist
        # mesh_comp_mask: true for part to be addes and exist
        mesh_sphere = mesh
        cond_mesh_sphere, _, comp_mesh_sphere = get_submeshes_cond_target(
            mesh_sphere, mesh_cond_mask, mesh_comp_mask
        )

        # check 95% coverage
        renders_comp = get_edge_pcd(
            comp_mesh_sphere, renderer, location, up_vec=up_vec, normalize=False
        )
        if renders_comp["depth_mask"].sum() >= renders["depth_mask"].sum() * 0.95:
            do_generation_last = True
            renders_comp = renders
            comp_mesh_sphere = mesh_sphere
            mesh_comp_mask = np.ones(len(mesh_vertices), dtype=bool)
            sketch_mask_comp = np.ones_like(
                renders["points_world"][:, :, 0], dtype=bool
            )

        # too add more diversity to the sketch - 1
        if not do_generation_first:
            points_world = renders_comp["points_world"]
            depth_mask = renders_comp["depth_mask"]
            vert_bbox_min, vert_bbox_max = (
                comp_mesh_sphere.vertices[:, crop_dir_label].min(),
                mesh.vertices[:, crop_dir_label].max(),
            )
            vert_crop_center = (
                vert_bbox_min + (vert_bbox_max - vert_bbox_min) * crop_center_label
            )
            vert_crop_width = (vert_bbox_max - vert_bbox_min) * crop_width_label
            if crop_method_label == "up":
                sketch_mask = points_world[:, :, crop_dir_label] > vert_crop_center
            elif crop_method_label == "down":
                sketch_mask = points_world[:, :, crop_dir_label] < vert_crop_center
            elif crop_method_label == "middle":
                sketch_mask = (
                    points_world[:, :, crop_dir_label]
                    > vert_crop_center - vert_crop_width
                ) & (
                    points_world[:, :, crop_dir_label]
                    < vert_crop_center + vert_crop_width
                )
            else:
                sketch_mask = (
                    points_world[:, :, crop_dir_label]
                    < vert_crop_center - vert_crop_width
                ) | (
                    points_world[:, :, crop_dir_label]
                    > vert_crop_center + vert_crop_width
                )
            sketch_mask_bbox = ~sketch_mask & depth_mask

            mesh_cube = mesh.copy()
            mesh_cube.vertices = normalize_vertices(
                mesh_cube.vertices
            )  # normalize to cube
            cond_mesh_cube, _, comp_mesh_cube = get_submeshes_cond_target(
                mesh_cube, mesh_cond_mask, mesh_comp_mask
            )

        if isinstance(cond_mesh_cube, np.ndarray):  # is empty
            conditional_sequence_i = torch.tensor(
                [pad_id], device=data_device, dtype=torch.long
            )
            conditional_id_sequence_i = torch.tensor(
                [pad_id], device=data_device, dtype=torch.long
            )
            sketch_mask_cond = np.ones_like(
                renders["points_world"][:, :, 0], dtype=bool
            )
        else:
            conditional_sequence_i, conditional_id_sequence_i = dataset.tokenize(
                cond_mesh_cube
            )
            conditional_sequence_i = torch.tensor(
                conditional_sequence_i, device=data_device, dtype=torch.long
            )
            conditional_id_sequence_i = torch.tensor(
                conditional_id_sequence_i, device=data_device, dtype=torch.long
            )

            renders_cond = get_edge_pcd(
                cond_mesh_sphere, renderer, location, up_vec=up_vec, normalize=False
            )
            cond_depth = renders_cond["depth"]
            full_depth = renders_comp["depth"]
            sketch_mask_cond = ((cond_depth - full_depth) < 1e-3) & renders_cond[
                "depth_mask"
            ]  # true for exist
            sketch_mask_cond = (
                ~sketch_mask_cond & renders["depth_mask"]
            )  # true for not exist

        if isinstance(comp_mesh_cube, np.ndarray):
            target_sequence_i = torch.tensor(
                [pad_id], device=data_device, dtype=torch.long
            )
            target_id_sequence_i = torch.tensor(
                [pad_id], device=data_device, dtype=torch.long
            )
            sketch_mask_comp = np.zeros_like(
                renders["points_world"][:, :, 0], dtype=bool
            )
        else:
            target_sequence_i, target_id_sequence_i = dataset.tokenize(comp_mesh_cube)
            target_sequence_i = torch.tensor(
                target_sequence_i, device=data_device, dtype=torch.long
            )
            target_id_sequence_i = torch.tensor(
                target_id_sequence_i, device=data_device, dtype=torch.long
            )
            sketch_mask_comp = renders_comp["depth_mask"]  # true for exist

        # from target sequences get keep label
        is_coord_mask = data_dict["id_sequence"][i] > 3
        coords = data_dict["sequence"][i][is_coord_mask].clone()
        coords = coords.reshape(-1, 3)
        min_coords, max_coords = coords.min(0).values, coords.max(0).values

        is_coord_mask = target_id_sequence_i > 3
        coords = target_sequence_i[is_coord_mask].clone()
        coords = coords.reshape(-1, 3)

        coords = (coords - min_coords) / (max_coords - min_coords)
        sequence_length = (target_id_sequence_i > 0).sum().item()

        if crop_method_label in ["up", "down"]:
            if crop_method_label == "up":
                crop_mask = coords[:, crop_dir_label] > crop_center_label
            else:
                crop_mask = coords[:, crop_dir_label] < crop_center_label
        else:
            if crop_method_label == "middle":
                crop_mask = (
                    coords[:, crop_dir_label] > crop_center_label - crop_width_label
                ) & (coords[:, crop_dir_label] < crop_center_label + crop_width_label)
            else:
                crop_mask = (
                    coords[:, crop_dir_label] < crop_center_label - crop_width_label
                ) | (coords[:, crop_dir_label] > crop_center_label + crop_width_label)

        crop_mask_extended = crop_mask.unsqueeze(-1).repeat(1, 3).reshape(-1)

        keep_mask = torch.zeros_like(target_sequence_i, dtype=torch.bool)
        keep_mask[is_coord_mask] = crop_mask_extended
        # split_locations = torch.where(target_sequence_i == slip_id)[0]
        # keep_mask[split_locations] = (
        #     keep_mask[split_locations - 1] | keep_mask[split_locations + 1]
        # )

        keep_label_i = (
            keep_mask[:sequence_length].clone().long()
        )  # 1 for keep, 0 for delete

        # sketch = np.stack([renders["edges"], renders["edges"], renders["edges"]], axis=0)
        sketch = np.stack(
            [renders_comp["edges"], renders_comp["edges"], renders_comp["edges"]],
            axis=0,
        )
        sketch = (~sketch).astype(np.float32)  # white bg and black edge

        # reminder:
        # sketch_mask_cond: true for part not exist
        # sketch_mask_comp: true for part to be added and exist
        sketch_mask_cond = maximum_filter(sketch_mask_cond, size=3)
        sketch_mask_comp = maximum_filter(sketch_mask_comp, size=3)
        red_mask = sketch_mask_comp & sketch_mask_cond

        # too add more diversity to the sketch - 2
        if np.random.rand() < 1.0 and not do_generation_first:
            sketch_mask_bbox = maximum_filter(sketch_mask_bbox, size=3)
            red_mask = sketch_mask_bbox

        sketch[0, red_mask] = 1.0
        sketch = torch.tensor(sketch).to(data_device)

        images.append(sketch)
        conditional_sequence[i, : len(conditional_sequence_i)] = conditional_sequence_i
        conditional_id_sequence[i, : len(conditional_id_sequence_i)] = (
            conditional_id_sequence_i
        )
        target_sequence[i, : len(target_sequence_i)] = target_sequence_i
        target_id_sequence[i, : len(target_id_sequence_i)] = target_id_sequence_i
        keep_label[i, : len(keep_label_i)] = keep_label_i

    images = torch.stack(images, dim=0)
    data_dict["image"] = images
    data_dict["conditional_sequence"] = conditional_sequence
    data_dict["conditional_id_sequence"] = conditional_id_sequence

    data_dict["sequence"] = target_sequence
    data_dict["id_sequence"] = target_id_sequence
    data_dict["keep_label"] = keep_label

    return data_dict


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/engine.py
# add meshpad data generation for self-supervised training
def do_train(
    args,
    model,
    dataloaders,
    logger,
    accelerator,
):
    """
    Main training loop for MeshPad with self-supervised mesh data generation.

    Args:
        args (argparse.Namespace): Training configuration including learning rates, epochs, etc.
        model (torch.nn.Module): Model to be trained.
        dataloaders (dict): Dictionary with 'train' and 'test' dataloaders.
        logger: Logging object for printing and recording metrics.
        accelerator: HuggingFace Accelerator for mixed precision and distributed training.

    Functionality:
        - Initializes mesh renderer and optimizer.
        - Loads pretrained weights if specified.
        - Prepares dataloaders and model for distributed training.
        - Iterates over epochs and batches, performing:
            - Data postprocessing with augmentation and submesh extraction.
            - Forward pass, loss computation, and backward pass.
            - Gradient clipping and optimizer step.
            - Logging and evaluation at specified intervals.
        - Saves checkpoints periodically.
        - Ends training cleanly via accelerator.

    Returns:
        None
    """
    renderer = init_renderer()

    optimizer = torch.optim.AdamW(
        filter(
            lambda params: params.requires_grad, model.parameters()
        ),  # list(model.named_parameters())
        lr=args.base_lr,
        weight_decay=args.weight_decay,
    )
    start_epoch = 0
    if args.pretrained_weights is not None:
        sd = torch.load(args.pretrained_weights, map_location=torch.device("cpu"))
        epoch = sd["epoch"]
        print(f"Found checkpoint at {epoch}. Resuming.")
        model.load_state_dict(sd["model"], strict=not args.no_strict)
        optimizer.load_state_dict(sd["optimizer"])
        start_epoch = epoch
        print(
            f"Loaded model and optimizer state at {epoch}. Loaded best val metrics so far."
        )

    if accelerator.state.num_processes > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    dataloaders["train"], dataloaders["test"], model, optimizer = accelerator.prepare(
        dataloaders["train"],
        dataloaders["test"],
        model,
        optimizer,
    )

    max_iters = args.max_epoch * int(
        np.ceil(len(dataloaders["train"]) / args.gradient_accumulation_steps)
    )
    print(
        "train dataloader len ",
        int(np.ceil(len(dataloaders["train"]) / args.gradient_accumulation_steps)),
    )

    time_delta = SmoothedValue(window_size=10)

    model.train()
    if args.start_epoch == -1:
        args.start_epoch = start_epoch

    curr_iter = args.start_epoch * int(
        np.ceil(len(dataloaders["train"]) / args.gradient_accumulation_steps)
    )
    curr_time = time.time()
    loss_dict = defaultdict(list)

    for curr_epoch in range(args.start_epoch, args.max_epoch):
        for batch_idx, batch_data_label in enumerate(dataloaders["train"]):

            batch_data_label = postprocess_data_dict(
                batch_data_label,
                dataloaders["train"].dataset,
                renderer,
                do_generation=False,
            )

            curr_lr = adjust_learning_rate(args, optimizer, curr_iter / max_iters)
            with accelerator.accumulate(model):

                optimizer.zero_grad()
                with accelerator.autocast():
                    outputs = model(batch_data_label)

                loss = outputs["loss"]

                if not math.isfinite(loss.item()):
                    logger.info("Loss in not finite. Terminate training.")
                    exit(-1)

                accelerator.backward(loss)
                if args.clip_gradient > 0 and accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.clip_gradient)

                optimizer.step()

            for key, value in outputs.items():
                if "loss" in key.lower():
                    loss_dict[key].append(value.item())
            # logging
            if accelerator.sync_gradients:
                time_delta.update(time.time() - curr_time)
                curr_time = time.time()
                curr_iter += 1

                if curr_iter % args.log_every == 0:
                    mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
                    eta_seconds = (max_iters - curr_iter) * time_delta.avg
                    eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))

                    logger.info(
                        f"Epoch [{curr_epoch}/{args.max_epoch}]; "
                        f"Iter [{curr_iter}/{max_iters}]; "
                        + f"LR {curr_lr:0.2e}; Iter time {time_delta.avg:0.2f}; "
                        f"ETA {eta_str}; Mem {mem_mb:0.2f}MB"
                    )
                    for key, value in loss_dict.items():
                        loss_dict[key] = (
                            torch.tensor(value, dtype=torch.float32).mean().item()
                        )
                    loss_dict["learning_rate"] = curr_lr
                    loss_dict["acc"] = outputs["acc"]
                    accelerator.log(loss_dict, step=curr_iter)
                    loss_dict = defaultdict(list)

                if (
                    accelerator.is_main_process
                    and (curr_iter + 1) % args.eval_every_iteration == 0
                ):
                    save_checkpoint(
                        args.checkpoint_dir,
                        model,
                        optimizer,
                        curr_epoch,
                        args,
                        filename=f"checkpoint_{curr_iter+1}.pth",
                    )

                # do eval
                do_eval_flag = (curr_iter + 1) % args.eval_every_iteration == 0
                do_eval_flag &= (curr_iter + 1) > args.start_eval_after
                do_eval_flag |= (curr_iter + 1) == max_iters
                do_eval_flag |= curr_iter == 1000

                if do_eval_flag:
                    model.eval()
                    loss = 0
                    acc = 0
                    for eval_batch in dataloaders["test"]:
                        eval_batch = postprocess_data_dict(
                            eval_batch,
                            dataloaders["test"].dataset,
                            renderer,
                            generation_prob=args.generation_prob,
                        )
                        with torch.no_grad():
                            with accelerator.autocast():
                                outputs = model(eval_batch)
                        loss += outputs["loss"]
                        acc += outputs["acc"]
                    eval_loss_dict = {
                        "eval_loss": loss.item() / len(dataloaders["test"]),
                        "eval_acc": acc / len(dataloaders["test"]),
                    }

                    if accelerator.is_main_process:
                        print("Evaluation End, Begin Log!")
                        accelerator.log(eval_loss_dict, step=curr_iter + 1)
                    print("Resume Training!")
                    model.train()

    save_checkpoint(
        args.checkpoint_dir,
        model,
        optimizer,
        curr_epoch,
        args,
        filename=f"checkpoint_{curr_iter+1}.pth",
    )
    accelerator.end_training()
    return
