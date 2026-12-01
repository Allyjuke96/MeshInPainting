# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import datetime
import math
import os
import random
import time
from tqdm import tqdm
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as torch_functional
from meshanything_train.engine import adjust_learning_rate, compute_learning_rate
from meshanything_train.misc import SmoothedValue
from scipy.ndimage import maximum_filter
from torchvision.transforms import ElasticTransform, InterpolationMode, RandomAffine

import contextlib
import gc
import subprocess
import sys

from meshpad.utils.data_utils import normalize_vertices
from meshpad.utils.pyrender_sketch import (
    angle2location,
    get_edge_pcd,
    get_random_location,
    init_renderer,
)

# Corners used as a fixed chamber with --fixed_view. They are the same ones that get_edge_pcd
# uses as default when location is None.
FIXED_VIEW_ANGLES = (0.45967938, np.pi / 4)


def make_view_kwargs(args):
    """kwargs rendering to go to postprocess_data_dict.

    Empty by default: Random camera at every era and sketch to lines, i.e. the
    original behaviour.

    --fixed_view  fix the chamber, removing the ambiguity of laying between the
                  conditioning and the target, which is in canonical frame.
    --cond_mode   choose what the model sees: projected contours (sketch)
                  or explicit 2.5D geometry (depth).
    """
    kw = {}
    if getattr(args, "fixed_view", False):
        kw["location"] = angle2location(*FIXED_VIEW_ANGLES)
    mode = getattr(args, "cond_mode", "sketch")
    if mode != "sketch":
        kw["cond_mode"] = mode
    return kw


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/engine.py
# add speculator
def validate_during_pause(args, step, epoch_index, logger=None):
    """Run blocking validation after saving a checkpoint.

    The training stays still: it's the only way to get the GPU on this machine,
    because the training process takes care of ~20 GB of 24 and the
    generation wants ~6. It frees the cache of the tenant (the weights and the
    Adam state remains, are few GB) and is called the validation script
    As a separate trial, so one of his crashes can't kill the training.

    Any error here is noted and ignored: losing a validation is
    acceptable, losing the run no.
    """
    script = getattr(args, "validation_script", None)
    if not script:
        return
    def _note(m):
        print(f"[validation] {m}", flush=True)
        if logger is not None:
            try: logger.info(f"[validation] {m}")
            except Exception: pass
    t0 = time.time()
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_memory = (torch.cuda.get_device_properties(0).total_memory
                  - torch.cuda.memory_reserved(0)) / 2**20
        _note(f"step {step}, epoch {epoch_index}: Cache released, ~{free_memory:.0f} MiB available")
        base = [sys.executable, script, "--once",
                "--run", args.checkpoint_dir, "--step", str(step), "--epoch_index", str(epoch_index),
                "--n", str(getattr(args, "validation_count", 16))]
        cl = getattr(args, "validation_classes", None)
        if cl: base += ["--class_ids", cl]

        # Two validations, not one. The first one keeps the targets fixed to those of the entire
        # historian: if they change together with the training you could no longer say if a
        # variation comes from the model or the meter. The second measure is the newly
        # introduced complexity range, which is the only thing that the curriculum should
        # change: without it, you would not know if it worked.
        passes_done = [("", getattr(args, "validation_face_limit", 0) or 0, 0)]
        band = getattr(args, "validation_band", None)
        if band:
            lo, _, hi = str(band).partition(":")
            passes_done.append(("band", int(hi), int(lo)))

        for et, mf, mn in passes_done:
            cmd = list(base)
            if et: cmd += ["--tag", et]
            if mf: cmd += ["--face_limit_exclusive", str(mf)]
            if mn: cmd += ["--min_faces", str(mn)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
            queue = (r.stdout or "").strip().splitlines()
            _note(f"[{et or 'base'}] " +
                  (queue[-1] if queue else f"destination {r.returncode}: {(r.stderr or '')[-300:]}"))
    except Exception as e:
        _note(f"skipped: {type(e).__name__} {e}")
    finally:
        try:
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
        _note(f"recovery of the training after {time.time()-t0:.0f}s")


def save_checkpoint(
    checkpoint_dir,
    model,
    optimizer,
    epoch,
    args,
    filename=None,
    speculator=None,
):

    checkpoint_name = os.path.join(checkpoint_dir, filename)
    try:
        weight_ckpt = model.module.state_dict()
    except Exception as e:
        weight_ckpt = model.state_dict()
    torch.save(weight_ckpt, os.path.join(checkpoint_dir, "addition.pth"))

    sd = {
        "model": weight_ckpt,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "args": args,
    }

    if speculator is not None:
        try:
            weight_ckpt_spec = speculator.module.state_dict()
        except Exception as e:
            weight_ckpt_spec = speculator.state_dict()
        sd["speculator"] = weight_ckpt_spec
        torch.save(weight_ckpt_spec, os.path.join(checkpoint_dir, "speculator.pth"))

    torch.save(sd, checkpoint_name)


def get_submeshes_cond_target(mesh, cond_vertex_mask, target_vertex_mask):
    """
    Extract conditional, target, and full submeshes based on vertex masks.

    Args:
        mesh (trimesh.Trimesh): Input mesh.
        cond_vertex_mask (np.ndarray): Boolean mask of vertices present in conditional mesh.
        target_vertex_mask (np.ndarray): Boolean mask of vertices present in target mesh.

    Returns:
        tuple: (cond_submesh, target_submesh, full_submesh)
            - cond_submesh (trimesh.Trimesh): Submesh containing conditional vertices only.
            - target_submesh (trimesh.Trimesh): Submesh containing target-only vertices.
            - full_submesh (trimesh.Trimesh): Submesh containing all masked vertices.
    """
    # Find the triangles that contain any of the masked vertices
    triangles = mesh.faces
    cond_mask_triangles = np.any(cond_vertex_mask[triangles], axis=1)
    full_mask_triangles = np.any(target_vertex_mask[triangles], axis=1)
    target_only_vertex_mask = target_vertex_mask & ~cond_vertex_mask
    target_mask_triangles = np.any(target_only_vertex_mask[triangles], axis=1)
    cond_mask_triangles = cond_mask_triangles & ~target_mask_triangles

    # Get the faces and vertices for the submesh
    cond_submesh = mesh.submesh([cond_mask_triangles], append=True)
    target_submesh = mesh.submesh([target_mask_triangles], append=True)
    full_submesh = mesh.submesh([full_mask_triangles], append=True)


    return cond_submesh, target_submesh, full_submesh


augmentations = [
    ElasticTransform(150.0, 12.5, fill=1.0, interpolation=InterpolationMode.NEAREST),
    RandomAffine(5, (0.05, 0.05), (0.95, 1.05), fill=1.0),
]


def augment_sketch(sketch):
    """
    Extract conditional, target, and full submeshes based on vertex masks.

    Args:
        mesh (trimesh.Trimesh): Input mesh.
        cond_vertex_mask (np.ndarray): Boolean mask of vertices present in conditional mesh.
        target_vertex_mask (np.ndarray): Boolean mask of vertices present in target mesh.

    Returns:
        tuple: (cond_submesh, target_submesh, full_submesh)
            - cond_submesh (trimesh.Trimesh): Submesh containing conditional vertices only.
            - target_submesh (trimesh.Trimesh): Submesh containing target-only vertices.
            - full_submesh (trimesh.Trimesh): Submesh containing all masked vertices.
    """
    for aug in augmentations:
        if np.random.rand() < 0.25:
            sketch = aug(sketch)
    return sketch


def postprocess_data_dict(data_dict, dataset, renderer, **kwargs):
    """
    Convert raw batch data into normalized meshes, submeshes, and sketch images
    suitable for model training, including conditional and target sequences.

    Args:
        data_dict (dict): Raw batch containing 'vertices' and 'sequence'.
        dataset (Dataset): Dataset object with tokenize() method and pad_id.
        renderer: Mesh renderer for generating edge-based sketches.
        **kwargs: Optional arguments controlling augmentation and cropping:
            - generation_prob (float)
            - do_generation_first (bool)
            - do_generation_last (bool)
            - crop_dir, crop_method, crop_center, crop_width
            - crop_dir2, crop_method2, crop_center2, crop_width2
            - location, up_vec, augment

    Returns:
        dict: Updated data_dict with:
            - 'image': batch of augmented sketches
            - 'conditional_sequence': sequence for conditional mesh
            - 'conditional_id_sequence': token IDs for conditional sequence
            - 'sequence': target sequence for generation
            - 'id_sequence': token IDs for target sequence
    """
    pad_id = dataset.pad_id

    meshes = dataset.get_meshes(data_dict)
    data_device = data_dict["vertices"].device
    images = []
    # With --cond_mode points the model receives a cloud sampled by the processed ALREADY mesh,
    # that is exactly what it has to reproduce: so conditioning and target speak of the same
    # geometry, and comparison with the sketch branch changes only one variable.
    use_point_cloud = kwargs.get("cond_mode") == "point_cloud"
    point_clouds = []
    conditional_sequence = torch.ones_like(data_dict["sequence"]) * pad_id
    conditional_id_sequence = torch.ones_like(data_dict["id_sequence"]) * pad_id
    target_sequence = torch.ones_like(data_dict["sequence"]) * pad_id
    target_id_sequence = torch.ones_like(data_dict["id_sequence"]) * pad_id

    # tree encoding The target is built HERE, not in the dataset, because it is this function
    # that separates the conditional part from the one to generate: the mesh to play is
    # comp_mesh_cube, not the one on the disk. Same point where AMT calls dataset.tokenize().
    use_tree = bool(getattr(dataset, "tree_encoding_enabled", False))
    if use_tree:
        _N = int(getattr(dataset, "max_steps", 1024))
        _B = data_dict["sequence"].shape[0]
        _dev = data_dict["sequence"].device
        alb_edges = torch.full((_B, _N, 6), -1, dtype=torch.long, device=_dev)
        alb_targets = torch.full((_B, _N, 3), -1, dtype=torch.long, device=_dev)
        alb_specials = torch.full((_B, _N), -1, dtype=torch.long, device=_dev)

    for i, mesh in enumerate(meshes):
        location = (
            get_random_location() if "location" not in kwargs else kwargs["location"]
        )
        up_vec = np.array([0, 1, 0]) if "up_vec" not in kwargs else kwargs["up_vec"]
        if use_point_cloud:
            from meshpad.models.point_encoder import point_cloud_from_mesh
            point_clouds.append(point_cloud_from_mesh(mesh))
        renders = get_edge_pcd(
            mesh, renderer, location, up_vec=up_vec
        )  # mesh get normalized to sphere

        # random cropping
        generation_prob = (
            0.25 if "generation_prob" not in kwargs else kwargs["generation_prob"]
        )

        do_generation_first = True 
        do_generation_last = True 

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

            mesh_comp_mask = np.ones(len(mesh_vertices), dtype=bool)
            do_generation_last = True
            sketch_mask_comp = np.ones_like(renders["points_world"][:, :, 0], dtype=bool)

            mesh_comp_mask = np.ones(len(mesh_vertices), dtype=bool)
            
            # Let's turn off the old second bugged cut.
            do_generation_last = True 
            
            sketch_mask_comp = np.ones_like(
                renders["points_world"][:, :, 0], dtype=bool
            )
        
        #cond_mesh_sphere, _, comp_mesh_sphere = get_submeshes_cond_target(
        #    mesh_sphere, mesh_cond_mask, mesh_comp_mask

        # Since comp_mesh_sphere is the whole object, its renders are the same as original
        # renders!

        if not do_generation_last:

            points_world = renders_comp["points_world"]
            depth_mask = renders_comp["depth_mask"]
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
        mesh_cube.vertices = normalize_vertices(mesh_cube.vertices)  # normalize to cube
        cond_mesh_cube, comp_mesh_cube, _ = get_submeshes_cond_target(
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
            # TARGET pruning, before any toking: if you prune only for the tree, the two arms of
            # a comparison see different meshes and the comparison no longer isolate encoding.
            if getattr(dataset, "repair_manifold", False):
                import trimesh as _tmp
                from meshpad.dataset.tree_encoding import pruned_faces as _pruned
                from meshpad.dataset.tree_encoding import dequantize as _deq
                try:
                    _Vq, _Fp = _pruned(np.asarray(comp_mesh_cube.vertices),
                                       np.asarray(comp_mesh_cube.faces),
                                       getattr(dataset, "tree_bit", 7))
                    if len(_Fp):
                        comp_mesh_cube = _tmp.Trimesh(
                            vertices=_deq(_Vq, getattr(dataset, "tree_bit", 7)),
                            faces=_Fp, process=False)
                except Exception as _e:
                    print(f"Pruning: sample {i} non-drinking ({_e})")

            target_sequence_i, target_id_sequence_i = dataset.tokenize(comp_mesh_cube)
            if use_tree:
                # Consistent wrap before: on our training is the cause of 97% of the violations
                # of variety (100 corners out of 103).
                import trimesh as _tm
                from meshpad.dataset.tree_encoding import tokenize_mesh as _tok_alb
                _ta = _tm.Trimesh(vertices=comp_mesh_cube.vertices,
                                      faces=comp_mesh_cube.faces, process=False)
                _tm.repair.fix_winding(_ta)
                try:
                    # been pruned up here for both arms.
                    _ar, _ob, _sp = _tok_alb(np.asarray(comp_mesh_cube.vertices),
                                             np.asarray(_ta.faces),
                                             dataset.tree_bit, False)
                    _k = min(len(_ar), alb_edges.shape[1])
                    alb_edges[i, :_k] = torch.as_tensor(_ar[:_k], device=_dev)
                    alb_targets[i, :_k] = torch.as_tensor(_ob[:_k], device=_dev)
                    _spk = _sp[:_k].copy()
                    _spk[-1] = 2            # Close the truncated sequence anyway
                    alb_specials[i, :_k] = torch.as_tensor(_spk, device=_dev)
                except Exception as _e:
                    # Empty line: special all -1, then masked in loss. You don't skip the
                    # sample, because the sketch and the rest of the batch have already been
                    # built.
                    print(f"Tree: sample {i} non-tokenizable ({_e})")
            
            target_sequence_i = torch.tensor(
                target_sequence_i, device=data_device, dtype=torch.long
            )
            target_id_sequence_i = torch.tensor(
                target_id_sequence_i, device=data_device, dtype=torch.long
            )
            sketch_mask_comp = renders_comp["depth_mask"]  # true for exist

        if kwargs.get("cond_mode", "sketch") == "depth":
            # Depth map instead of contours: same camera, same format [3, H, W] in [0,1], but
            # the model receives explicit 2.5D geometry instead of just projected lines. Near =
            # dark,
            d = np.asarray(renders_comp["depth"], dtype=np.float32)
            m = np.asarray(renders_comp["depth_mask"], dtype=bool)
            dn = np.ones_like(d)
            if m.any():
                lo, hi = d[m].min(), d[m].max()
                dn[m] = (d[m] - lo) / (hi - lo + 1e-8)
            sketch = np.stack([dn, dn, dn], axis=0)
        else:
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
        if np.random.rand() < 0.5 and not do_generation_first:
            sketch_mask_bbox = maximum_filter(sketch_mask_bbox, size=3)
            red_mask = sketch_mask_bbox

        sketch[0, red_mask] = 1.0
        sketch = torch.tensor(sketch).to(data_device)
        if kwargs.get("augment", True):
            sketch = augment_sketch(sketch)

        images.append(sketch)
        conditional_sequence[i, : len(conditional_sequence_i)] = conditional_sequence_i
        conditional_id_sequence[i, : len(conditional_id_sequence_i)] = (
            conditional_id_sequence_i
        )
        target_sequence[i, : len(target_sequence_i)] = target_sequence_i
        target_id_sequence[i, : len(target_id_sequence_i)] = target_id_sequence_i

    images = torch.stack(images, dim=0)
    data_dict["image"] = images
    if use_point_cloud:
        # on the same device of the rest of the batch: here we are already inside the training
        # cycle, the dataloader has already moved everything, and a tensioner created now would
        # remain on CPU by failing the forward
        data_dict["point_cloud"] = torch.from_numpy(
            np.stack(point_clouds, axis=0)).float().to(data_device)
    data_dict["conditional_sequence"] = conditional_sequence
    data_dict["conditional_id_sequence"] = conditional_id_sequence
    data_dict["sequence"] = target_sequence
    data_dict["id_sequence"] = target_id_sequence
    if use_tree:
        data_dict["edges"] = alb_edges
        data_dict["targets"] = alb_targets
        data_dict["specials"] = alb_specials

    return data_dict


# adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/engine.py
# add meshpad data generation for self-supervised training
def do_train(args, model, dataloaders, logger, accelerator):
    """
    Standard training loop for the main model using MeshPad data processing.

    Args:
        args (argparse.Namespace): Training configuration parameters.
        model (torch.nn.Module): The model to train.
        dataloaders (dict): Dictionary containing 'train' and 'test' dataloaders.
        logger: Logging object for printing and recording metrics.
        accelerator: HuggingFace Accelerator for distributed and mixed-precision training.

    Functionality:
        - Initializes renderer, optimizer, and optionally loads pretrained weights.
        - Prepares dataloaders and model for distributed training.
        - Runs training over epochs with gradient accumulation and dynamic LR scheduling.
        - Performs periodic checkpointing and evaluation.
        - Returns nothing; final checkpoint saved at end.
    """
    renderer = init_renderer()

    optimizer = torch.optim.AdamW(
        filter(
            lambda params: params.requires_grad, model.parameters()
        ),  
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

    dataloaders["train"], dataloaders["val"], model, optimizer = accelerator.prepare(
        dataloaders["train"],
        dataloaders["val"],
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
                generation_prob=args.generation_prob,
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
                    accelerator.log(dict(loss_dict), step=curr_iter)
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
                    for eval_batch in enumerate(dataloaders["val"]):
                        eval_batch = postprocess_data_dict(
                            eval_batch,
                            dataloaders["val"].dataset,
                            renderer,
                            generation_prob=args.generation_prob,
                        )
                        with torch.no_grad():
                            with accelerator.autocast():
                                outputs = model(eval_batch)
                        loss += outputs["loss"]
                    eval_loss_dict = {
                        "eval_loss": loss.item() / len(dataloaders["val"])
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

def compute_loss_and_acc(args, outputs, speculator):
    """
    Calculate loss and accuracy while maintaining the original return signature.
    """
    hidden_states = outputs["hidden_states"]
    embeds = torch.cat([
        hidden_states[-4], hidden_states[-3],
        hidden_states[-2], hidden_states[-1]
    ], dim=-1)

    logit = outputs["logit"]
    label = outputs["label"]
    lebel_len = label.shape[1]

    logit = logit[:, -lebel_len:]
    embeds = embeds[:, -lebel_len - 1: -1]

    pad_label = torch.ones(
        (label.shape[0], 2), dtype=label.dtype, device=label.device
    ) * 2
    label_for_spec = torch.cat([label, pad_label], dim=1)
    
    _only = bool(getattr(args, "speculator_only", False))
    # Gradient that goes up from the speculator DOWN THE decoder. It is the difference that
    # counts compared to --speculator_only, where \'embeds.detach() is cutting that road:
    # without, the X step hidden states are never pushed to codify Y and Z, and it is exactly
    # the information that the 30/10 test found absent (acceptance 7% in training on a trained
    # decoder without). Co-adaptation can only take place here.
    _joint = bool(getattr(args, "joint_speculator", False))
    if _joint:
        preds = speculator(embeds, label_for_spec)
    elif _only:
        preds = speculator(embeds.detach(), label_for_spec)
    else:
        with torch.no_grad():
            preds = speculator(embeds, label_for_spec)
    label = label[:, :lebel_len]
    face_label = outputs["face_label"]

    # Special tokens
    separator_id = 131
    eos_id = 1
    bos_id = 0

    # Semantic Masks
    is_geometric = (label >= 3) & (label < separator_id)
    is_separator = (label == separator_id)
    is_eos = (label == eos_id)
    is_bos = (label == bos_id)

    # Specific masks for axes and syntax
    mask_formatting = (is_separator | is_eos | is_bos)
    vertex_start = torch.isin(face_label, torch.LongTensor([4, 7, 10, 13]).to(face_label.device)) & is_geometric
    vertex_middle = torch.isin(face_label, torch.LongTensor([5, 8, 11, 14]).to(face_label.device)) & is_geometric
    vertex_end = torch.isin(face_label, torch.LongTensor([6, 9, 12, 15]).to(face_label.device)) & is_geometric

    # X→Y and X→Z alignment for the speculator
    mask_x_for_y = torch.zeros_like(vertex_middle)
    mask_x_for_y[:, :-1] = vertex_middle[:, 1:]
    mask_x_for_z = torch.zeros_like(vertex_end)
    mask_x_for_z[:, :-2] = vertex_end[:, 2:]


    # TOKEN-INDEX With --tok_index a vertex already issued is A token over the separator instead
    # of three coordinates. Without this mask those tokens remain out of
    _tok_idx = bool(getattr(args, "vertex_indices_enabled", False))
    _base_index = separator_id + 3          # 134: first token-index in model space
    if _tok_idx:
        is_index = label >= _base_index
    else:
        is_index = torch.zeros_like(is_separator)

    speculator_mask = vertex_middle | vertex_end
    loss_mask = is_geometric | is_separator | is_eos | is_bos | is_index

    # MASK OF AGGANCE Marks the coordinates of a ALREADY vertex first emitted in the sequence.
    # Measured on the ground truth: they are 37% of tokens, and they are the only ones that have
    # to match EXACTLY. A bin waste on a new vertex is imperceptible; on a hook opens a seam and
    # adds an connected component. In cross-entropy today they weigh the same. It is derived
    # HERE from the true sequence and not from the dataset: "face_ids" also travels in
    # generation, where the model cannot know in advance whether the vertex it is about to issue
    # will be a reuse. Putting it in the data would create a signal present in training and
    # absent in generation.
    with torch.no_grad():
        mask_attachment = torch.zeros_like(loss_mask)
        # With token-index the reuse no longer passes through the coordinates: the mask would
        # not find anything and the path to the neighborhood is no longer valid, because a
        # reusable summit occupies a position instead of three.
        _start_index = (vertex_start & loss_mask) if not _tok_idx else torch.zeros_like(loss_mask)
        _L = label.shape[1]
        for _b in range(label.shape[0]):
            _pos = torch.nonzero(_start_index[_b], as_tuple=False).flatten()
            _pos = _pos[_pos + 2 < _L]          # serve the complete tern
            if _pos.numel() < 2:
                continue
            _c0 = (label[_b][_pos].long() - 3).clamp(0, 127)
            _c1 = (label[_b][_pos + 1].long() - 3).clamp(0, 127)
            _c2 = (label[_b][_pos + 2].long() - 3).clamp(0, 127)
            _h = _c0 * 16384 + _c1 * 128 + _c2
            _, _inv = torch.unique(_h, return_inverse=True)
            _idx = torch.arange(_h.numel(), device=_h.device)
            _before_count = torch.full((int(_inv.max().item()) + 1,), _h.numel(),
                                dtype=torch.long, device=_h.device)
            _before_count.scatter_reduce_(0, _inv, _idx, reduce="amin")
            _reuse = _idx != _before_count[_inv]       # is not the first occurrence
            if _reuse.any():
                _p = _pos[_reuse]
                mask_attachment[_b, _p] = True
                mask_attachment[_b, _p + 1] = True
                mask_attachment[_b, _p + 2] = True
        mask_attachment &= loss_mask

    if _joint:
        pred_combined = torch.zeros_like(preds[0])
        pred_combined[vertex_middle] = preds[0][mask_x_for_y]
        pred_combined[vertex_end] = preds[1][mask_x_for_z]
        pred_for_loss = torch.where(speculator_mask.unsqueeze(-1), pred_combined, logit)
    else:
        # NO-SPECULATOR TEST: all loss passes from LLAMA logits
        pred_for_loss = logit
    if pred_for_loss.dim() == 4:
        pred_for_loss = pred_for_loss.squeeze(1)

    # CUDA PROTECTION: safe_label Avoid crashing "srcIndex < srcSelectDimSize" taking tokens out
    # of vocab to 0
    max_vocab = pred_for_loss.size(-1)
    safe_label = label.clone()
    safe_label[(safe_label >= max_vocab) | (~loss_mask)] = 0


    # SOFT TARGETS: with --label_smooth_sigma > 0 the target of geometric tokens only becomes
    # a Gaussian on adjacent bins, clamped in 3..130 to not trespass into the separator (131) or
    # special tokens. Formatting remains one-hot. Thus the loss measures a geometric error, not
    # symbolic.
    _sigma = float(getattr(args, "label_smooth_sigma", 0.0) or 0.0)
    if _sigma > 0:
        _logp = torch_functional.log_softmax(pred_for_loss, dim=-1)
        with torch.no_grad():
            _t = torch.zeros_like(_logp)
            _t.scatter_(-1, safe_label.unsqueeze(-1), 1.0)
            # Smoothing ONLY on the free coordinates: on the docks the target remains one-hot,
            # because spreading mass on neighboring bins is exactly the error to avoid where it
            # needs to center exact.
            _geo = (is_geometric & loss_mask & ~mask_attachment).unsqueeze(-1).to(_logp.dtype)
            for _o in (-2, -1, 1, 2):
                _w = float(np.exp(-(_o * _o) / (2.0 * _sigma * _sigma)))
                _nb = (safe_label + _o).clamp(3, 130).unsqueeze(-1)
                _t.scatter_add_(-1, _nb, _geo * _w)
            _t = _t / _t.sum(-1, keepdim=True).clamp_min(1e-8)
        loss_per_token = -(_t * _logp).sum(-1)
    else:
        loss_per_token = torch_functional.cross_entropy(
            pred_for_loss.permute(0, 2, 1),
            safe_label,
            reduction="none",
        )

    
    loss_f = torch.sum(loss_per_token * (mask_formatting & loss_mask)) / (torch.sum(mask_formatting & loss_mask) + 1e-8)
    loss_x = torch.sum(loss_per_token * (vertex_start & loss_mask)) / (torch.sum(vertex_start & loss_mask) + 1e-8)

    # NO-SPECULATOR TEST: Y and Z are predicted by LLAMA, so they also enter into loss_llama,
    # with the same weights w_y / w_z as before
    loss_y = torch.sum(loss_per_token * (vertex_middle & loss_mask)) / (torch.sum(vertex_middle & loss_mask) + 1e-8)
    loss_z = torch.sum(loss_per_token * (vertex_end & loss_mask)) / (torch.sum(vertex_end & loss_mask) + 1e-8)
    loss_llama = (loss_f * args.w_llama) + (loss_x * args.w_x) + (loss_y * args.w_y) + (loss_z * args.w_z)

    # LOSS ON TOKEN-INDEX Separate and observable term, like loss_agg: an error on an index is
    # not a bin shift, it's a wrong vertex, so it has to be looked at alone and not added into
    # the coordinates terms.
    _n_idx = (is_index & loss_mask).sum()
    if _n_idx > 0:
        loss_idx = torch.sum(loss_per_token * (is_index & loss_mask)) / (_n_idx + 1e-8)
        loss_llama = loss_llama + float(getattr(args, "index_weight", 1.0) or 1.0) * loss_idx
        compute_loss_and_acc.last_value_idx = float(loss_idx.detach())
        compute_loss_and_acc.share_idx = float(_n_idx.detach()) / float(loss_mask.sum().detach().clamp_min(1))
    else:
        compute_loss_and_acc.last_value_idx = 0.0
        compute_loss_and_acc.share_idx = 0.0

    # WEIGHT ON THE COORDINATE OF ADDITIVE AND Separate TIME, not a multiplier in loss_x/y/z:
    # with w_angg = 0 the behavior is identical to before, so run remains comparable; the value
    # can be observed alone on TensorBoard. With w_continuity the size we were intervening on
    # remained invisible for 39 hours because added into loss_llama: not to be redone; the
    # existing normalizations do not touch, therefore the weight does not alter the actual
    # learning rate.
    _wa = float(getattr(args, "attachment_weight", 0.0) or 0.0)
    _n_agg = mask_attachment.sum()
    if _n_agg > 0:
        loss_agg = torch.sum(loss_per_token * mask_attachment) / (_n_agg + 1e-8)
        if _wa > 0:
            loss_llama = loss_llama + _wa * loss_agg
        compute_loss_and_acc.last_attachment = float(loss_agg.detach())
        compute_loss_and_acc.share_agg = float(_n_agg.detach()) / float(loss_mask.sum().detach().clamp_min(1))
    else:
        compute_loss_and_acc.last_attachment = 0.0
        compute_loss_and_acc.share_agg = 0.0

    # CONTINUATION OF THE STRIPES Penalizes the mass of probability assigned to the separator in
    # positions where the real token is NOT a separator. Attack measured error (too many
    # separators -> short strips -> mesh in ~180 fragments) without touching the opposite case,
    # which the pattern does not commit. Bounded in [0,1], then stable.
    _wc = float(getattr(args, "w_continuity", 0.0) or 0.0)
    if _wc > 0:
        _p_sep = torch_functional.softmax(pred_for_loss, dim=-1)[..., separator_id]
        _non_sep = (is_geometric & loss_mask)
        loss_cont = torch.sum(_p_sep * _non_sep) / (torch.sum(_non_sep) + 1e-8)
        loss_llama = loss_llama + _wc * loss_cont
        # Exhibition for TensorBoard WITHOUT touching the signature of the function nor its call
        # points. Measured on 24/09: without this line the term remains added into loss_llama
        # and the size on which the experiment intervenes is invisible for all ~39 hours of the
        # run.
        compute_loss_and_acc.last_value_cont = float(loss_cont.detach())


    # The speculator is no longer trained in this test: let's keep a tensioner to zero for
    # do_train_spec log loss_spec.item(). In the joint branch loss_y and loss_z are ALREADY's
    # loss of the speculator, because loss_per_token is calculated by pred_for_loss, which
    # carries its logits on Y and Z. Adding another one would count twice.
    loss_spec = torch.zeros((), device=loss_llama.device, dtype=loss_llama.dtype)

    # Total loss (used for backprop)
    loss = loss_llama + loss_spec

    with torch.no_grad():
        pred_labels = pred_for_loss.argmax(dim=-1)
        match = (pred_labels == label).float()
        
        # Accuracy keeping the original masks. But now they both measure LLAMA. The comparison
        # between the two says if the model struggles on the axes that were previously delegated
        # to the speculator.
        mask_llama_acc = (mask_formatting | vertex_start) & loss_mask
        acc_llama = (match * mask_llama_acc).sum().item() / (mask_llama_acc.sum().item() + 1e-8)
        
        mask_spec_acc = speculator_mask & loss_mask
        acc_spec = (match * mask_spec_acc).sum().item() / (mask_spec_acc.sum().item() + 1e-8)
        
        acc = (acc_llama + acc_spec) / 2.0

    if _only:
        with torch.no_grad():
            _selection = pred_for_loss.argmax(dim=-1)
            _t_y = torch.zeros_like(_selection); _t_y[:, :-1] = _selection[:, 1:]
            _t_z = torch.zeros_like(_selection); _t_z[:, :-2] = _selection[:, 2:]
        if mask_x_for_y.any() and mask_x_for_z.any():
            loss_spec = (
                torch_functional.cross_entropy(preds[0][mask_x_for_y].float(), _t_y[mask_x_for_y])
                + torch_functional.cross_entropy(preds[1][mask_x_for_z].float(), _t_z[mask_x_for_z])
            )
        else:
            loss_spec = preds.sum() * 0.0
        loss = loss_spec
        with torch.no_grad():
            _ok_y = (preds[0].argmax(dim=-1) == _t_y) & mask_x_for_y
            _ok_z = (preds[1].argmax(dim=-1) == _t_z) & mask_x_for_z
            _vert = mask_x_for_y & mask_x_for_z
            # check); ac_llama here = Y only accepted
            acc_spec = ((_ok_y & _ok_z) & _vert).sum().item() / (_vert.sum().item() + 1e-8)
            acc_llama = _ok_y.sum().item() / (mask_x_for_y.sum().item() + 1e-8)
            acc = acc_spec

    # ACCEPTANCE OF Y AND Z IN THE JOINT BRANCH In the joint branch ... ...acc...is normal
    # accuracy on tokens, not the share of vertices in which the mirror is right Y and Z
    # together -- which is the only number on which you decide whether co-adaptation is taking
    # place. Here the target are the REVE labels, not the decoder choices. Without this line the
    # stop criterion would not be measurable: it is the error already made with w_continuity,
    # where the size on which the experiment intervened remained invisible for 39 hours.
    if _joint:
        with torch.no_grad():
            _vy = label.clone(); _vy[:, :-1] = label[:, 1:]
            _vz = label.clone(); _vz[:, :-2] = label[:, 2:]
            _oy = (preds[0].argmax(dim=-1) == _vy) & mask_x_for_y
            _oz = (preds[1].argmax(dim=-1) == _vz) & mask_x_for_z
            _vt = mask_x_for_y & mask_x_for_z
            compute_loss_and_acc.acceptance = (
                float(((_oy & _oz) & _vt).sum().item()) / (float(_vt.sum().item()) + 1e-8))

    # Return exactly the same 11 values as the original
    return loss, loss_llama, loss_spec, acc_llama, acc_spec, acc, logit, preds, label, face_label, pred_for_loss
# SCHEDULED SAMPLING: replaces Y and Z in the sequence with those predicted by the speculator,
# with increasing probability over time

def compute_loss_and_acc_vq(args, outputs, autoencoder, speculator):
    """
    Calculate loss and accuracy while maintaining the original return signature.
    Adapted for VQ-VAE tokens by grouping in triplets (N-gram).
    """
    import torch.nn.functional as torch_functional
    import torch

    hidden_states = outputs["hidden_states"]
    embeds = torch.cat([
        hidden_states[-4], hidden_states[-3],
        hidden_states[-2], hidden_states[-1]
    ], dim=-1)

    logit = outputs["logit"]
    label = outputs["label"]
    lebel_len = label.shape[1]

    logit = logit[:, -lebel_len:]
    embeds = embeds[:, -lebel_len - 1: -1]

    pad_label = torch.ones(
        (label.shape[0], 2), dtype=label.dtype, device=label.device
    ) * 2
    label_for_spec = torch.cat([label, pad_label], dim=1)
    
    preds = speculator(embeds, label_for_spec)
    label = label[:, :lebel_len]
    face_label = outputs.get("face_label", label)

    # VQ-VAE CHANGE: Dynamic Separator The separator adapts to the size of the Codebook (e.g.
    # 16384 + 3)
    separator_id = autoencoder.codebook_size + 3
    eos_id = 1
    bos_id = 0

    # Semantic masks updated to the entire range of VQ-VAE
    is_geometric = (label >= 3) & (label < separator_id)
    is_separator = (label == separator_id)
    is_eos = (label == eos_id)
    is_bos = (label == bos_id)

    # HACK TRIPLETTE: Face_label replacement We assign the masks "X, Y, Z" cyclically based on
    # the position to make the Speculator perform an N-gram prediction (it predicts the next 2
    # tokens).
    positions = torch.arange(lebel_len, device=label.device).unsqueeze(0).expand(label.shape[0], -1)
    first_geo_idx = (is_geometric.int().argmax(dim=1, keepdim=True))
    relative_pos = positions - first_geo_idx

    mask_formatting = (is_separator | is_eos | is_bos)
    
    # vertex_start acts as a Token base (ex X), middle and end for the Speculator
    vertex_start = (relative_pos % 3 == 0) & is_geometric
    vertex_middle = (relative_pos % 3 == 1) & is_geometric
    vertex_end = (relative_pos % 3 == 2) & is_geometric

    # Base alignment→Pred1 and Base→Pred2 for the speculator
    mask_x_for_y = torch.zeros_like(vertex_middle)
    mask_x_for_y[:, :-1] = vertex_middle[:, 1:]
    mask_x_for_z = torch.zeros_like(vertex_end)
    mask_x_for_z[:, :-2] = vertex_end[:, 2:]

    pred_combined = torch.zeros_like(preds[0])
    pred_combined[vertex_middle] = preds[0][mask_x_for_y]
    pred_combined[vertex_end] = preds[1][mask_x_for_z]

    speculator_mask = vertex_middle | vertex_end
    loss_mask = is_geometric | is_separator | is_eos | is_bos
    
    pred_for_loss = torch.where(speculator_mask.unsqueeze(-1), pred_combined, logit)
    if pred_for_loss.dim() == 4:
        pred_for_loss = pred_for_loss.squeeze(1)

    # CUDA PROTECTION: Safe_label Dynamics: reads the exact size of the embedding matrix
    max_vocab = pred_for_loss.size(-1)
    safe_label = label.clone()
    safe_label[(safe_label >= max_vocab) | (~loss_mask)] = 0

    loss_per_token = torch_functional.cross_entropy(
        pred_for_loss.permute(0, 2, 1),
        safe_label,
        reduction="none",
    )
    
    loss_f = torch.sum(loss_per_token * (mask_formatting & loss_mask)) / (torch.sum(mask_formatting & loss_mask) + 1e-8)
    
    # The former loss_x now oversees the basic tokens
    loss_x = torch.sum(loss_per_token * (vertex_start & loss_mask)) / (torch.sum(vertex_start & loss_mask) + 1e-8)
    loss_llama = (loss_f * args.w_llama) + (loss_x * args.w_x)

    # The former loss_y and loss_z now oversee the Predictive Accuracy of the Speculator
    loss_spec_y = torch.sum(loss_per_token * (vertex_middle & loss_mask)) / (torch.sum(vertex_middle & loss_mask) + 1e-8)
    loss_spec_z = torch.sum(loss_per_token * (vertex_end & loss_mask)) / (torch.sum(vertex_end & loss_mask) + 1e-8)
    loss_spec = (loss_spec_y * args.w_y) + (loss_spec_z * args.w_z)

    # Total loss (used for backprop)
    loss = loss_llama + loss_spec

    with torch.no_grad():
        pred_labels = pred_for_loss.argmax(dim=-1)
        match = (pred_labels == label).float()
        
        # Accuracy maintaining logic
        mask_llama_acc = (mask_formatting | vertex_start) & loss_mask
        acc_llama = (match * mask_llama_acc).sum().item() / (mask_llama_acc.sum().item() + 1e-8)
        
        mask_spec_acc = speculator_mask & loss_mask
        acc_spec = (match * mask_spec_acc).sum().item() / (mask_spec_acc.sum().item() + 1e-8)
        
        acc = (acc_llama + acc_spec) / 2.0

    # Return exactly the same 11 values as the original
    return loss, loss_llama, loss_spec, acc_llama, acc_spec, acc, logit, preds, label, face_label, pred_for_loss

def label_sequence_alignment(batch_data_label, outputs):
    """Measure the offset between labels and sequence tokens after BOS insertion and batch trimming."""
    label = outputs["label"]
    seq = batch_data_label["sequence"]
    L = min(label.shape[1], seq.shape[1])
    for k in (1, 0):
        n = L - k
        if n <= 8:
            continue
        a = label[:, k:k + n].long()
        b = seq[:, :n].long()
        valid_entries = (b >= 0) & (a > 2)
        if valid_entries.sum() == 0:
            continue
        if torch.all(a[valid_entries] - 3 == b[valid_entries]):
            return k
    return None


def apply_scheduled_sampling(batch_data_label, outputs, speculator, curr_iter, max_iters, args=None):
    """It replaces some true coordinates with the predictions of the model itself.

    Attacks the exposure bias: in training the model always receives the
    correct context, in generation starts from its own errors. With 97.9% of
    accuracy for tokens a 523 token sequence contains ~16 wrong,
    and the model never learned to go from there.

    Rewritten on October 21, 2026. The original version took the predictions
    from SPECULATOR, which in this configuration is disabled (loss_spec a
    zero, LLAMA predicts all three coordinates), and it was still coming out immediately
    because the condition was commented: SS has never been active in any
    Project run.

    With MESHPAD_SS_AUTOTEST=1 replaces with the ground-truth values instead of with the
    predictions: the loss must be identical to SS off, and is the control
    that indexation is fair.
    """
    _max = float(getattr(args, "ss_max", 0.0) or 0.0) if args is not None else 0.0
    if _max <= 0 or max_iters <= 0:
        return batch_data_label, False
    prob = _max * (curr_iter / max_iters)
    if prob <= 0:
        return batch_data_label, False

    with torch.no_grad():
        k = label_sequence_alignment(batch_data_label, outputs)
        if k is None:
            return batch_data_label, False

        label = outputs["label"]
        face_label = outputs["face_label"]
        logit = outputs["logit"]
        L = label.shape[1]
        if logit.dim() == 4:
            logit = logit.squeeze(1)
        logit = logit[:, -L:]

        # coordinates only: never separator, bos or eos
        geo = (label >= 3) & (label < 131) & torch.isin(
            face_label, torch.arange(4, 16, device=face_label.device))

        if os.environ.get("MESHPAD_SS_AUTOTEST", "0") == "1":
            pred = label.clone()                       # vacuum replacement
        else:
            pred = logit.argmax(dim=-1)

        choose = (torch.rand_like(label, dtype=torch.float) < prob) & geo
        if choose.sum() == 0:
            return batch_data_label, False

        seq = batch_data_label["sequence"].clone()
        n = min(L - k, seq.shape[1])
        src = (pred[:, k:k + n] - 3).clamp(0, 127)
        msk = choose[:, k:k + n] & (seq[:, :n] >= 0)
        seq[:, :n] = torch.where(msk, src.to(seq.dtype), seq[:, :n])
        batch_data_label["sequence"] = seq

    return batch_data_label, True


def average_gradients(parameters_info, n_processes):
    """Average gradients between GPUs, instead of DDP syncing.

    With DDP the multi-GPU run stopped: before for parameters that did not
    receive gradient (cond_embed is defined but never used in the forward), then,
    with find_unused_parameters, for a parameter "marked as ready twice."
    Here the backward runs in model.no_sync(), so DDP hook don't
    nothing, and after the backward you do by hand the same media that would DDP.

    A gradientless parameter on ALL GPUs remains without (grad None), as
    with a single GPU: AdamW skips it instead of applying the weight decay.
    If there's only one GPU, the others contribute zeros.
    """
    dist = torch.distributed
    dev = parameters_info[0].device
    ha = torch.tensor([p.grad is not None for p in parameters_info], dtype=torch.float32, device=dev)
    dist.all_reduce(ha)
    per_type = defaultdict(list)
    for p, h in zip(parameters_info, ha.tolist()):
        if h == 0:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        per_type[p.grad.dtype].append(p)

    def _reduce_values(group_name):
        flat_data = torch.cat([q.grad.reshape(-1) for q in group_name])
        dist.all_reduce(flat_data)
        flat_data.div_(n_processes)
        start_index = 0
        for q in group_name:
            k = q.grad.numel()
            q.grad.copy_(flat_data[start_index:start_index + k].view_as(q.grad))
            start_index += k

    # blocks from ~16M elements, not to duplicate in memory all gradients
    for group_name_kind in per_type.values():
        block, dim = [], 0
        for p in group_name_kind:
            block.append(p)
            dim += p.numel()
            if dim >= 2 ** 24:
                _reduce_values(block)
                block, dim = [], 0
        if block:
            _reduce_values(block)


# do_train_spec

def do_train_spec(args, model, speculator, dataloaders, logger, accelerator):
    # Tree encoding: different model, loss calculated in the forward, no speculator and no
    # scheduled sampling. See MeshPadTree.
    _tree = bool(getattr(args, "tree_encoding_enabled", False))
    renderer = init_renderer()

    view_kwargs = make_view_kwargs(args)
    if "location" in view_kwargs:
        print("[*] Active fixed view: same room for all meshes, at any time.")
    else:
        print("[*] Random view at each epoch (original behavior).")
    if view_kwargs.get("cond_mode"):
        print(f"[*] Condition: {view_kwargs['cond_mode']}")


    target_idx = getattr(args, 'fixed_debug_index', 0) 
    
    fixed_debug_batch = None
    if accelerator.is_main_process:
        from torch.utils.data._utils.collate import default_collate
        ds = dataloaders["train"].dataset
        
        # 1. We extract the specific object and create a batch size 1
        print(f"[*] Batch creation of fixed debugging for index: {target_idx}")
        raw_item = ds[target_idx]
        batch_to_process = default_collate([raw_item])
        
        # 2. Post-process (generating sketch, token, etc.)
        processed_batch = postprocess_data_dict(
            batch_to_process, ds, renderer, 
            generation_prob=0.0, # Full display force
            **make_view_kwargs(args),
        )
        
        # 3. GPU-STOP: We use 'processed_batch' and not 'batch' to avoid losing post-processing
        fixed_debug_batch = {
            k: v.to(accelerator.device) if isinstance(v, torch.Tensor) else v 
            for k, v in processed_batch.items()
        }
        
        # 4. Saving Reference Image
        os.makedirs("visualize_training", exist_ok=True)
        import torchvision.transforms as T
        img_ref = fixed_debug_batch["image"][0].cpu()
        T.ToPILImage()(img_ref).save("visualize_training/reference_object.jpg")
        print(f"[DEBUG] Reference image (index) {target_idx}) saved.")
    model.train()
    for name, param in model.named_parameters():
        if "cond_head_proj" in name or "cond_proj" in name:
            param.requires_grad = True

    # Express verification: RADIO must remain frozen.
    n_vt = sum(p.numel() for n_, p in model.named_parameters()
               if "vision_tower" in n_ and p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Trainable parameters: {n_tot:,} total "
          f"{n_vt:,} in vision_tower (expected 0)")
    if n_vt:
        print("    RADIO is not frozen: the training will cost ~10 GB more.")

    _only = bool(getattr(args, "speculator_only", False))
    if _only:
        for p in model.parameters():
            p.requires_grad = False
        print("[*] --speculator_only: frozen decoder, training only the speculator")

    llama_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    
    if _only:
        optimizer = torch.optim.AdamW(
            [{'params': list(speculator.parameters()), 'lr_scale': 1.0}],
            lr=args.base_lr, weight_decay=args.weight_decay)
    elif speculator is not None:
        speculator_params = list(speculator.parameters())
        # We divide the parameters into two groups. The Speculator will go to 5% of the LLAMA
        # speed.
        optimizer = torch.optim.AdamW([
            {'params': llama_params, 'lr_scale': 1.0},        # Group 0: Lora
            # The speculator is a small head that from scratch learns slow if kept in step with
            # the transformer: --lr_scale_speculator releases it.
            {'params': speculator_params,
             'lr_scale': float(getattr(args, "lr_scale_speculator", 1.0) or 1.0)}
        ], lr=args.base_lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(llama_params, lr=args.base_lr, weight_decay=args.weight_decay)
    start_epoch = 0
    if args.pretrained_weights is not None:
        sd = torch.load(
            args.pretrained_weights, map_location=torch.device("cpu"), weights_only=False
        )
        epoch = sd["epoch"]
        print(f"[*] Resumption from {args.pretrained_weights} • time {epoch}")
        model.load_state_dict(sd["model"], strict=not args.no_strict)
        if speculator is not None:
            speculator.load_state_dict(sd["speculator"])
        optimizer.load_state_dict(sd["optimizer"])
        start_epoch = epoch

    if accelerator.state.num_processes > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if speculator is not None:
            speculator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(speculator)

    if speculator is not None:
        dataloaders["train"], dataloaders["val"], model, speculator, optimizer = accelerator.prepare(
            dataloaders["train"], dataloaders["val"], model, speculator, optimizer,
        )
    else:
        dataloaders["train"], dataloaders["val"], model, optimizer = accelerator.prepare(
            dataloaders["train"], dataloaders["val"], model, optimizer,
        )

    max_iters = args.max_epoch * int(np.ceil(len(dataloaders["train"]) / args.gradient_accumulation_steps))
    time_delta = SmoothedValue(window_size=10)

    # Multi-GPU: hand mediated gradients (mean_gradients), not DDP. Same order of parameters on
    # each process, so the collectives match.
    _multi = accelerator.num_processes > 1
    _parameters_info = [p for p in model.parameters() if p.requires_grad]

    if speculator is not None:
        speculator.train()
    if args.start_epoch == -1:
        args.start_epoch = start_epoch

    curr_iter = args.start_epoch * int(np.ceil(len(dataloaders["train"]) / args.gradient_accumulation_steps))
    curr_time = time.time()
    loss_dict = defaultdict(list)

    _epoch_losses = []
    _epoch_accuracy = []
    for curr_epoch in range(args.start_epoch, args.max_epoch):
        _epoch_losses.clear()
        _epoch_accuracy.clear()

        # NEW: LOG THE FIXED EXAMPLE EVERY 10 EPOCHS Jump with the tree: dump of flat tokens, which
        # do not exist here.
        if curr_epoch % 10 == 0 and accelerator.is_main_process and not _tree:
            model.eval()
            if speculator is not None: speculator.eval()
            
            with torch.no_grad():
                with accelerator.autocast():
                    # We use the batch instead of the shuffle. Modules discarded by DDP: this
                    # forward only does the main process, and it must not go from any
                    # distributed logic.
                    outputs_debug = accelerator.unwrap_model(model)(fixed_debug_batch, with_speculator=True)

                    # We calculate loss/acc only to extract logs (pred_for_loss)
                    _, _, _, _, _, _, logit_d, preds_d, label_d, face_label_d, pred_for_loss_d = \
                        compute_loss_and_acc(args, outputs_debug,
                                             accelerator.unwrap_model(speculator) if speculator is not None else None)
            
            # Saving .txt and .jpg files (using fixed_debug_batch data)
            os.makedirs("visualize_training", exist_ok=True)
            # Use currr_epoch in file name to see time evolution
            filename = f"visualize_training/epoch_{curr_epoch}"
            
            # Rescue logic similar to what you already have: 1. Save image:
            # fixed_debug_batch["image"][0] 2. Write tokens: pred_for_loss_d[0].argmax(dim=-1)
            
            
            # Quick example for text:
            with open(f"{filename}.txt", "w") as f:
                f.write(f"=== EPOCH {curr_epoch} ===\n")
                f.write(f"Target: {fixed_debug_batch['sequence'][0].cpu().tolist()[:150]}\n")
                f.write(f"Teamwork: {pred_for_loss_d[0].argmax(dim=-1).cpu().tolist()[:150]}\n")
            
            model.train()
            if speculator is not None: speculator.train()

        pbar = tqdm(
            enumerate(dataloaders["train"]),
            total=len(dataloaders["train"]),
            disable=not accelerator.is_main_process,
            dynamic_ncols=True,
        )

        for batch_idx, batch_data_label in pbar:
            try:
                batch_data_label = postprocess_data_dict(
                    batch_data_label, dataloaders["train"].dataset, renderer,
                    generation_prob=args.generation_prob, **view_kwargs,
                )
                # no_sync: DDP hooks remain off, the average does mean_grades
                with accelerator.accumulate(model), (model.no_sync() if _multi else contextlib.nullcontext()):
                    progress = max(0.0, min(curr_iter / max_iters, 1.0))
                    curr_lr = adjust_learning_rate(args, optimizer, progress)

                    for param_group in optimizer.param_groups:
                        if 'lr_scale' in param_group:
                            param_group['lr'] = curr_lr * param_group['lr_scale']

                    optimizer.zero_grad(set_to_none=True)

                    # STEP 1: First forward pass
                    with accelerator.autocast(), (torch.no_grad() if _only else contextlib.nullcontext()):
                        outputs = model(batch_data_label, with_speculator=True)

                    # STEP 2 and 3, branch TREE MeshPadTree calculates loss inside the forward,
                    # on its three heads, then compute_loss_and_acc does not apply. No scheduled
                    # sampling: that rewrites the flat sequence of tokens, which does not exist
                    # here. Log keys remain the same to not break graphs: loss_llama <- loss z,
                    # loss_spec <- loss y.
                    if _tree:
                        ss_triggered = False      # the log prints it anyway
                        loss = outputs["loss"]
                        loss_llama = outputs["loss_z"]
                        loss_spec = outputs["loss_y"]
                        acc = float(outputs["acc"])        # exact integer vertex
                        acc_llama = float(outputs["acc_z"])  # includes stop and end
                        acc_spec = float(outputs["acc"])
                    else:
                        # STEP 2: Scheduled sampling (if any second forward)
                        batch_data_label, ss_triggered = apply_scheduled_sampling(
                            batch_data_label, outputs, speculator, curr_iter, max_iters, args
                        )
                        if ss_triggered:
                            with accelerator.autocast():
                                outputs = model(batch_data_label, with_speculator=True)

                        # STEP 3: Loss and Accuracy calculation
                        loss, loss_llama, loss_spec, acc_llama, acc_spec, acc, logit, preds, label, face_label, pred_for_loss = \
                            compute_loss_and_acc(args, outputs, speculator)

                    if batch_idx < 3 and not _tree:

                        pred_tokens = logit[0].argmax(dim=-1).detach().cpu().tolist()
                        base_tokens = logit[0].argmax(dim=-1).detach().cpu().tolist()
                        spec_y_tokens = preds[0][0].argmax(dim=-1).detach().cpu().tolist()
                        spec_z_tokens = preds[1][0].argmax(dim=-1).detach().cpu().tolist()

                        pred_for_loss_tokens = pred_for_loss[0].argmax(dim=-1).detach().cpu().tolist()
                        import torchvision.transforms as T
                        os.makedirs("debug_training_data", exist_ok=True)
                        img_tensor = batch_data_label["image"][0].cpu()
                        img_pil = T.ToPILImage()(img_tensor)
                        img_pil.save(f"debug_training_data/train_sample_{batch_idx}.jpg")

                        cond_seq = batch_data_label["conditional_sequence"][0].cpu().tolist()
                        target_seq = batch_data_label["sequence"][0].cpu().tolist()

                        with open(f"debug_training_data/train_sample_{batch_idx}.txt", "w") as f:
                            f.write("Experiment complete\n")
                            f.write(f"Past image: debug_training_data/train_sample_{batch_idx}.jpg\n")
                            f.write("===Learn how to grow===\n")
                            f.write(f"Target Summits (label): {target_seq[:150]}\n")
                            f.write("\nModel predictions\n")
                            f.write(f"Expected tokens: {pred_tokens[:150]}\n")
                            f.write("\n=== 1. BASIC PREDITION (LLAMA only) ===\n")
                            f.write(f"{base_tokens[:150]}\n")
                            f.write("\n=== 2. SPECULATOR: Y Suffixes ===\n")
                            f.write(f"{spec_y_tokens[:150]}\n")
                            f.write("\n=== 3. SPECULATOR: Suffixes Z===\n")
                            f.write(f"{spec_z_tokens[:150]}\n")
                            f.write("\n=== 4. TEAMWORK: LLaMA + Speculator ===\n")
                            f.write(f"{pred_for_loss_tokens[:150]}\n")
                            f.write("\n===FACE LABELS (to understand which are X, Y, Z) ===\n")
                            face_label_list = outputs["face_label"][0].cpu().tolist()
                            f.write(f"{face_label_list[:150]}\n")


                    if not math.isfinite(loss.item()):
                        logger.info("Loss is not finite. Terminate training.")
                        exit(-1)

                    accelerator.backward(loss)
                    # before clipping: the norm should be calculated on the mediated gradient,
                    # equal on each GPU, as DDP would
                    if _multi and accelerator.sync_gradients:
                        average_gradients(_parameters_info, accelerator.num_processes)
                    if args.clip_gradient > 0 and accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(speculator.parameters() if _only else model.parameters(), args.clip_gradient)
                    optimizer.step()

                loss_dict["loss"].append(loss.item())
                _epoch_losses.append(loss.item())
                _epoch_accuracy.append(acc)
                loss_dict["loss_llama"].append(loss_llama.item())
                loss_dict["loss_spec"].append(loss_spec.item())
                if getattr(args, "joint_speculator", False):
                    loss_dict["acceptance_yz"].append(
                        getattr(compute_loss_and_acc, "acceptance", 0.0))
                # It's worth 0.0 when --w_continuity is not active, so the key always appears
                # and run remains comparable.
                loss_dict["loss_cont"].append(getattr(compute_loss_and_acc, "last_value_cont", 0.0))
                loss_dict["loss_agg"].append(getattr(compute_loss_and_acc, "last_attachment", 0.0))
                loss_dict["share_agg"].append(getattr(compute_loss_and_acc, "share_agg", 0.0))
                loss_dict["acc"].append(acc)
                loss_dict["acc_llama"].append(acc_llama)
                loss_dict["acc_spec"].append(acc_spec)

                if accelerator.sync_gradients:
                    time_delta.update(time.time() - curr_time)
                    curr_time = time.time()
                    curr_iter += 1

                    if curr_iter % args.log_every == 0:
                        mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
                        eta_seconds = (max_iters - curr_iter) * time_delta.avg
                        eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))
                        avg_loss = np.mean(loss_dict["loss"]) if loss_dict["loss"] else loss.item()
                        avg_acc = np.mean(loss_dict["acc"]) if loss_dict["acc"] else acc

                        pbar.set_description(f"Epoch {curr_epoch}")
                        pbar.set_postfix({
                            'Loss': f"{avg_loss:.4f}",
                            'Acc': f"{avg_acc:.2f}",
                            'GPU': f"{mem_mb:.0f}MB",
                            'ETA': eta_str,
                            'SS': f"{ss_triggered}",
                        })

                        for key, value in loss_dict.items():
                            loss_dict[key] = torch.tensor(value, dtype=torch.float32).mean().item()
                        loss_dict["learning_rate"] = curr_lr
                        accelerator.log(dict(loss_dict), step=curr_iter)
                        loss_dict = defaultdict(list)

                    if accelerator.is_main_process and (curr_iter + 1) % args.eval_every_iteration == 0:
                        save_checkpoint(
                            args.checkpoint_dir, model, optimizer, curr_epoch, args,
                            filename=f"checkpoint_{curr_iter+1}.pth",
                            speculator=speculator,
                        )
                        # Blocking validation: no parallel, the cycle resumes only when it is
                        # finished.
                        validate_during_pause(args, curr_iter + 1, curr_epoch, logger)

                    # --- EVALUATION ---
                    do_eval_flag = (curr_iter + 1) % args.eval_every_iteration == 0
                    do_eval_flag &= (curr_iter + 1) > args.start_eval_after
                    do_eval_flag |= (curr_iter + 1) == max_iters
                    do_eval_flag |= curr_iter == 1000

                    if do_eval_flag:
                        model.eval()
                        if speculator is not None:
                            speculator.eval()

                        total_val_loss = 0.0
                        total_val_acc = 0.0

                        for eval_batch in dataloaders["val"]:
                            eval_batch = postprocess_data_dict(
                                eval_batch, dataloaders["val"].dataset, renderer,
                                generation_prob=args.generation_prob, **view_kwargs,
                            )
                            with torch.no_grad():
                                with accelerator.autocast():
                                    eval_outputs = model(eval_batch, with_speculator=True)

                                # We use the same function as the training
                                if _tree:
                                    batch_loss = eval_outputs["loss"]
                                    batch_acc = float(eval_outputs["acc"])
                                else:
                                    batch_loss, _, _, _, _, batch_acc, _, _, _, _, _ = \
                                        compute_loss_and_acc(args, eval_outputs, speculator)

                                total_val_loss += batch_loss.item()
                                total_val_acc += batch_acc

                        eval_loss_dict = {
                            "eval_loss": total_val_loss / len(dataloaders["val"]),
                            "eval_acc": total_val_acc / len(dataloaders["val"]),
                        }

                        if accelerator.is_main_process:
                            print(f"Evaluation End, Begin Log! {eval_loss_dict}", flush=True)
                            accelerator.log(eval_loss_dict, step=curr_iter + 1)

                        print("Resume Training!")
                        model.train()
                        if speculator is not None:
                            speculator.train()

            except RuntimeError as e:
                if "CUDA error" in str(e):
                    print(f"Severe batch CUDA error {batch_idx}- Jumped.")
                    continue
                else:
                    raise e

        # EARLY REST: average of the time, not single batch A lucky batch is not memorizing. The
        # final checkpoint is written anyway, because save_checkpoint stays out of the loop.
        _sa = float(getattr(args, "stop_acc", 0.0) or 0.0)
        if _sa > 0 and _epoch_accuracy:
            _ma = sum(_epoch_accuracy) / len(_epoch_accuracy)
            if _ma > _sa:
                msg = f"[stop_acc] epoch {curr_epoch}: acc average {_ma:.5f} > {_sa}- I'm stopping."
                logger.info(msg); print(msg, flush=True)
                break
        _sl = float(getattr(args, "stop_loss", 0.0) or 0.0)
        if _sl > 0 and _epoch_losses:
            _average = sum(_epoch_losses) / len(_epoch_losses)
            if _average < _sl:
                logger.info(f"[stop_loss] epoch {curr_epoch}: loss average {_average:.5f} < {_sl}- I'm stopping.")
                print(f"[stop_loss] epoch {curr_epoch}: loss average {_average:.5f} < {_sl}- I'm stopping.", flush=True)
                break

    # Only the main process: with more GPUs all processes wrote the same files at the same time.
    # The weights are identical on each GPU.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_checkpoint(
            args.checkpoint_dir, model, optimizer, curr_epoch, args,
            filename=f"checkpoint_{curr_iter+1}.pth",
            speculator=speculator,
        )
    accelerator.end_training()
