# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

"""Dataset utilities for loading and tokenizing OBJ meshes from a folder.

This module provides a Dataset class that loads .obj files from a directory,
sorts and tokenizes faces into the meshpad token format, and exposes helpers
to convert batched tensors back into trimesh objects.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import torch
import trimesh
from tqdm import tqdm

from meshpad.utils.data_utils import normalize_vertices, scale_vertices


class Dataset:
    """Dataset loader for OBJ meshes in a folder.

    Responsibilities
    - Load all .obj files under ``args.data_root``.
    - Sort and filter faces/vertices according to meshpad heuristics.
    - Tokenize meshes into the meshpad token/id sequences used by the model.

    Parameters
    - args: argument namespace expected to provide at least the following
        attributes: ``data_root``, ``n_max_triangles``, ``n_discrete_size``,
        ``no_aug``, ``n_min_triangles``, ``max_seq_ratio``.
    - split_set: optional name for the dataset split (e.g. "train").
    """

    def __init__(self, args, split_set="train"):
        super().__init__()

        self.split = split_set
        self.pad_id = -1
        self.n_max_triangles = args.n_max_triangles
        self.data_root = Path(args.data_root)
        self.num_tokens = args.n_discrete_size
        self.augment = not args.no_aug
        self.max_triangles = args.n_max_triangles
        self.min_triangles = args.n_min_triangles
        self.max_seq_ratio = args.max_seq_ratio

        # load data
        vertices = []
        faces = []
        names = []
        for obj_file in self.data_root.glob("*.obj"):
            mesh = trimesh.load(obj_file, force="mesh")
            vertices.append(mesh.vertices)
            faces.append(mesh.faces)
            names.append(obj_file.stem)
        print(f"Loaded {len(vertices)} meshes for {split_set}")

        # sort faces
        for i in tqdm(range(len(vertices)), desc="Sorting faces"):
            normalized_verts = normalize_vertices(vertices[i])
            vertices[i], faces[i] = self.sort_vertices_and_faces(
                normalized_verts, faces[i]
            )

        to_keep = [i for i, face in enumerate(faces) if face is not None]
        vertices = [vertices[i] for i in to_keep]
        faces = [faces[i] for i in to_keep]
        names = [names[i] for i in to_keep]
        print(f"Filtered to {len(vertices)} meshes for face_len")

        # tokenize
        to_keep = []
        for i in tqdm(range(len(vertices)), desc="Tokenizing"):
            sequence, id_sequence = self.tokenize(
                trimesh.Trimesh(vertices=vertices[i], faces=faces[i]), check_ratio=True
            )
            if sequence is not None:
                to_keep.append(i)

        vertices = [vertices[i] for i in to_keep]
        faces = [faces[i] for i in to_keep]
        names = [names[i] for i in to_keep]
        print(f"Filtered to {len(vertices)} meshes for tokenization ratio")

        # store data
        self.vertices = vertices
        self.faces = faces
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        """Return a single example dictionary for index ``idx``.

        The returned dict contains the following keys:
        - "shape_idx": int index
        - "name": original file stem
        - "vertices": padded vertex array (n_max_triangles*3 x 3)
        - "faces": padded faces array (n_max_triangles x 3)
        - "sequence": padded token sequence (n_max_triangles*9)
        - "id_sequence": padded token id sequence (n_max_triangles*9)

        The method will optionally apply augmentation (if enabled) and will
        convert the mesh into token sequences via ``tokenize``.
        """

        # get mesh data
        vertices = self.vertices[idx].copy()
        faces = self.faces[idx].copy()
        name = self.names[idx]

        # augment
        if self.augment:
            vertices, faces = self.augment_func(vertices, faces)
            vertices = normalize_vertices(vertices)

        dis_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        sequence, id_sequence = self.tokenize(dis_mesh)

        # pad sequence
        pad_vertices = np.ones((self.n_max_triangles * 3, 3)) * self.pad_id
        pad_faces = np.ones((self.n_max_triangles, 3)).astype(np.int64) * self.pad_id
        pad_sequence = np.ones(self.n_max_triangles * 9).astype(np.int64) * self.pad_id
        pad_id_sequence = (
            np.ones(self.n_max_triangles * 9).astype(np.int64) * self.pad_id
        )
        pad_vertices[: len(vertices)] = vertices
        pad_faces[: len(faces)] = faces
        pad_sequence[: len(sequence)] = sequence
        pad_id_sequence[: len(id_sequence)] = id_sequence

        # build data dict
        data_dict = {
            "shape_idx": np.asarray(idx).astype(np.int64),  # 1
            "name": name,  # str
            "vertices": pad_vertices,  # nv x 3
            "faces": pad_faces,  # nf x 3
            "sequence": pad_sequence,  # n_max_triangles * 9
            "id_sequence": pad_id_sequence,  # n_max_triangles * 9
        }
        return data_dict

    # adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py
    # added check_ratio parameter
    def tokenize(self, mesh, check_ratio=False):
        """Convert a trimesh.Trimesh into a flat token sequence.

        This implementation is adapted from
        ``third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py``. The
        adaptation adds an optional ``check_ratio`` parameter which, when
        True, causes this function to return ``(None, None)`` for meshes whose
        tokenized length exceeds ``self.max_seq_ratio`` of a naive length
        estimate. The original comment in the source file is preserved above.

        Parameters
        - mesh: ``trimesh.Trimesh`` instance
        - check_ratio (bool): if True, check the token length ratio and
            possibly filter out long sequences (used during dataset construction).

        Returns
        - (final_sequence, id_sequence): two lists of ints representing the
            token values and token id categories. If filtered by check_ratio,
            returns (None, None).
        """

        naive_v_length = mesh.faces.shape[0] * 9

        graph = mesh.vertex_adjacency_graph

        unvisited_faces = mesh.faces.copy()
        dis_vertices = np.asarray((mesh.vertices.copy() + 0.5) * self.num_tokens)

        sequence = []
        while unvisited_faces.shape[0] > 0:
            # find the face with the smallest index
            if len(sequence) == 0 or sequence[-1] == -1:
                cur_face = unvisited_faces[0]
                unvisited_faces = unvisited_faces[1:]
                sequence.extend(cur_face.tolist())
            else:
                cur_cache = sequence[-2:]
                commons = sorted(
                    list(nx.common_neighbors(graph, cur_cache[0], cur_cache[1]))
                )
                next_token = None
                for common in commons:
                    common_face = sorted(np.array(cur_cache + [common]))
                    # find index of common face
                    equals = np.where((unvisited_faces == common_face).all(axis=1))[0]
                    assert len(equals) == 1 or len(equals) == 0
                    if len(equals) == 1:
                        next_token = common
                        next_face_index = equals[0]
                        break
                if next_token is not None:
                    unvisited_faces = np.delete(
                        unvisited_faces, next_face_index, axis=0
                    )
                    sequence.append(int(next_token))
                else:
                    sequence.append(-1)  # split token

        final_sequence = []
        id_sequence = []
        split_flag = 3
        for token_id in sequence:
            if token_id == -1:
                final_sequence.append(self.num_tokens)  # split token
                id_sequence.append(3)
                split_flag = 3
            else:
                final_sequence.extend(dis_vertices[token_id].tolist())
                if split_flag == 0:
                    id_sequence.extend([7, 8, 9])  # xyz for following triangle
                else:
                    split_flag -= 1
                    id_sequence.extend([4, 5, 6])  # xyz for starting triangle

        assert len(final_sequence) == len(id_sequence)
        cur_ratio = len(final_sequence) / naive_v_length
        if check_ratio and cur_ratio >= self.max_seq_ratio:
            # print(f"token sequence too long: {cur_ratio}")
            return None, None
        else:
            return final_sequence, id_sequence

    # same as third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py
    def sort_vertices_and_faces(self, vertices_, faces_):
        """Sort and quantize vertices/faces prior to tokenization.

        This function follows the implementation from
        ``third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py`` and
        applies quantization, vertex merging, face filtering, and a
        deterministic ordering of faces. It returns either ``(vertices, faces)``
        or ``(None, None)`` if the mesh does not meet minimum triangle
        thresholds after cleanup.

        Parameters
        - vertices_: ndarray of vertex coordinates in [-0.5, 0.5]
        - faces_: list or ndarray of faces (triangles)

        Returns
        - (vertices, faces) or (None, None)
        """
        assert (vertices_ <= 0.5).all() and (vertices_ >= -0.5).all()  # [-0.5, 0.5]
        vertices = (vertices_ + 0.5) * self.num_tokens  # [0, num_tokens]
        vertices -= 0.5  # for evenly distributed, [-0.5, num_tokens -0.5] will be round to 0 or num_tokens (-1)
        vertices_quantized_ = np.clip(vertices.round(), 0, self.num_tokens - 1).astype(
            int
        )  # [0, num_tokens -1]
        origin_face_num = len(faces_)

        cur_mesh = trimesh.Trimesh(vertices=vertices_quantized_, faces=faces_)

        cur_mesh.merge_vertices()
        cur_mesh.update_faces(cur_mesh.nondegenerate_faces())
        cur_mesh.update_faces(cur_mesh.unique_faces())
        cur_mesh.remove_unreferenced_vertices()

        if (
            len(cur_mesh.faces) < self.min_triangles / 3 * 2
            or len(cur_mesh.faces) < origin_face_num * 0.2
        ):
            return None, None

        sort_inds = np.lexsort(cur_mesh.vertices.T)
        vertices = cur_mesh.vertices[sort_inds]
        faces = [np.argsort(sort_inds)[f] for f in cur_mesh.faces]

        faces = [sorted(sub_arr) for sub_arr in faces]

        def sort_faces(face):
            return face[0], face[1], face[2]

        faces = sorted(faces, key=sort_faces)

        vertices = (
            vertices / self.num_tokens - 0.5
        )  # [0, num_tokens -1] to [-0.5, 0.5)  for computing

        return vertices, faces

    def augment_func(self, vertices, faces):
        """Apply augmentation transforms to vertices/faces.

        Currently this forwards to ``meshpad.utils.data_utils.scale_vertices``.
        Returns augmented (vertices, faces).
        """
        vertices = scale_vertices(vertices)
        return vertices, faces

    def get_mesh(self, vertices, faces):
        """Build a trimesh.Trimesh from padded vertex/face arrays."""
        vertices_padding = vertices[:, 0] == self.pad_id
        vertices = vertices[~vertices_padding]
        faces_padding = faces[:, 0] == self.pad_id
        faces = faces[~faces_padding]
        if isinstance(vertices, torch.Tensor):
            vertices = vertices.cpu().numpy()
            faces = faces.cpu().numpy()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        return mesh

    def get_meshes(self, data_dict):
        """Convert a batch-style data_dict into a list of trimesh objects.

        Expects ``data_dict`` to contain keys "vertices" and "faces" where the
        first dimension indexes batch elements. Returns a list of trimesh
        objects, one per batch element.
        """
        meshes = []
        for i in range(data_dict["vertices"].shape[0]):
            vertices = data_dict["vertices"][i]
            faces = data_dict["faces"][i]
            mesh = self.get_mesh(vertices, faces)
            meshes.append(mesh)
        return meshes
