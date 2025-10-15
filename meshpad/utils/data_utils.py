# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import numpy as np


def normalize_vertices(vertices, method="unit_cube"):
    """normalize vertices"""
    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])  # type: ignore
    centroid = (bounds[0] + bounds[1]) / 2

    vertices = vertices - centroid
    if method == "unit_cube":
        longest_side = (bounds[1] - bounds[0]).max()
        vertices = vertices / (longest_side + 1e-6)
    elif method == "unit_sphere":
        diagonal = np.linalg.norm(bounds[1] - bounds[0])
        vertices = (vertices - centroid) / (diagonal + 1e-6)
    return vertices


def scale_vertices(vertices, x_lims=(0.9, 1.1), y_lims=(0.9, 1.1), z_lims=(0.9, 1.1)):
    # scale x, y, z
    x = np.random.uniform(low=x_lims[0], high=x_lims[1], size=(1,))
    y = np.random.uniform(low=y_lims[0], high=y_lims[1], size=(1,))
    z = np.random.uniform(low=z_lims[0], high=z_lims[1], size=(1,))
    vertices = np.stack(
        [vertices[:, 0] * x, vertices[:, 1] * y, vertices[:, 2] * z], axis=-1
    )
    return vertices


def input_view_reader(txt_path):
    """read input view txt"""
    with open(txt_path, "r") as f:
        lines = f.readlines()
    mesh_name = lines[0].strip()
    location = np.array([float(x) for x in lines[1].strip().split(" ")])
    crop_dir, crop_method, crop_center, crop_width = lines[2].strip().split(" ")
    crop_dir = int(crop_dir)
    crop_center = float(crop_center)
    crop_width = float(crop_width)
    return {
        "mesh_name": mesh_name,
        "location": location,
        "crop_dir": crop_dir,
        "crop_center": crop_center,
        "crop_width": crop_width,
        "crop_method": crop_method,
    }
