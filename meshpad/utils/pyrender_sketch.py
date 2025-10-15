# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import types

import numpy as np
import pyrender
import trimesh
from OpenGL.GL import *
from pyrender.constants import ProgramFlags, RenderFlags
from skimage import feature
from skimage.color import rgb2gray


def _forward_pass(self, scene, flags, seg_node_map=None):
    # Set up viewport for render
    self._configure_forward_pass_viewport(flags)

    # Clear it
    if bool(flags & RenderFlags.SEG):
        glClearColor(0.0, 0.0, 0.0, 1.0)
        if seg_node_map is None:
            seg_node_map = {}
    else:
        glClearColor(*scene.bg_color)

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    if not bool(flags & RenderFlags.SEG):
        glDisable(GL_MULTISAMPLE)
    else:
        glDisable(GL_MULTISAMPLE)

    # Set up camera matrices
    V, P = self._get_camera_matrices(scene)

    program = None
    # Now, render each object in sorted order
    for node in self._sorted_mesh_nodes(scene):
        mesh = node.mesh

        # Skip the mesh if it's not visible
        if not mesh.is_visible:
            continue

        # If SEG, set color
        if bool(flags & RenderFlags.SEG):
            if node not in seg_node_map:
                continue
            color = seg_node_map[node]
            if not isinstance(color, (list, tuple, np.ndarray)):
                color = np.repeat(color, 3)
            else:
                color = np.asanyarray(color)
            color = color / 255.0

        for primitive in mesh.primitives:

            # First, get and bind the appropriate program
            program = self._get_primitive_program(
                primitive, flags, ProgramFlags.USE_MATERIAL
            )
            program._bind()

            # Set the camera uniforms
            program.set_uniform("V", V)
            program.set_uniform("P", P)
            program.set_uniform(
                "cam_pos", scene.get_pose(scene.main_camera_node)[:3, 3]
            )
            if bool(flags & RenderFlags.SEG):
                program.set_uniform("color", color)

            # Next, bind the lighting
            if not (
                flags & RenderFlags.DEPTH_ONLY
                or flags & RenderFlags.FLAT
                or flags & RenderFlags.SEG
            ):
                self._bind_lighting(scene, program, node, flags)

            # Finally, bind and draw the primitive
            self._bind_and_draw_primitive(
                primitive=primitive,
                pose=scene.get_pose(node),
                program=program,
                flags=flags,
            )
            self._reset_active_textures()

    # Unbind the shader and flush the output
    if program is not None:
        program._unbind()
    glFlush()

    # If doing offscreen render, copy result from framebuffer and return
    if flags & RenderFlags.OFFSCREEN:
        return self._read_main_framebuffer(scene, flags)
    else:
        return


def get_camera_pose(camera_location, poi, up=np.array([0, 1, 0])):
    # 计算方向向量
    forward = poi - camera_location
    forward = forward / np.linalg.norm(forward)

    # 计算右向量
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)

    # 重新计算上向量
    up = np.cross(right, forward)

    # 构建视图矩阵
    view_matrix = np.eye(4)
    view_matrix[:3, :3] = np.vstack([right, up, -forward]).T
    view_matrix[:3, 3] = camera_location

    return view_matrix


def render_depth_and_normals(
    mesh: trimesh.Trimesh, renderer, location, up_vec=np.array([0, 1, 0])
):
    poi = [0, 0, 0]
    fov = np.pi / 4.8
    vertices = mesh.vertices

    scene = pyrender.Scene()
    mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    scene.add(mesh)

    camera = pyrender.PerspectiveCamera(yfov=fov)

    cam_pose = get_camera_pose(location, poi, up=up_vec)

    scene.add(camera, pose=cam_pose)

    normal, depth = renderer.render(
        scene,
        flags=pyrender.RenderFlags.ALL_SOLID | pyrender.RenderFlags.SKIP_CULL_FACES,
    )

    normal = normal.astype(np.float32) / 255 * 2 - 1
    inward_mask = normal[:, :, 2] < 0
    normal[inward_mask] = -normal[inward_mask]
    normal = (normal + 1) / 2

    depth_edges = feature.canny(depth)
    normal_edges = feature.canny(rgb2gray(normal))

    normal_edges[1, 1:-1] = 0
    normal_edges[1:-1, 1] = 0
    normal_edges[1:-1, -2] = 0
    normal_edges[-2, 1:-1] = 0

    edges = depth_edges | normal_edges

    h, w = depth.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    fx = fy = 0.5 * w / np.tan(0.5 * fov)
    cx = 0.5 * w
    cy = 0.5 * h
    x = (xx - cx) * depth / fx
    y = (yy - cy) * depth / fy
    z = depth

    points_camera = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    cam2world_matrix = cam_pose * np.array([1, -1, -1, 1])
    points_camera_homogeneous = np.concatenate(
        [points_camera, np.ones((points_camera.shape[0], 1))], axis=-1
    )
    points_world_homogeneous = (cam2world_matrix @ points_camera_homogeneous.T).T
    points_world = points_world_homogeneous[:, :3].reshape(h, w, 3)

    camera_node = list(scene.get_nodes(obj=camera))[0]
    scene.remove_node(camera_node)

    return depth, normal, points_world, edges


def angle2location(z_angle, xy_angle):
    cam_distance = np.sqrt(2.5)
    cam_z = cam_distance * np.sin(z_angle)
    cam_xy = cam_distance * np.cos(z_angle)
    cam_x = -cam_xy * np.sin(xy_angle)
    cam_y = cam_xy * np.cos(xy_angle)
    return np.array([cam_y, cam_z, cam_x])


def get_random_location():
    z_angle = np.random.uniform(0, np.pi / 3)
    xy_angle = np.random.uniform(0, np.pi)
    return angle2location(z_angle, xy_angle)


def get_edge_pcd(
    mesh, renderer, location=None, up_vec=np.array([0, 1, 0]), normalize=True
):
    if normalize:
        vertices = mesh.vertices
        bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        centroid = (bounds[0] + bounds[1]) / 2
        diagonal = np.linalg.norm(bounds[1] - bounds[0])
        vertices = (vertices - centroid) / diagonal
        mesh.vertices = vertices

    if location is None:
        # z_angle = np.random.uniform(0, np.pi / 3)
        # xy_angle = np.random.uniform(0, np.pi)
        z_angle = 0.45967938
        xy_angle = np.pi / 4
        location = angle2location(z_angle, xy_angle)

    depth, normal, points_world, edges = render_depth_and_normals(
        mesh, renderer, location, up_vec=up_vec
    )

    depth_mask = depth > 1e-3
    # points_world = points_world * diagonal + centroid # no need since the mesh vertices is also updated, so the points_world is in the same scale as the scaled mesh

    output_dict = {
        "edges": edges,
        "points_world": points_world,
        "depth_mask": depth_mask,
        "depth": depth,
    }

    return output_dict


def init_renderer():
    renderer = pyrender.OffscreenRenderer(viewport_width=224, viewport_height=224)
    renderer._renderer._program_cache = pyrender.shader_program.ShaderProgramCache(
        shader_dir="shaders"
    )
    renderer._renderer._forward_pass = types.MethodType(
        _forward_pass, renderer._renderer
    )
    return renderer
