# Copyright (c) 2025 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.

import os
import argparse
import cv2
import networkx as nx
import numpy as np
import torch
import trimesh
from accelerate import Accelerator
from PIL import Image
import time
import csv
from datetime import datetime
import traceback

from meshpad.utils.auto_load_model import (
    load_add_model,
    load_speculator,
)
from meshpad.utils.pyrender_sketch import init_renderer
from meshpad.utils.data_utils import normalize_vertices
from transformers import LogitsProcessor, LogitsProcessorList


class StripConstrainedLogitsProcessor(LogitsProcessor):
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # Analyze each sequence in the batch
        for b in range(input_ids.shape[0]):
            seq = input_ids[b].tolist()
            
            # 1. We only extract valid tokens (coordinates) of the current strip. Let's go
            # backwards until we find a special token (e.g. padding or stop). Let's assume the
            # valid coordinates go from token 3 to 127.
            coords = []
            for token in reversed(seq):
                if 3 <= token < 131:
                    coords.append(token)
                else:
                    break
            coords.reverse() # Let's put it back in the correct order
            
            # If we are going to predict the Z coordinate (we already have X and Y of the new
            # summit)
            if len(coords) >= 5 and len(coords) % 3 == 2:
                x_curr, y_curr = coords[-2], coords[-1]
                
                # Previous Summit Coordinates (V_{n-1})
                x_prev1, y_prev1, z_prev1 = coords[-5], coords[-4], coords[-3]
                
                # If X and Y are equal to the previous vertex, we WANT to use the same Z
                if x_curr == x_prev1 and y_curr == y_prev1:
                    scores[b, z_prev1] = -float('inf') 
                    
                # We also check the vertex before (V_{n-2}) to avoid degenerated triangles
                if len(coords) >= 8:
                    x_prev2, y_prev2, z_prev2 = coords[-8], coords[-7], coords[-6]
                    if x_curr == x_prev2 and y_curr == y_prev2:
                        scores[b, z_prev2] = -float('inf')


        return scores

class BlockEarlyEOSLogitsProcessor(LogitsProcessor):
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # If we have generated less than 100 tokens, we ban token 1 (EOS)
        if input_ids.shape[1] < 100:
            scores[:, 1] = -float("Inf")
        return scores
# Global configuration
class GVar:
    mesh = None
    data_dict = None
    break_trigger = {"value": False, "callback": None}
    coor_loop_check = 0

    @classmethod
    def reset(cls):
        cls.mesh = None
        cls.data_dict = None
        cls.break_trigger["value"] = False
        cls.coor_loop_check = 0

def rotate_gen2gt(mesh):
    vertices = mesh.vertices
    vertices = vertices[:, [2, 0, 1]]
    mesh.vertices = vertices
    return mesh

def get_mesh_from_output_verts_previous(outputs):
    recon_mesh = outputs
    valid_mask = torch.all(~torch.isnan(recon_mesh.reshape((-1, 9))), dim=1)
    recon_mesh = recon_mesh[valid_mask]
    vertices = recon_mesh.reshape(-1, 3).cpu()
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    scene_mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, force="mesh")
    scene_mesh.merge_vertices()
    scene_mesh.update_faces(scene_mesh.nondegenerate_faces())
    scene_mesh.remove_unreferenced_vertices()
    scene_mesh.fix_normals()
    return rotate_gen2gt(scene_mesh)

def get_mesh_from_output_verts(outputs):
    try:
        recon_mesh = outputs
        
        # DEBUG: Let's see what he spit out the model before he fails
        print(f"DEBUG: Shape of recon_mesh: {recon_mesh.shape}")
        print(f"DEBUG: Last item [-1, -1, -1]: {recon_mesh[-1, -1, -1]}")
        
            
        valid_mask = torch.all(~torch.isnan(recon_mesh.reshape((-1, 9))), dim=1)
        recon_mesh = recon_mesh[valid_mask]
        
        if len(recon_mesh) == 0:
            print("[-] Error: No valid face generated (valid_mask Empty).")
            return None

        vertices = recon_mesh.reshape(-1, 3).cpu()
        triangles = np.arange(len(vertices)).reshape(-1, 3)
        
        scene_mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, force="mesh")
        scene_mesh.merge_vertices()
        scene_mesh.update_faces(scene_mesh.nondegenerate_faces())
        scene_mesh.remove_unreferenced_vertices()
        scene_mesh.fix_normals()
        
        return rotate_gen2gt(scene_mesh)
        
    except Exception as e:

        print("Crash, I'm here. GET_MESH_FROM_OUTPUT_VERTS !!!")
        print("CLA: e: {}".format(e))
        traceback.print_exc() # This gives you the full stack trace
        return None

def resize4inference(image):
    return image.resize((224, 224), Image.NEAREST)

def place_on_white_background(img):
    img = img.convert("RGBA")
    white_background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(white_background, img).convert("RGB")

def pil_to_tensor(image):
    image_np = np.array(image)[..., :3]
    return torch.tensor(image_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0


# TOKENIZATION FUNCTIONS EXTRACTED FROM DATASET
def sort_vertices_and_faces(vertices_, faces_, num_tokens=128, min_triangles=10):
    assert (vertices_ <= 0.5).all() and (vertices_ >= -0.5).all()
    vertices = (vertices_ + 0.5) * num_tokens
    vertices -= 0.5
    vertices_quantized_ = np.clip(vertices.round(), 0, num_tokens - 1).astype(int)
    origin_face_num = len(faces_)

    cur_mesh = trimesh.Trimesh(vertices=vertices_quantized_, faces=faces_)
    cur_mesh.merge_vertices()
    cur_mesh.update_faces(cur_mesh.nondegenerate_faces())
    cur_mesh.update_faces(cur_mesh.unique_faces())
    cur_mesh.remove_unreferenced_vertices()

    if len(cur_mesh.faces) < min_triangles / 3 * 2 or len(cur_mesh.faces) < origin_face_num * 0.2:
        return None, None

    sort_inds = np.lexsort(cur_mesh.vertices.T)
    vertices = cur_mesh.vertices[sort_inds]
    faces = [np.argsort(sort_inds)[f] for f in cur_mesh.faces]
    faces = [sorted(sub_arr) for sub_arr in faces]

    def sort_faces(face):
        return face[0], face[1], face[2]

    faces = sorted(faces, key=sort_faces)
    vertices = (vertices / num_tokens - 0.5)
    return vertices, faces

def tokenize(mesh, num_tokens=128):
    graph = mesh.vertex_adjacency_graph
    unvisited_faces = mesh.faces.copy()
    dis_vertices = np.asarray((mesh.vertices.copy() + 0.5) * num_tokens)

    sequence = []
    while unvisited_faces.shape[0] > 0:
        if len(sequence) == 0 or sequence[-1] == -1:
            cur_face = unvisited_faces[0]
            unvisited_faces = unvisited_faces[1:]
            sequence.extend(cur_face.tolist())
        else:
            cur_cache = sequence[-2:]
            commons = sorted(list(nx.common_neighbors(graph, cur_cache[0], cur_cache[1])))
            next_token = None
            for common in commons:
                common_face = sorted(np.array(cur_cache + [common]))
                equals = np.where((unvisited_faces == common_face).all(axis=1))[0]
                if len(equals) == 1:
                    next_token = common
                    next_face_index = equals[0]
                    break
            if next_token is not None:
                unvisited_faces = np.delete(unvisited_faces, next_face_index, axis=0)
                sequence.append(int(next_token))
            else:
                sequence.append(-1)

    final_sequence = []
    id_sequence = []
    split_flag = 3
    for token_id in sequence:
        if token_id == -1:
            final_sequence.append(num_tokens)
            id_sequence.append(3)
            split_flag = 3
        else:
            final_sequence.extend(dis_vertices[token_id].tolist())
            if split_flag == 0:
                id_sequence.extend([7, 8, 9])
            else:
                split_flag -= 1
                id_sequence.extend([4, 5, 6])
    return final_sequence, id_sequence

def load_condition_mesh(mesh_path):
    print(f"[*] Token extraction from input mesh: {mesh_path}")
    mesh = trimesh.load(mesh_path, force="mesh")
    
    # Normalization as in the dataloader
    mesh.vertices = normalize_vertices(mesh.vertices)
    
    # Reordering and Cleaning
    v_sorted, f_sorted = sort_vertices_and_faces(mesh.vertices, mesh.faces)
    if v_sorted is None:
        raise ValueError("The input mesh is too small or corrupt to be tokenized.")
        
    sorted_mesh = trimesh.Trimesh(vertices=v_sorted, faces=f_sorted)
    
    # Token extraction
    seq, id_seq = tokenize(sorted_mesh)
    print(f"[+] Token successfully extracted: {len(seq)} token.")
    return [seq], [id_seq]

# =========================================================================


def run_generation(completion_model, completion_speculator, accelerator, image_path, output_path):# mesh_cond_path, output_path):
    
    # 1. Uploading and Image Preparation
    img = Image.open(image_path)
    

    #width, height = img_inference.size

    
    img = place_on_white_background(img)
    
    img_inference = resize4inference(img)
    img_np = np.array(img_inference)
    img_blurred = cv2.GaussianBlur(img_np, (9, 9), 0)
    edges = cv2.Canny(img_blurred, 100, 200)
    edges_3ch = np.stack([~edges, ~edges, ~edges], axis=-1)

    h, w = edges.shape
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 255

    canvas[edges > 0] = [255, 0, 0]

    canny_sketch = Image.fromarray(canvas)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    output_img_path = output_path.replace(".obj", ".jpg")
    canny_sketch.save(output_img_path)
    
    
    sketch_tensor = pil_to_tensor(canny_sketch).cuda()
    print("CLA: sketch tensor min: {}".format(torch.min(sketch_tensor)))

    cond_sequence, conditional_face_ids = [[0]],[[0]] 
    data_dict = {
        "image": sketch_tensor.cuda(),
        "conditional_sequence": torch.tensor(cond_sequence, dtype=torch.long).cuda(),
        #"conditional_face_ids": torch.tensor(conditional_face_ids, dtype=torch.long).cuda(),
        "conditional_id_sequence": torch.tensor(conditional_face_ids, dtype=torch.long).cuda(),
    }
    
    # Prepare CSV file name for logs
    csv_path = output_path.replace(".obj", ".csv")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # 4. Inference
    print(f"[*] Processing: {image_path}")
    start_time = time.time()

    custom_processors = LogitsProcessorList([BlockEarlyEOSLogitsProcessor()])
    
    generation_args = {
        "num_beams": 1,
        "do_sample": True,
        "top_k": 50,          # Before it was 5
        "top_p": 0.95,        # It was 0.9 before.
        "temperature": 1.2,   # It was 0.8 before.
        #"max_new_tokens": 1024,
        "eos_token_id":1, 
        #"suppress_tokens": [2],
        #"repetition_penalty": 2.0,
        #"no_repeat_ngram_size": 3,
        "logits_processor":custom_processors,
    }
    

    with accelerator.autocast():
        with torch.no_grad():
            gen_output = completion_model.generate(
                data_dict,
                speculator= completion_speculator,
                
                **generation_args,
            )

            print("==================================\n")
            print("Triangles:\n", [t for t in gen_output[0, :].cpu().tolist() if not np.isnan(t).all()])
            print("="*40 + "\n")
            # THE END OF DEBUG GENERATION
            gen_mesh = get_mesh_from_output_verts(gen_output[0])


    inf_time = time.time() - start_time

    # 5. Save Mesh and Scripture CSV
    if gen_mesh is not None:
        gen_mesh.export(output_path)
        
        # Writing log CSV (as required)
        with open(csv_path, "w", newline='') as csvfile:
            fieldnames = ["Image", "Inference Time", "CD", "LPIPL", "CLIP", "FID"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                "Image": os.path.basename(image_path),
                "Inference Time": f"{inf_time:.4f}s",
                "CD": "N/A", "LPIPL": "N/A", "CLIP": "N/A", "FID": "N/A" # Metrics that can be calculated separately
            })
            
        print(f"[+] Success! Saved to {output_path}")
        print(f"[+] Log saved to {csv_path} (Time: {inf_time:.2f}s)")
    else:
        print("[-] Generation failed.")

if __name__ == "__main__":
    print("• Starting the inference script...")
    parser = argparse.ArgumentParser(description="MeshPad Offline Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default="demo/outputs/output.obj", help="Path to output .obj file")
    parser.add_argument("--weights", type=str, default="output/train_29_15-08-38/addition.pth", help="Model weights")
    parser.add_argument("--spec_weights", type=str, default="output/train_29_15-08-38/speculator.pth", help="Speculator weights")
    args = parser.parse_args()

    init_renderer()
    accelerator = Accelerator(mixed_precision="fp16")

    print("[*] Loading models...")
    completion_model = load_add_model(args.weights)
    completion_speculator = load_speculator(args.spec_weights)
    completion_speculator = completion_speculator.to(accelerator.device)
    completion_model.eval()
    completion_speculator.eval()

    for model in [completion_model, completion_speculator]:
        for name, param in model.named_parameters():
            param.data = param.data.float() if "layer_norm" in name or "bias" in name else param.data.to(torch.float16)
        model.to(accelerator.device)
        model = accelerator.prepare(model)

    run_generation(completion_model, completion_speculator, accelerator, args.image, args.output)