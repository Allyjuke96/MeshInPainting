# Copyright (c) 2026
# Script for the calculation of 3D and 2D measurement metrics (Paper/Search)

import os
import csv
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
import argparse
from PIL import Image

# Force rendering on a server without screen (Headless)
os.environ["PYOPENGL_PLATFORM"] = "egl" 
import pyrender

# Library for Visual Mettrics
import lpips
from transformers import CLIPProcessor, CLIPModel
from torchmetrics.image.fid import FrechetInceptionDistance
import torchvision.transforms as transforms

# MODELLY INITIATION (One-time loading)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Initializing valuation models on: {device}")

# 1. LPIPS Model
lpips_model = lpips.LPIPS(net='vgg').to(device)
lpips_model.eval()

# 2. CLIP Model
clip_model_id = "openai/clip-vit-base-patch32"
clip_processor = CLIPProcessor.from_pretrained(clip_model_id)
clip_model = CLIPModel.from_pretrained(clip_model_id).to(device)
clip_model.eval()

# 3. FID Model (Requires normalized 299x299 images)
fid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

# Utility to convert GDP to LPIPS tensor [-1, 1]
transform_lpips = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Utility to convert GDP into a tensor for FID [0, 1] or [0, 255] bytes
transform_fid = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.PILToTensor() # Returns uint8 that torchmetrics uses with normalize=True
])

# ==========================================
# RENDERING 3D -> 2D
# ==========================================

def render_mesh_to_image(mesh_path):
    """
    Upload a 3D mesh and take a 2D photo (render) using Pyrender.
    Return a GDP Image object.
    """
    try:
        mesh = trimesh.load(mesh_path, force="mesh")
        if len(mesh.faces) == 0:
            return Image.new('RGB', (224, 224), color=(0, 0, 0)) # Collapse Mesh = Black

        # Normalize the mesh in the center and scale to 1.0 for consistent shots
        vertices = mesh.vertices - mesh.bounding_box.centroid
        vertices *= 1.0 / np.max(mesh.bounding_box.extents)
        mesh.vertices = vertices

        pyrender_mesh = pyrender.Mesh.from_trimesh(mesh)
        scene = pyrender.Scene(bg_color=[255, 255, 255, 0])
        scene.add(pyrender_mesh)

        # Configure a base camera (lightly raised front view)
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        camera_pose = np.array(
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 1.5], # Room distance
            [0, 0, 0, 1]
        )
        scene.add(camera, pose=camera_pose)

        # Directional light
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
        scene.add(light, pose=camera_pose)

        # Rendering Offscreen
        r = pyrender.OffscreenRenderer(224, 224)
        color, _ = r.render(scene)
        r.delete()
        
        return Image.fromarray(color)
    except Exception as e:
        print(f"[-] Error rendering {mesh_path}: {e}")
        return Image.new('RGB', (224, 224), color=(0, 0, 0))

# GEOMETRIC MECHANISMS (3D)

def compute_chamfer_distance(mesh_gen_path, mesh_gt_path, num_samples=10000):
    try:
        mesh_gen = trimesh.load(mesh_gen_path, force="mesh")
        mesh_gt = trimesh.load(mesh_gt_path, force="mesh")
        
        if len(mesh_gen.faces) == 0 or len(mesh_gt.faces) == 0:
            return float('inf')

        points_gen, _ = trimesh.sample.sample_surface(mesh_gen, num_samples)
        points_gt, _ = trimesh.sample.sample_surface(mesh_gt, num_samples)

        tree_gen = cKDTree(points_gen)
        tree_gt = cKDTree(points_gt)

        dist_gt_to_gen, _ = tree_gen.query(points_gt)
        dist_gen_to_gt, _ = tree_gt.query(points_gen)

        cd = np.mean(dist_gt_to_gen**2) + np.mean(dist_gen_to_gt**2)
        return cd * 1000  # Multiplied for readability in paper
    except Exception:
        return float('inf')

# VIEW MECHANISMS (2D)

@torch.no_grad()
def compute_lpips(img_gen_pil, img_gt_pil):
    """Calculate the perceptual distance between generated render and Ground Truth"""
    img_gen_t = transform_lpips(img_gen_pil).unsqueeze(0).to(device)
    img_gt_t = transform_lpips(img_gt_pil).unsqueeze(0).to(device)
    
    score = lpips_model(img_gen_t, img_gt_t)
    return score.item()

@torch.no_grad()
def compute_clip_similarity(img_gen_pil, img_gt_pil):
    """Calculate semantic similarity via CLIP"""
    inputs = clip_processor(images=[img_gen_pil, img_gt_pil], return_tensors="pt").to(device)
    image_features = clip_model.get_image_features(**inputs)
    
    # Normalize and calculate cosine similarities
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    similarity = torch.matmul(image_features[0], image_features[1].T)
    return similarity.item()

# BATCH IMPLEMENTATION

def run_evaluation(gen_dir, gt_dir, output_csv):
    print(f"[*] Start metric calculation. Scan directory: {gen_dir}")
    results = []
    
    # We prepare lists for the FID (Global Dataset)
    fid_imgs_gen = []
    fid_imgs_gt = []
    
    for filename in os.listdir(gen_dir):
        if filename.endswith(".obj"):
            gen_path = os.path.join(gen_dir, filename)
            gt_path = os.path.join(gt_dir, filename) 
            
            if not os.path.exists(gt_path):
                print(f"[-] GT not found for {filename}I'm jumping.")
                continue
                
            print(f"  -> Evaluation: {filename}")
            
            # 1. 3D Metric
            cd_score = compute_chamfer_distance(gen_path, gt_path)
            
            # 2. Rendering (3D to 2D images)
            img_gen = render_mesh_to_image(gen_path)
            img_gt = render_mesh_to_image(gt_path)
            
            # 3. Local 2D Metrics
            lpips_score = compute_lpips(img_gen, img_gt)
            clip_score = compute_clip_similarity(img_gen, img_gt)
            
            # 4. Accumulation for Global FID
            fid_imgs_gen.append(transform_fid(img_gen))
            fid_imgs_gt.append(transform_fid(img_gt))
            
            results.append({
                "Mesh": filename,
                "CD": round(cd_score, 4),
                "LPIPS": round(lpips_score, 4),
                "CLIP": round(clip_score, 4)
            })
            
    # Calculation of the final FID over the entire dataset
    print("[*] FID calculation on the entire test set...")
    if len(fid_imgs_gen) > 0:
        # Create batches [N, C, H, W]
        gen_batch = torch.stack(fid_imgs_gen).to(device)
        gt_batch = torch.stack(fid_imgs_gt).to(device)
        
        # Metric Update
        fid_metric.update(gt_batch, real=True)
        fid_metric.update(gen_batch, real=False)
        fid_score = fid_metric.compute().item()
        print(f"[+] Global FID: {fid_score:.4f}")
    else:
        fid_score = "N/A"

    # Save final results to CSV
    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ["Mesh", "CD", "LPIPS", "CLIP", "FID_Global"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for idx, res in enumerate(results):
            # FID is global, we print it only on the first line or save it separately
            row = res.copy()
            row["FID_Global"] = round(fid_score, 4) if idx == 0 else ""
            writer.writerow(row)
            
        # Add Average Line
        writer.writerow({
            "Mesh": "AVERAGE",
            "CD": round(np.mean([r["CD"] for r in results if r["CD"] != float('inf')]), 4),
            "LPIPS": round(np.mean([r["LPIPS"] for r in results]), 4),
            "CLIP": round(np.mean([r["CLIP"] for r in results]), 4),
            "FID_Global": ""
        })
        
    print(f"[+] Evaluation completed. Results saved in {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_dir", type=str, required=True, help="Generated mesh folder")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground Truth mesh folder")
    parser.add_argument("--out_csv", type=str, default="evaluation_results.csv")
    args = parser.parse_args()
    
    run_evaluation(args.gen_dir, args.gt_dir, args.out_csv)