import re
import os
import glob
import trimesh
import pyrender
import numpy as np
import imageio
from PIL import Image

def write_obj(vertices, faces, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

def create_mesh_from_tokens(tokens):
    n_discrete = 128 
    vertices = []
    faces = []
    current_strip_indices = []
    coord_buffer = []
    
    for t in tokens:
        if t < 3 or t > 130:
            current_strip_indices = []
            coord_buffer = []
            continue
            
        val = ((t - 3) / (n_discrete - 1)) - 0.5
        coord_buffer.append(val)
        
        if len(coord_buffer) == 3:
            vertices.append(coord_buffer.copy())
            vert_idx = len(vertices) - 1
            coord_buffer = []
            current_strip_indices.append(vert_idx)
            
            if len(current_strip_indices) >= 3:
                v1, v2, v3 = current_strip_indices[-3:]
                if len(current_strip_indices) % 2 == 0:
                    faces.append([v1, v3, v2])
                else:
                    faces.append([v1, v2, v3])
    return vertices, faces

def render_mesh(obj_path, output_img_path):
    """Run mesh rendering in a PNG image."""
    try:
        mesh = trimesh.load(obj_path)
        # Center mesh for rendering
        mesh.vertices -= mesh.bounding_box.centroid
        
        scene = pyrender.Scene(bg_color=[255, 255, 255, 0])
        material = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.7, 0.7, 0.8, 1.0])
        render_mesh = pyrender.Mesh.from_trimesh(mesh, material=material)
        scene.add(render_mesh)
        
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        s = np.sqrt(2)
        camera_pose = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 1.5], # Room distance
            [0, 0, 0, 1]
        ])
        scene.add(camera, pose=camera_pose)
        light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
        scene.add(light, pose=camera_pose)

        r = pyrender.OffscreenRenderer(400, 400)
        color, _ = r.render(scene)
        Image.fromarray(color).save(output_img_path)
        r.delete()
    except Exception as e:
        print(f"[-] Error rendering {obj_path}: {e}")

def extract_tokens(content, pattern_name):
    # Search tokens after Teamwork or Target label
    match = re.search(rf"{pattern_name}:\s*\[(.*?)]", content, re.DOTALL)
    if match:
        clean_str = re.sub(r"[A-Za-z\(\)\[\]\n\s]", "", match.group(1))
        return [int(t) for t in clean_str.split(",") if t]
    return []

def main():
    input_dir = "visualize_training"
    output_dir = "visualize_training/renders"
    os.makedirs(output_dir, exist_ok=True)

    # Find all epoch_*.txt files and order them numerically
    files = glob.glob(os.path.join(input_dir, "epoch_*.txt"))
    files.sort(key=lambda x: int(re.findall(r'\d+', os.path.basename(x))[0]))

    if not files:
        print("[-] No files found in visualize_training.")
        return

    frames = []
    print(f"[*] found {len(files)} file. Start processing...")

    for txt_file in files:
        epoch = re.findall(r'\d+', os.path.basename(txt_file))[0]
        with open(txt_file, "r") as f:
            content = f.read()

        # Extract Teamwork
        tokens = extract_tokens(content, "Teamwork")
        if not tokens: continue

        obj_path = os.path.join(output_dir, f"epoch_{epoch}.obj")
        img_path = os.path.join(output_dir, f"epoch_{epoch}.png")

        # Genera Mesh
        v, f = create_mesh_from_tokens(tokens)
        if v and f:
            write_obj(v, f, obj_path)
            # Genera Render
            render_mesh(obj_path, img_path)
            if os.path.exists(img_path):
                frames.append(imageio.imread(img_path))
                print(f"[+] Epoch processed {epoch}")

    # Create GIF
    if frames:
        gif_path = "visualize_training/training_evolution.gif"
        imageio.mimsave(gif_path, frames, fps=2) # 2 frames per second
        print(f"\n[***] GIF successfully created: {gif_path}")

if __name__ == "__main__":
    # Force the use of OSMesa or EGL if you are on servers without display
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl" 
    main()