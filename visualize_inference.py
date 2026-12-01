import numpy as np
import trimesh
import ast
import os

def create_mesh_from_strip_tokens(token_list, filename):
    n_discrete = 128 
    
    vertices = []
    faces = []
    
    current_strip_indices = []
    coord_buffer = []
    
    for t in token_list:
        # Padding, separation (0, 1, 2) or off-range tokens break the strip
        if t < 3 or t >= n_discrete:
            current_strip_indices = []
            coord_buffer = []
            continue
            
        # 1. Let's build up the 3 coordinates to form a vertex.
        val = (t / (n_discrete - 1)) - 0.5
        coord_buffer.append(val)
        
        # 2. When we have [X, Y, Z], we have a new Summit!
        if len(coord_buffer) == 3:
            vert_idx = len(vertices)
            vertices.append(coord_buffer.copy())
            coord_buffer = []
            
            current_strip_indices.append(vert_idx)
            
            # 3. If we have at least three consecutive vertices in the strip, we form a triangle
            if len(current_strip_indices) >= 3:
                v1 = current_strip_indices[-3]
                v2 = current_strip_indices[-2]
                v3 = current_strip_indices[-1]
                
                # Avoid degenerate triangles (overlay optics)
                if v1 != v2 and v1 != v3 and v2 != v3:
                    if len(current_strip_indices) % 2 == 0:
                        faces.append([v1, v3, v2]) # Inverted
                    else:
                        faces.append([v1, v2, v3]) # Normal
                    
    if len(vertices) == 0 or len(faces) == 0:
        print(f"[-] {filename}: Cannot extract valid geometry.")
        return
        
    mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))
    
    # Normal cleaning
    mesh.fix_normals()
    
    mesh.export(filename)
    print(f"[+] Saved {filename}: {len(vertices)} vertices, {len(faces)} triangles.")

def main():
    log_file = "demo/outputs/debug_inference_tokens.txt"
    
    if not os.path.exists(log_file):
        print(f"Error: {log_file} Not found.")
        return

    with open(log_file, "r") as f:
        lines = f.readlines()

    token_line = ""
    for line in lines:
        if line.strip().startswith("["):
            token_line = line.strip()
            break

    if not token_line:
        print("Cannot find token array in file.")
        return

    try:
        # Transform the string "[1, 0, ...]" into a real Python list
        tokens = ast.literal_eval(token_line)
        create_mesh_from_strip_tokens(tokens, "demo/outputs/inference_mesh_epoch4.obj")
    except Exception as e:
        print(f"Error parsing tokens: {e}")

if __name__ == "__main__":
    main()