import numpy as np
import trimesh
import re
import os

def create_mesh_from_strip_tokens(token_list, filename):
    # Filter empty tokens and clean any spaces
    coords = [int(t.strip()) for t in token_list if t.strip() != '']
    n_discrete = 128 
    
    vertices = []
    faces = []
    
    current_strip_indices = []
    coord_buffer = []
    
    for t in coords:
        # The valid geometric tokens are only those from 3 to 130 included. Tokens < 3 (0, 1, 2)
        # or > 130 (e.g. 131) are special/separaters and break the strip!
        if t < 3 or t > 130:
            current_strip_indices = []
            coord_buffer = []
            continue
            
        # 1. We collect the 3 coordinates to form a vertex We subtract the shift of 3 to bring
        # back the value from [3, 130] to [0, 127]
        shifted_t = t - 3
        val = (shifted_t / (n_discrete - 1)) - 0.5
        coord_buffer.append(val)
        
        # 2. When we have [X, Y, Z], we have a new Summit!
        if len(coord_buffer) == 3:
            # Adding the top to the global list and saving your Index
            vert_idx = len(vertices)
            vertices.append(coord_buffer.copy())
            coord_buffer = []
            
            # Add this vertex to our current strip
            current_strip_indices.append(vert_idx)
            
            # 3. Triangle construction! If we have at least three vertices in the strip, we can
            # make a face
            if len(current_strip_indices) >= 3:
                # Let's take the last three vertices of the strip
                v1 = current_strip_indices[-3]
                v2 = current_strip_indices[-2]
                v3 = current_strip_indices[-1]
                
                # CORRECTION WINDING ORDER: To keep the surface uniform, strip triangles
                # alternate the direction
                if len(current_strip_indices) % 2 == 0:
                    faces.append([v1, v3, v2]) # Inverted
                else:
                    faces.append([v1, v2, v3]) # Normal
                    
    if len(vertices) == 0 or len(faces) == 0:
        print(f"[-] {filename}: Cannot extract valid geometry.")
        return
        
    mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))
    
    # One last cleaning to make sure it's nice to see
    mesh.fix_normals()
    
    mesh.export(filename)
    print(f"[+] Saved {filename}: {len(vertices)} vertices, {len(faces)} triangles.")

def main():
    log_file = "debug_training_data/train_sample_0.txt" # Make sure the path is right
    
    if not os.path.exists(log_file):
        print(f"Error: {log_file} Not found.")
        return

    with open(log_file, "r") as f:
        content = f.read()

    # Regex updated to support tensor format([[ ... ])
    input_match = re.search(r"Existing geometry \(input\):\s*(?:tensor\()?\[\[(.*?)\]\]", content, re.DOTALL)
    if input_match:
        tokens = input_match.group(1).replace("\n", "").split(",")
        create_mesh_from_strip_tokens(tokens, "debug_training_data/Input_Strip_Fix.obj")

    target_match = re.search(r"Vertices target \(label\):\s*(?:tensor\()?\[\[(.*?)\]\]", content, re.DOTALL)
    if target_match:
        tokens = target_match.group(1).replace("\n", "").split(",")
        create_mesh_from_strip_tokens(tokens, "debug_training_data/Target_Strip_Fix.obj")

    # I also add the extraction of predictions (optional but very useful for debugging!)
    pred_match = re.search(r"Token expected:\s*\[(.*?)\]", content, re.DOTALL)
    if pred_match:
        tokens = pred_match.group(1).replace("\n", "").split(",")
        create_mesh_from_strip_tokens(tokens, "debug_training_data/Predicted_Strip_Fix.obj")

if __name__ == "__main__":
    main()