import re
import os

def write_obj(vertices, faces, filename):
    # Create directory if it does not exist
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            # OBJ files use indices starting from 1
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

def create_mesh_from_strip_tokens(tokens, filename):
    n_discrete = 128 
    vertices = []
    faces = []
    current_strip_indices = []
    coord_buffer = []
    
    for t in tokens:
        # The special tokens breaking the strip are < 3 and > 130. The 130 is included as a
        # valid coordinate!
        if t < 3 or t > 130:
            current_strip_indices = []
            coord_buffer = []
            continue
            
        real_t = t - 3
        val = (real_t / (n_discrete - 1)) - 0.5
        coord_buffer.append(val)
        
        if len(coord_buffer) == 3:
            vertices.append(coord_buffer.copy())
            vert_idx = len(vertices) - 1
            coord_buffer = []
            current_strip_indices.append(vert_idx)
            
            if len(current_strip_indices) >= 3:
                v1 = current_strip_indices[-3]
                v2 = current_strip_indices[-2]
                v3 = current_strip_indices[-1]
                # Alternate winding for triangle strips
                if len(current_strip_indices) % 2 == 0:
                    faces.append([v1, v3, v2])
                else:
                    faces.append([v1, v2, v3])
                    
    if not vertices or not faces:
        print(f"[-] {filename}: No valid geometry found.")
        return
        
    write_obj(vertices, faces, filename)
    print(f"[+] Saved {filename}: {len(vertices)} vertices, {len(faces)} faces.")

def extract_tokens(match_string):
    # Remove "tensor," parenthesis and newline, then split
    clean_str = re.sub(r"[A-Za-z\(\)\[\]\n\s]", "", match_string)
    return [int(t) for t in clean_str.split(",") if t]

def main():
    log_file = "debug_training_data/train_sample_1.txt"
    if not os.path.exists(log_file):
        print(f"Error: {log_file} not found.")
        return

    with open(log_file, "r") as f:
        content = f.read()

    # 1. Extract Ground Truth
    gt_match = re.search(r"Existing geometry \(input\):\s*(.*?)]", content, re.DOTALL)
    if gt_match:
        gt_tokens = extract_tokens(gt_match.group(1))
        create_mesh_from_strip_tokens(gt_tokens, "debug_training_data/vis_gt.obj")

    # 2. Extract Teamwork (LLaMA + Speculator)
    team_match = re.search(r"=== 4\. TEAMWORK: LLaMA \+ Speculator ===\n(.*?)]", content, re.DOTALL)
    if team_match:
        team_tokens = extract_tokens(team_match.group(1))
        create_mesh_from_strip_tokens(team_tokens, "debug_training_data/vis_teamwork.obj")


if __name__ == "__main__":
    main()