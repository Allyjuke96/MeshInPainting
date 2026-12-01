import numpy as np
import trimesh
import os

# THEIR EXACT FUNCTION OF SHUT
def get_submeshes_cond_target(mesh, cond_vertex_mask, target_vertex_mask):
    triangles = mesh.faces
    cond_mask_triangles = np.any(cond_vertex_mask[triangles], axis=1)
    full_mask_triangles = np.any(target_vertex_mask[triangles], axis=1)
    
    # THE MATEMATIC TRAP IS HERE:
    target_only_vertex_mask = target_vertex_mask & ~cond_vertex_mask
    target_mask_triangles = np.any(target_only_vertex_mask[triangles], axis=1)
    
    cond_mask_triangles = cond_mask_triangles & ~target_mask_triangles

    cond_submesh = mesh.submesh([cond_mask_triangles], append=True)
    target_submesh = mesh.submesh([target_mask_triangles], append=True)
    return cond_submesh, target_submesh

def main():
    # > PUT THE PATH OF YOUR MESSAGE HERE <
    mesh_path = "debug_training_data/cropped_meshes/cut_0_full.obj" 
    
    if not os.path.exists(mesh_path):
        print("Error: Enter the path of a valid .obj file!")
        return
        
    mesh = trimesh.load(mesh_path, force="mesh")
    mesh_vertices = np.array(mesh.vertices).copy()
    
    # Normalization identical to their code
    bounds = mesh_vertices.max(0) - mesh_vertices.min(0)
    mesh_vertices = (mesh_vertices - mesh_vertices.min(0)) / (bounds + 1e-8)
    
    # SIMULIAMO ENGINE_ADDITION.PY (The Double Cut)
    
    # 1. THE FIRST TAGE (Input / Condition) -> Es: Half sofa
    crop_dir1 = 0 # X-axis
    crop_center1 = 0.5
    mesh_cond_mask = mesh_vertices[:, crop_dir1] > crop_center1
    
    # 2. THE SECOND TAGE ("Middle', width 0.1)
    crop_dir2 = 0 # X-axis
    crop_center2 = 0.5
    crop_width2 = 0.1
    
    # Their exact logic:
    mesh_comp_mask = (mesh_vertices[:, crop_dir2] > crop_center2 - crop_width2) & \
                     (mesh_vertices[:, crop_dir2] < crop_center2 + crop_width2)
    mesh_comp_mask = mesh_comp_mask | mesh_cond_mask
    
    # 3. Let's cut it off like the Dataloader.
    cond_submesh, target_submesh = get_submeshes_cond_target(mesh, mesh_cond_mask, mesh_comp_mask)
    
    # SAVE AND CONTACT RESULTS
    cond_submesh.export("test_1_input_condition.obj")
    print(f"Triangles in the Input (What you give to the model):  {len(cond_submesh.faces)}")
    target_submesh.export("Trial_2_Target_LaFettina.obj")
    
    print("\n[+] COMPLETED SIMULATION")
    
    print(f"Triangles in Target (What you ask him to generate): {len(target_submesh.faces)}")
    
    print("\nGo open 'Trial_2_Target_LaFettina.obj'Up MeshLab/Blender.")
    print("If it's a strip of a few inches, the 'thin slice' hypothesis is confirmed!")

if __name__ == "__main__":
    main()