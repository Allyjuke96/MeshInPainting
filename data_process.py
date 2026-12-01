import os
import shutil
import trimesh
from tqdm import tqdm
import argparse

def filter_dataset_structure(input_root, output_root, max_faces):
    print(f"Start scanning the dataset in: {input_root}")
    
    # Total Obj file count for progress bar
    all_obj_files = []
    for root, dirs, files in os.walk(input_root):
        for f in files:
            if f.lower().endswith('.obj'):
                all_obj_files.append(os.path.join(root, f))
    
    print(f"Found {len(all_obj_files)} total .obj file. Analysis in progress...")
    
    stats = {"kept": 0, "discarded": 0, "errors": 0}

    for file_path in tqdm(all_obj_files, desc="Processando mesh"):
        try:
            # Only load mesh to count faces We use header_only=False because trimesh needs to
            # load faces to count them
            mesh = trimesh.load(file_path, force='mesh', process=False)
            num_faces = len(mesh.faces)
            
            if num_faces <= max_faces:
                # Calculate relative path to replicate structure
                rel_path = os.path.relpath(file_path, input_root)
                dest_path = os.path.join(output_root, rel_path)
                
                # Create target subfolders (class/id/model/)
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                
                # Copy .obj file
                shutil.copy2(file_path, dest_path)
                stats["kept"] += 1
            else:
                stats["discarded"] += 1
                
        except Exception as e:
            print(f"\nError with {file_path}: {e}")
            stats["errors"] += 1

    print("\n" + "="*30)
    print("COMPLETED WORK")
    print(f"Mesh maintained (<= {max_faces} faces): {stats['kept']}")
    print(f"Mesh discarded: {stats['discarded']}")
    if stats["errors"] > 0:
        print(f"Reading errors: {stats['errors']}")
    print(f"New dataset created in: {output_root}")
    print("="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter OBJ dataset while maintaining folder structure")
    parser.add_argument("--input", type=str, required=True, help="Dataset root (e.g. 'dataset')")
    parser.add_argument("--output", type=str, required=True, help="Where to save the filtered dataset")
    parser.add_argument("--max_faces", type=int, default=1600, help="Maximum face limit")

    args = parser.parse_args()
    filter_dataset_structure(args.input, args.output, args.max_faces)