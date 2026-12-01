import os
import shutil
from sklearn.model_selection import train_test_split

def split_dataset(input_dir, output_dir, train_size=0.8):
    # 1. Scan classes (e.g. 02691156, 02747177...)
    for class_id in os.listdir(input_dir):
        class_id_path = os.path.join(input_dir, class_id)
        if not os.path.isdir(class_id_path):
            continue
            
        # 2. Get item IDs (Folders inside the class)
        ids = [d for d in os.listdir(class_id_path) if os.path.isdir(os.path.join(class_id_path, d))]
        
        if len(ids) == 0:
            continue
        
        # Case Management n_examples=1 to avoid the ValueSklearn Error
        if len(ids) == 1:
            print(f"Class {class_id}: only 1 ID. Moved in Train.")
            train_ids, test_ids = ids, []
        else:
            # Layered division by ID
            train_ids, test_ids = train_test_split(ids, train_size=train_size, random_state=42)

        # Function to replicate structure: split/class/id/model/model.obj
        def replicate_structure(id_list, split_name):
            for id_val in id_list:
                # Source path: dataset/class/id
                src_id_path = os.path.join(class_id_path, id_val)
                # Destination path: dataset_divided/train/class/id
                dest_id_path = os.path.join(output_dir, split_name, class_id, id_val)
                
                # copytree copies everything: the id folder, subfolder model and .obj file
                if not os.path.exists(dest_id_path):
                    shutil.copytree(src_id_path, dest_id_path)

        # Run the copy for Train and Test
        replicate_structure(train_ids, 'train')
        if test_ids:
            replicate_structure(test_ids, 'test')

    print(f"Division completed in: {output_dir}")

# If you launch it as the main script
if __name__ == "__main__":
    # Replace with your real routes or use harpparse
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--train_size', type=float, default=0.8)
    args = parser.parse_args()
    
    split_dataset(args.input, args.output, args.train_size)