import os
import tempfile
import argparse
import random
import shutil
import subprocess
from tqdm import tqdm
import datetime

def prepare_list_dict(dataset_path, class_ids = None):

    list_dicts = []
    print(f"[-] Preparing list of train paths from dataset path: {dataset_path}")
    if class_ids is None:
        _,class_ids,_ = next(os.walk(os.path.join(dataset_path, "train")))
    for class_id in tqdm(class_ids):
        _, objs, _ = next(os.walk(os.path.join(dataset_path, "train", class_id))) 
        if len(objs) > 1000:
            random.shuffle(objs)
        list_dicts.append({
            "class_id": class_id,
            "objs": objs,
            "obj_count": len(objs),
            "train":True
        })
    if class_ids is None:
        _,class_ids,_ = next(os.walk(os.path.join(dataset_path, "test")))
    print(f"[-] Preparing list of test paths from dataset path: {dataset_path}")
    for class_id in tqdm(class_ids):
        _, objs, _ = next(os.walk(os.path.join(dataset_path, "test", class_id))) 
        list_dicts.append({
            "class_id": class_id,
            "objs": objs,
            "obj_count": len(objs),
            "train":False
        })
    return list_dicts

def prepare_temp_list_dicts(list_dicts, max_train_samples=800, min_train_samples=300):
    temp_list_dicts = []
    for d in list_dicts:
        if d["train"] == True:
            if d["obj_count"]  <= min_train_samples:
                continue
            elif d["obj_count"] > max_train_samples:
                
                new_d = d.copy()
                if d["class_id"] == "04379243":  # special case for "table" class
                    new_d["objs"] = d["objs"][:min_train_samples]
                    new_d["obj_count"] = min_train_samples
                    d["objs"] = d["objs"][min_train_samples:]
                else:
                    new_d["objs"] = d["objs"][:max_train_samples]
                    new_d["obj_count"] = max_train_samples
                    d["objs"] = d["objs"][max_train_samples:]
                    
                temp_list_dicts.append(new_d)
                
            else:
                temp_list_dicts.append(d)
        else:
            temp_list_dicts.append(d)            
    
    return temp_list_dicts


def copy_class(dataset_path, temporary_path, temp_list_dict):
    for d in temp_list_dict:
        class_id = d["class_id"]
        objs = d["objs"]
        folder = "train" if d["train"] else "test"
        
        for obj in objs:
            src_path = os.path.join(dataset_path, folder, class_id, obj)
            dest_path = os.path.join(temporary_path, folder,class_id, obj)
            shutil.copytree(src_path, dest_path, dirs_exist_ok=True)  # Copy the file to the new location

def train_model(list_dicts, dataset_path, pretrained_transformer_weights, \
                pretrained_speculator_weights, images, \
                checkpoint_dir="train", epochs = 128, \
                lora = False, lora_r = 4, \
                min_train_samples=300, max_train_samples=800, w_x=1.0, w_y=1.0, w_z=1.0, w_llama=1.0):
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_list_dicts = prepare_temp_list_dicts(list_dicts, max_train_samples, min_train_samples)
        images_list = []

        classes = [d["class_id"] for d in temp_list_dicts]
        for c in classes:
            for image in images:
                if c in image:
                    images_list.append(image)
        print(f"[-] Found {images_list}")
        copy_class(dataset_path, temp_dir, temp_list_dicts)

        iterations = sum([d["obj_count"] for d in temp_list_dicts if d["train"] == True])
        print(f"[-] Prepared temporary dataset with {iterations} training samples. Starting training...")

        log_every = iterations // 14

        print(f"Log and save every {log_every} iterations. Total iterations: {iterations}")

        checkpoint_dir = os.path.join(checkpoint_dir, \
                                      "min_{}_max_{}_".format(min_train_samples, max_train_samples), \
                                      datetime.datetime.now().strftime("%d_%H-%M-%S"))
        
        cleaner_command =[
            "python", "cleaner.py", "--folder_path", checkpoint_dir
        ]
        
        cleaner_process = subprocess.Popen(cleaner_command)  # Start the cleaner script in the background
        print("lora = ", lora)
        # Run the training command using subprocess
        command = [
            "accelerate", "launch", "--mixed_precision", "bf16", "train_addition.py",
            "--data_root", temp_dir,
            "--pretrained_transformer_weights", pretrained_transformer_weights,
            "--pretrained_speculator_weights", pretrained_speculator_weights,
            "--gradient_accumulation_steps", "14",
            "--checkpoint_dir", checkpoint_dir,
            "--max_epoch", str(epochs),
            "--batchsize_per_gpu", "4",
            #"--warm_lr_epochs", "10",
            "--log_every", str(log_every),
            "--llm", "HuggingFaceTB/SmolLM-135M",
            "--base_lr", "1e-4",
            "--eval_every_iteration", str(log_every),
            "--w_x", str(w_x),
            "--w_y", str(w_y),
            "--w_z", str(w_z),
            "--w_llama", str(w_llama), 
            #"--lora", str(lora),
            "--lora_r", str(lora_r)
        ]

        if lora:
            # If argparse uses action="store_true":
            command.append("--lora")
        
        subprocess.run(command, check=True)  # This will raise an error if the command fails
        print("Main process terminated. I turn off the cleaner...")
        cleaner_process.kill()
        cleaner_process.wait()
        print("Cleaner's done.")

        print("Cleaner's over.")
        for image in images_list:
            print(f"[-] Running inference for image: {image}")
            obj_name = os.path.splitext(os.path.basename(image))[0]
            inference_output_dir = os.path.join(checkpoint_dir, "inference_results", obj_name + ".obj")
            
            inference_command = [
                "python", "offline_gradio_demo.py",
                "--weights", os.path.join(checkpoint_dir, "addition.pth"),
                "--spec_weights", os.path.join(checkpoint_dir, "speculator.pth"),
                "--image", "demo/images/" + image,
                "--output", inference_output_dir
            ]

            subprocess.run(inference_command, check=True)  # This will raise an error if the command fails

        return checkpoint_dir  # Return the path to the checkpoint directory for further use

def inference_only(checkpoint_dir, images):
    for image in images:
        print(f"[-] Running inference for image: {image}")
        obj_name = os.path.splitext(os.path.basename(image))[0]
        inference_output_dir = os.path.join(checkpoint_dir, "inference_results_boxes", obj_name + ".obj")
        
        inference_command = [
            "python", "offline_gradio_demo.py",
            "--weights", os.path.join(checkpoint_dir, "addition.pth"),
            "--spec_weights", os.path.join(checkpoint_dir, "speculator.pth"),
            "--image", "demo/images/" + image,
            "--output", inference_output_dir
        ]

        subprocess.run(inference_command, check=True)  # This will raise an error if the command fails


def main(dataset_path, images_path):
    class_ids_boxes = ["03211117", "03691459","02808440", "04401088","02992529","03761084", "04554684", "03207941", "04330267", "02933112"]
    list_dicts_boxes = prepare_list_dict(dataset_path, class_ids_boxes)

    current_datetime = datetime.datetime.now().strftime("%d_%H-%M-%S")
    wandb_name = "learning" + "_" + current_datetime
    checkpoint_dir = os.path.join("output", wandb_name)
    images = [img for img in os.listdir(images_path) if img.endswith(".jpg")]

    #step_1

    step_1_chckpt =train_model(list_dicts_boxes, dataset_path, \
                            images=images, \
                            checkpoint_dir=checkpoint_dir, epochs = 128, lora=False, \
                            min_train_samples=0, max_train_samples=1, w_x=1.0, w_y=1.0, w_z=1.0, w_llama=1.0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Temporary Directory Example")
    parser.add_argument("--dataset_path", type=str, help="Path to the dataset")
    parser.add_argument("--images_path", type=str, help="Path to images")
    args = parser.parse_args()
    main(args.dataset_path, args.images_path)