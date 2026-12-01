import re
import matplotlib.pyplot as plt

def plot_training_metrics(log_file_path, output_image_path="training_plot.png"):
    losses = []
    accuracies = []
    gpu_mems = []
    
    # This regex looks exactly for the pattern: "Loss=number, Acc=number, GPU_Mem=numberMB"
    pattern = re.compile(r"Loss=([0-9.]+),\s*Acc=([0-9.]+),\s*GPU_Mem=([0-9]+)MB")
    
    print(f"Reading the file: {log_file_path}...")
    
    with open(log_file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                losses.append(float(match.group(1)))
                accuracies.append(float(match.group(2)))
                gpu_mems.append(int(match.group(3)))
                
    if not losses:
        print("No metrics found! Please check that the file contains the correct strings.")
        return

    print(f"Found {len(losses)} Data points. Generating graphs...")

    # We create a figure with 3 vertical sub-plots
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # 1. Loss Chart
    axes[0].plot(losses, color='tab:red', linewidth=1.5)
    axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].grid(True, linestyle='--', alpha=0.7)
    
    # 2. Accuracy Chart
    axes[1].plot(accuracies, color='tab:blue', linewidth=1.5)
    axes[1].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].grid(True, linestyle='--', alpha=0.7)
    
    # 3. GPU Memory Graph
    axes[2].plot(gpu_mems, color='tab:green', linewidth=1.5)
    axes[2].set_title('GPU Memory Usage', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Memory (MB)', fontsize=12)
    axes[2].set_xlabel('Logged Steps', fontsize=12)
    axes[2].grid(True, linestyle='--', alpha=0.7)
    
    # Fix spaces between graphs
    plt.tight_layout()
    
    # Save the file and show it
    plt.savefig(output_image_path, dpi=300)
    print(f"Graph successfully saved to: {output_image_path}")
    plt.show()

if __name__ == "__main__":
    # > Set the path to your .out <
    LOG_FILENAME = "slur_per_plot.out" 
    
    plot_training_metrics(LOG_FILENAME)