import os
import glob
import re
import time
import argparse

def continuously_clean_checkpoints(folder_output, interval_minutes=30, keep=3):
    """
    Regularly check a folder and keep only the last 'keep' checkpoints.
    Turn in loop until manual interruption.
    """
    print(f"Start of the Checkpoint Guardian in: {folder_output}")
    print(f"Check every {interval_minutes} minutes. Keeping the latest {keep} files.")
    print("Press Ctrl+C to stop the script.\n")
    
    # Interval in seconds
    while not os.path.exists(folder_output): time.sleep(0.5);
    wait_seconds = interval_minutes * 60

    while True:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Start Control Folder...")
        
        # Only search for files that start with 'checkpoint_' and end up with '.pth' This
        # protects addition.pth, speculator.pth, args.yaml etc.
        pattern = os.path.join(folder_output, "checkpoint_*.pth")
        elements = glob.glob(pattern)
        
        # Internal function to extract the number from filename
        def get_checkpoint_number(path):
            basename = os.path.basename(path)
            numbers = re.findall(r'\d+', basename)
            return int(numbers[-1]) if numbers else -1

        # Order from the lowest to the highest number
        elements.sort(key=get_checkpoint_number)

        # If there are more files than the limit allowed, proceed to delete
        if len(elements) > keep:
            to_remove = elements[:-keep]
            
            for item in to_remove:
                try:
                    os.remove(item)
                    print(f"  [-] Deleted: {os.path.basename(item)}")
                except Exception as e:
                    print(f"  [!] Error while deleting {os.path.basename(item)}: {e}")
            
            print(f"  Cleaning complete. Stayed {keep} checkpoint.")
        else:
            print(f"  No cleaning required. Found only {len(elements)} checkpoint.")

        # Put the script on pause
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Cleanup complete. Next check in {interval_minutes} minutes.\n")
        
        try:
            time.sleep(wait_seconds)
        except KeyboardInterrupt:
            # Capture Ctrl+C pressure for clean output
            print("\n[Cleanup] Script interrupted by the user. Exiting...")
            break

# TAX THE PATH HERE Replace this path with the real one taken from your image

# Start the script (range set at 30 minutes, keep 3 checkpoints)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Checkpoint Cleaner")
    parser.add_argument("--folder_path", type=str, help="Path to the folder containing checkpoints")
    args = parser.parse_args()

    continuously_clean_checkpoints(args.folder_path, interval_minutes=30, keep=3)