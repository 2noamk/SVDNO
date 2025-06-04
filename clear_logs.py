import os

log_dir = "/u/noamkoren/MNO/log_files"

for filename in os.listdir(log_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(log_dir, filename)
        try:
            with open(file_path, 'r') as f:
                content = f.read()
            if "Successfully completed." in content:
                os.remove(file_path)
                print(f"Deleted: {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")
