import os
import re
import shutil
from functools import partial

from multiprocessing.pool import ThreadPool
from tqdm import tqdm

# tkinter is imported lazily inside the two prompt_* helpers below so this module
# (pulled in by acquisition.experiment) stays importable headlessly — e.g. in the
# acquisition webapp / Docker demo, where no Tk libraries are installed.




def find_files(experiment_name, up_to_t):
    """Find files to transfer from the local experiment folder to the remote backup folder.

    Args:
        experiment_name (str): The name of the experiment
        up_to_t (int): The timepoint up to which files should be transferred
    """
    if not os.path.exists(local_root):
        raise FileNotFoundError(f"Local root directory {local_root} does not exist.")
    
    local_experiment_folder = os.path.join(local_root, experiment_name)
    positions = [p for p in os.listdir(local_experiment_folder) if p.startswith('P') or p.startswith('barrier')]
    parse_timepoint = lambda p: int(re.search(r'_t(\d{3})_?', p).group(1))
    files_to_transfer = []
    for pos in positions:
        pos_dir = os.path.join(local_root, experiment_name, pos)
        images = os.listdir(pos_dir)
        for i in images:
            if parse_timepoint(i) <= up_to_t:
                files_to_transfer.append(os.path.join(pos_dir, i))
    print(f'We found {len(files_to_transfer)} files to transfer')
    return files_to_transfer


def prompt_for_local_experiment_folder():
    """Prompt the user to select the local experiment folder."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()  # Hide the root window
    print("Please select the local experiment folder containing files to transfer.")
    local_experiment_folder = filedialog.askdirectory(title="Select Local Experiment Folder")
    if not local_experiment_folder:
        raise ValueError("No local experiment folder selected.")
    return local_experiment_folder

def prompt_for_remote_experiment_folder():
    """Prompt the user to select the remote experiment folder."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()  # Hide the root window
    print("Please select the remote experiment folder where files will be transferred.")
    remote_experiment_folder = filedialog.askdirectory(title="Select Remote Experiment Folder")
    if not remote_experiment_folder:
        raise ValueError("No remote experiment folder selected.")
    return remote_experiment_folder

def find_files(local_experiment_folder): 
    positions = [p for p in os.listdir(local_experiment_folder) if p.startswith('Pos') or p.startswith('barrier')] 
    ## Check some things about this folder to make sure it is a valid experiment folder
    if not positions:
        raise ValueError(f"No valid positions subdirectories found in {local_experiment_folder}.")
    for p in positions:
        pos_dir = os.path.join(local_experiment_folder, p)
        if not os.path.isdir(pos_dir):
            raise ValueError(f"Expected {pos_dir} to be a directory.")
    files_to_transfer = []
    for pos in positions:
        pos_dir = os.path.join(local_experiment_folder, pos)
        images = os.listdir(pos_dir)
        for i in images:
            files_to_transfer.append(os.path.join(pos_dir, i))
    print(f'We found {len(files_to_transfer)} files to transfer')
    return files_to_transfer

def move_file(f, local_experiment_folder, remote_experiment_folder, overwrite=False):
    src = f
    dst = src.replace(local_experiment_folder, remote_experiment_folder)
    if not overwrite and os.path.exists(dst):
        raise FileExistsError(f"File {dst} already exists. Use overwrite=True to replace it.")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        shutil.move(src, dst)
    except FileNotFoundError:
        pass

def move_files(files_to_transfer, local_experiment_folder, remote_experiment_folder):
    """Move files from the local experiment folder to the remote experiment folder."""
    with ThreadPool(24) as pool:
        move_file_partial = partial(
            move_file,
            local_experiment_folder=local_experiment_folder,
            remote_experiment_folder=remote_experiment_folder
        )
        for _ in tqdm(
            pool.imap(move_file_partial, files_to_transfer), 
            total=len(files_to_transfer)
        ):
            pass

if __name__ == "__main__":
    local_experiment_folder = prompt_for_local_experiment_folder()
    remote_experiment_folder = os.path.join(prompt_for_remote_experiment_folder(), 'data')
    files_to_transfer = find_files(local_experiment_folder)
    if not files_to_transfer:
        print("No files to transfer.")
        exit(0)
    print(f"Transferring {len(files_to_transfer)} files...")
    move_files(files_to_transfer, local_experiment_folder, remote_experiment_folder) 

