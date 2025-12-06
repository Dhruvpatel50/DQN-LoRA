import os
import pickle
import shutil  # Added for directory management
import pandas as pd
import numpy as np
from collections import OrderedDict, defaultdict

# --- Fix 1: Removed argparse ---
# Hardcode the parameter instead of using argparse
train_anomaly_ratio = 0.0

eval_name = f'hdfs_{train_anomaly_ratio}_tar'
seed = 42

# --- Fix 2: Corrected data_dir path ---
# Use a local directory, not ../
data_dir_base = "data_HDFS"

np.random.seed(seed)

# Use the hardcoded variable
params = {
    "log_file": "HDFS_2k.log_structured.csv",
    "train_ratio": None,
    "test_ratio": 0.2,
    "random_sessions": True,
    "train_anomaly_ratio": train_anomaly_ratio,
}

# Corrected data_dir path
data_dir = os.path.join(data_dir_base, eval_name)

# Clean up directory if it exists, to allow re-running
if os.path.exists(data_dir):
    print(f"Removing existing directory: {data_dir}")
    shutil.rmtree(data_dir)

print(f"Creating directory: {data_dir}")
os.makedirs(data_dir, exist_ok=True)

def load_HDFS(
    log_file,
    train_ratio,
    test_ratio,
    random_sessions,
    train_anomaly_ratio,
):
    print(f"Loading HDFS logs from {log_file}.")
    struct_log = pd.read_csv(log_file, engine="c", na_filter=False, memory_map=True)
    
    # --- Fix 4: Add a placeholder 'Label' column ---
    # The original file 'HDFS_2k.log_structured.csv' does not have a 'Label' column.
    # We add a dummy column of 0s (all normal) so the script can run.
    # In a real scenario, you would need to load and merge 'anomaly_label.csv'.
    if 'Label' not in struct_log.columns:
        struct_log['Label'] = 0
        print("Added dummy 'Label' column (all 0s) as it was missing from the CSV.")

    # Print column names to verify
    print("Available columns:", struct_log.columns.tolist())
    
    # Group by PID to create sessions
    session_dict = OrderedDict()
    # Re-create column_idx after adding 'Label'
    column_idx = {col: idx for idx, col in enumerate(struct_log.columns)}
    
    # --- Fix 3: Changed 'pid' to 'Pid' ---
    for pid, group in struct_log.groupby("Pid", sort=False):  # Was 'pid'
        if pid not in session_dict:
            session_dict[pid] = defaultdict(list)
        
        for idx, row in group.iterrows():
            session_dict[pid]["EventIds"].append(row[column_idx["EventId"]])
            # This line will now work because we added the 'Label' column
            session_dict[pid]["Label"].append(row[column_idx["Label"]]) 
            session_dict[pid]["idx"].append(idx)
    
    # Separate normal and abnormal sessions
    normal_session_dict = OrderedDict()
    abnormal_session_dict = OrderedDict()
    
    # Labeling for each session
    for k, v in session_dict.items():
        if 1 in v["Label"]:
            abnormal_session_dict[k] = v
        else:
            normal_session_dict[k] = v
    
    if len(normal_session_dict) == 0:
        print("Error: No normal sessions found. Check your Label data.")
        return

    normal_session_ids = np.array(list(normal_session_dict.keys()))
    normal_session_idx = list(range(len(normal_session_dict)))
    
    # Split data
    if random_sessions:
        print("Using random partition.")
        np.random.shuffle(normal_session_idx)
    
    if train_ratio is None:
        train_ratio = 1 - test_ratio
    
    train_lines = int(train_ratio * len(normal_session_idx))
    test_normal_lines = int(test_ratio * len(normal_session_idx))
    
    session_idx_train = normal_session_idx[0:train_lines]
    # Ensure test split doesn't overlap if train_ratio is high
    session_idx_test = normal_session_idx[train_lines:] 
    # Original logic: session_idx_test = normal_session_idx[-test_normal_lines:]
    
    session_id_train = normal_session_ids[session_idx_train]
    session_id_test = normal_session_ids[session_idx_test]
    
    print(f"Total # sessions: {len(session_dict)}")
    print(f"# normal sessions: {len(normal_session_dict)}")
    print(f"# abnormal sessions: {len(abnormal_session_dict)}")
    
    session_train = {k: normal_session_dict[k] for k in session_id_train}
    session_test_normal = {k: normal_session_dict[k] for k in session_id_test}
    
    # Recalculate test normal sessions based on actual split
    print(f"# train sessions: {len(session_train)} ({len(session_train) / len(session_dict) * 100:.2f}%)")
    print(f"# test normal sessions: {len(session_test_normal)} ({len(session_test_normal) / len(session_dict) * 100:.2f}%)")
    print(f"# test abnormal sessions: {len(abnormal_session_dict)} ({len(abnormal_session_dict) / len(session_dict) * 100:.2f}%)")
    
    # Save to pickle files
    with open(os.path.join(data_dir, "session_train.pkl"), "wb") as fw:
        pickle.dump(session_train, fw)
    with open(os.path.join(data_dir, "session_test_normal.pkl"), "wb") as fw:
        pickle.dump(session_test_normal, fw)
    with open(os.path.join(data_dir, "session_test_abnormal.pkl"), "wb") as fw:
        pickle.dump(abnormal_session_dict, fw)
    
    print(f"Successfully saved to {data_dir}")
    print(f"Files created: {os.listdir(data_dir)}")

# --- Run the script ---
# We don't need the 'if __name__ == "__main__":' check in this environment
print("Starting script execution...")
load_HDFS(**params)
print("Script execution finished.")