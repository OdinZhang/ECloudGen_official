import h5py
from tqdm import tqdm
import numpy as np
import argparse

args = argparse.ArgumentParser()
args.add_argument('--smi_dir', type=str, default='data/ecloud_decipher.h5')
args.add_argument('--crossdock_dir', type=str, default='data/ecloud_decipher_crossdock.h5')
args.add_argument('--output_dir', type=str, default='data')
args = args.parse_args()
def generate_val_indices(total_size, ratio, seed=42):
    np.random.seed(seed)
    val_size = int(total_size * ratio)
    all_indices = np.arange(total_size)
    np.random.shuffle(all_indices)
    val_indices = all_indices[:val_size]
    return val_indices
train_data = {
    'eclouds': [],
    'raw_tokens': [],
    'augmented_tokens': [],
    'padded_atomic_numbers': [],
    'padded_coordinates': [],
    'num_atom': [],
    'h_pocket': [],
    'pocket_exit': []
}

test_data = {
    'eclouds': [],
    'raw_tokens': [],
    'augmented_tokens': [],
    'padded_atomic_numbers': [],
    'padded_coordinates': [],
    'num_atom': [],
    'h_pocket': [],
    'pocket_exit': []
}


val_ratio = 0.1

# Process CrossDock data
crossdock_data_path = args.crossdock_dir
with h5py.File(crossdock_data_path, 'r') as infile:
    dataset_length = len(infile['eclouds'])
    print(f'len(crossdock_data): {dataset_length}')
    val_indices_crossdock = generate_val_indices(dataset_length, val_ratio)
    
    for i in tqdm(range(dataset_length)):
        # Read data
        ecloud = infile['eclouds'][i]
        raw_tokens = infile['raw_tokens'][i]
        augmented_tokens = infile['augmented_tokens'][i]
        padded_atomic_numbers = infile['padded_atomic_numbers'][i]
        padded_coordinates = infile['padded_coordinates'][i]
        num_atom = infile['num_atom'][i]
        h_pocket = np.random.randn(256).astype(np.float32)
        pocket_exit = True
        
        # Add to appropriate set (train or test)
        if i in val_indices_crossdock:
            target_data = test_data
        else:
            target_data = train_data
            
        target_data['eclouds'].append(ecloud)
        target_data['raw_tokens'].append(raw_tokens)
        target_data['augmented_tokens'].append(augmented_tokens)
        target_data['padded_atomic_numbers'].append(padded_atomic_numbers)
        target_data['padded_coordinates'].append(padded_coordinates)
        target_data['num_atom'].append(num_atom)
        target_data['h_pocket'].append(h_pocket)
        target_data['pocket_exit'].append(pocket_exit)

# Process Coati data
coati_data_path = args.smi_dir
with h5py.File(coati_data_path, 'r') as infile:
    dataset_length = len(infile['eclouds'])
    print(f'len(coati_data): {dataset_length}')
    val_indices_coati = generate_val_indices(dataset_length, val_ratio)

    for i in tqdm(range(dataset_length)):
        # Read data
        ecloud = infile['eclouds'][i]
        raw_tokens = infile['raw_tokens'][i]
        augmented_tokens = infile['augmented_tokens'][i]
        padded_atomic_numbers = np.zeros(600, dtype=np.float32)
        padded_coordinates = np.zeros((600, 3), dtype=np.float32)
        num_atom = 0
        h_pocket = np.random.randn(256).astype(np.float32)
        pocket_exit = False
        
        # Add to appropriate set (train or test)
        if i in val_indices_coati:
            target_data = test_data
        else:
            target_data = train_data
            
        target_data['eclouds'].append(ecloud)
        target_data['raw_tokens'].append(raw_tokens)
        target_data['augmented_tokens'].append(augmented_tokens)
        target_data['padded_atomic_numbers'].append(padded_atomic_numbers)
        target_data['padded_coordinates'].append(padded_coordinates)
        target_data['num_atom'].append(num_atom)
        target_data['h_pocket'].append(h_pocket)
        target_data['pocket_exit'].append(pocket_exit)

# Save combined training set
train_output_path = f'{args.output_dir}/mixed_data_train.h5'
with h5py.File(train_output_path, 'w') as outfile:
    for key in train_data:
        outfile.create_dataset(key, data=np.array(train_data[key]))

# Save combined test set
val_output_path = f'{args.output_dir}/mixed_data_val.h5'
with h5py.File(val_output_path, 'w') as outfile:
    for key in test_data:
        outfile.create_dataset(key, data=np.array(test_data[key]))

# Print statistics
print(f"Total entries: {len(train_data['eclouds'])}")
print(f"CrossDock entries: {len(val_indices_crossdock)} in test, {len(train_data['eclouds']) - len(val_indices_crossdock)} in train")
print(f"Coati entries: {len(val_indices_coati)} in test, {len(train_data['eclouds']) - len(val_indices_coati)} in train")



