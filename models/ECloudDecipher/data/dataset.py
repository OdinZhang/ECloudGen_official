"""
loads data used for training COATI.

c.f. make_cache. which does a lot of aggs. 
"""
import os
import torch
from torch.utils.data import Dataset
from torch.utils.data.datapipes.iter import Shuffler
import h5py




class ecloud_dataset(Dataset):
    def __init__(
        self,
        data_dir = ''
    ):
        super().__init__()
        self.data_dir = data_dir
        if self.data_dir.endswith('.pt'):
            self.f = torch.load(self.data_dir)
        else:
            self.f = h5py.File(self.data_dir, 'r')
        self.summary = {"dataset_type": "ecloud", 
                        "fields": ['raw_tokens', 'augmented_tokens', 'padded_atomic_numbers', 'padded_coordinates', 'num_atom', 'eclouds', 'h_pocket', 'pocket_exit']}

    def __len__(self):
        return len(self.f['eclouds']) 
    
    def __getitem__(self, i):
        eclouds = self.f['eclouds'][i]
        raw_tokens = self.f['raw_tokens'][i]
        augmented_tokens = self.f['augmented_tokens'][i]
        padded_atomic_numbers = self.f['padded_atomic_numbers'][i]
        padded_coordinates = self.f['padded_coordinates'][i]
        num_atom = self.f['num_atom'][i]
        h_pocket = self.f['h_pocket'][i]
        pocket_exit = self.f['pocket_exit'][i]
        return {'eclouds': eclouds, 'raw_tokens': raw_tokens, \
                'augmented_tokens': augmented_tokens, 'padded_atomic_numbers': padded_atomic_numbers, \
                'padded_coordinates': padded_coordinates, 'num_atom': num_atom, \
                'h_pocket': h_pocket, 'pocket_exit': pocket_exit}

