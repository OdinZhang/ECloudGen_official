import sys
sys.path.append('..')
import os
import pickle
import numpy as np
from tqdm import tqdm
import h5py
from models.ECloudDecipher.models.encoding.tokenizers.trie_tokenizer import TrieTokenizer
from models.ECloudDecipher.models.encoding.tokenizers import get_vocab
from rdkit import Chem
from rdkit import rdBase
from rdkit import RDLogger
from utils.chem import gen_geom_with_rdkit, set_mol_position
from ecloud_utils.xtb_density import CDCalculator, interplot_ecloud
from moleculekit.util import uniformRandomRotation
from ecloud_utils.grid import rotate, BuildGridCenters, generate_sigmas
import multiprocessing
import argparse
# 禁用所有RDKit日志（包括错误和警告）
RDLogger.DisableLog('rdApp.*')
def sdf_to_smiles(sdf_file):
    # 读取SDF文件
    suppl = Chem.SDMolSupplier(sdf_file, removeHs=False)
    smiles_list = []
    for mol in suppl:
        if mol is not None:  # 确保分子读取成功
            # 转换为SMILES
            smiles = Chem.MolToSmiles(mol)
            return smiles, mol
    return None, None
            # smiles_list.append(smiles)
    # return smiles_list[0]
def protocol(mode=32):
    '''
    Define the grid grid_protocol, including grid size, resolution, and grid centers
        grid size: 32 or 64
        resolution: 0.5 or 0.2
        grid centers: the center of the grid
    Input:
        mode: grid mode, 32 or 64
    Output:
        {'grids':grids, 'N':N}
    '''
    size = mode
    N = [size, size, size]
    if mode == 32:
        resolution = 0.5
        llc = (np.zeros(3) - float(size * resolution / 2)) + resolution / 2
        grids = BuildGridCenters(llc, N, resolution)
    elif mode == 64:
        resolution = 0.2
        llc = (np.zeros(3) - float(size * resolution / 2)) + resolution / 2
        grids = BuildGridCenters(llc, N, resolution)
    
    return {'grids':grids, 'N':N}
def get_lig_ecloud(lig_mol, grid_protocol):
    calculater = CDCalculator(xtb_command='xtb')
    lig_coords = lig_mol.GetConformer().GetPositions()
    lig_center = lig_coords.mean(axis=0)
    lig_grids = grid_protocol['grids'] + lig_center
    rrot = uniformRandomRotation()  # Rotation
    lig_coords = rotate(lig_coords, rrot, center=lig_center)
    rotated_lig_mol = set_mol_position(lig_mol, lig_coords)
    lig_ecloud = calculater.calculate(rotated_lig_mol)
    lig_density = interplot_ecloud(lig_ecloud, lig_grids.transpose(3, 0, 1, 2)).reshape(grid_protocol['N'])
    return  lig_density


def worker(index):
    pocket_fn, ligand_fn, _, rmsd_str = index
    if pocket_fn is None: return None, None, None, None, None, None
    ligand_smile, ligand_mol = sdf_to_smiles(os.path.join(args.crossdock_dir, ligand_fn))
    if ligand_smile is None: return None, None, None, None, None, None
    try:
        raw = "[SMILES]" + ligand_smile + "[STOP]"
        aug = "[CLIP][UNK][SMILES][SUFFIX][MIDDLE]" + ligand_smile + "[STOP]"
        raw_token = tokenizer.tokenize_text(raw, pad=True)
        augmented_token = tokenizer.tokenize_text(aug, pad=True)

        pocket_fn = os.path.join(args.crossdock_dir, pocket_fn)
        rdkit_mol = Chem.MolFromPDBFile(pocket_fn, removeHs=False, sanitize=False)
        atomic_numbers = []
        coordinates = []
        for atom in rdkit_mol.GetAtoms():
            atomic_num = atom.GetAtomicNum()  
            pos = rdkit_mol.GetConformer().GetAtomPosition(atom.GetIdx())
            atomic_numbers.append(atomic_num)
            coordinates.append([pos.x, pos.y, pos.z])
        atomic_numbers = np.array(atomic_numbers, dtype=np.uint8)
        coordinates = np.array(coordinates, dtype=np.float32)
        if len(atomic_numbers) > 600:
            return None, None, None, None, None, None
        padded_atomic_numbers = np.zeros((600), dtype=np.uint8)
        padded_coordinates = np.zeros((600, 3), dtype=np.float32)
        num_atom = len(atomic_numbers)
        padded_atomic_numbers[:num_atom] = atomic_numbers
        padded_coordinates[:num_atom] = coordinates

        ligand_density = get_lig_ecloud(ligand_mol, grid_protocol=protocol(32))
        lig_density = ligand_density.astype(np.float32)

        return raw_token, augmented_token, padded_atomic_numbers, padded_coordinates, num_atom, lig_density
    except:
        return None, None, None, None, None, None


def process_crossdock_parallel(indexes, num_workers=8):
    raw_token_list = []
    augmented_token_list = []
    atomic_numbers_list = []
    coordinates_list = []
    num_atom_list = []
    ecloud_list = []

    with multiprocessing.Pool(processes=num_workers) as pool:
        results = list(tqdm(pool.imap(worker, indexes), total=len(indexes)))

    # Collect successful results
    for raw_token, augmented_token, padded_atomic_numbers, padded_coordinates, num_atom, ecloud in results:
        if ecloud is not None:
            raw_token_list.append(raw_token)
            augmented_token_list.append(augmented_token)
            atomic_numbers_list.append(padded_atomic_numbers)
            coordinates_list.append(padded_coordinates)
            num_atom_list.append(num_atom)
            ecloud_list.append(ecloud)

    return raw_token_list, augmented_token_list, atomic_numbers_list, coordinates_list, num_atom_list, ecloud_list


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--crossdock_dir', type=str, default='data/crossdocked_pocket10')
    args.add_argument('--output', type=str, default='data/ecloud_decipher_crossdock.h5')
    args.add_argument('--num_workers', type=int, default=36)
    args = args.parse_args()

    index_path = os.path.join(args.crossdock_dir, 'index.pkl')
    with open(index_path, 'rb') as f:
        indexes = pickle.load(f)
    indexes=indexes[:800]

    print('data len: ', len(indexes))
    tokenizer = TrieTokenizer(n_seq=64, **get_vocab("mar"))
    raw_token_list, augmented_token_list, atomic_numbers_list, coordinates_list, num_atom_list, ecloud_list = process_crossdock_parallel(indexes, num_workers=args.num_workers)

    with h5py.File(args.output, 'w') as f:
        f.create_dataset("raw_tokens", data=np.array(raw_token_list))
        f.create_dataset("augmented_tokens", data=np.array(augmented_token_list)) 
        f.create_dataset("padded_atomic_numbers", data=np.array(atomic_numbers_list))
        f.create_dataset("padded_coordinates", data=np.array(coordinates_list))
        f.create_dataset("num_atom", data=np.array(num_atom_list))
        f.create_dataset("eclouds", data=np.array(ecloud_list))

    print(f"Successfully saved {len(ecloud_list)} processed molecules to {args.output}")