<div align=center>
<img src="./configs/figs/ecloudgen_legend_color_green.png" width="90%" height="90%" alt="TOC" align=center />
</div>


ECloudGen
=======

<img src='./configs/figs/liglava.gif' width='30%'/> <img src='./configs/figs/pkt_lig.gif' width='30%'/> <img src='./configs/figs/ligink.gif' width='30%'/>

This figure represent: Electron Clouds; Protein-Ligand Interactions; Latent Diffusion Process

## Environment 

### Install via conda yaml file (cuda 12.1)

```python
conda env create -f ecloudgen_env.yml
conda activate ecloudgen 
```

### Install manually 

This environment has been successfully tested on CUDA==12.1

```
# recommend using numpy<2
mamba create -n ecloudgen pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=12.1 plyfile pyg rdkit biopython easydict jupyter ipykernel lmdb mamba moleculekit openbabel scikit-learn scipy omegaconf einops accelerate h5py wandb xtb ignite gpytorch altair -c pytorch -c nvidia -c pyg -c conda-forge -c acellera

conda activate ecloudgen

# optional 
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.2.0+cu121.html 
```

## Data 

### ECloudDiff dataset preparation. 

You can download the raw data as provided in [ResGen](https://github.com/HaotianZhangAI4Science/ResGen). You can also download the processed protein-ligand pair from the [this link](https://drive.google.com/drive/folders/1CzwxmTpjbrt83z_wBzcQncq84OVDPurM). 

Note: [index.pkl](https://github.com/HaotianZhangAI4Science/ResGen/tree/main/data/crossdocked_pocket10),  [split_by_name.pt](https://github.com/HaotianZhangAI4Science/ResGen/tree/main/data). are automatically downloaded with the SurfGen code.  index.pkl saves the information of each protein-ligand pair, while split_by_name.pt save the train-test split of the dataset.

```shell
tar -xzvf crossdocked_pocket10.tar.gz
# Then follow the ./dataset/readme.md for processing protein-ligand dataset from scratch. 
```

```shell
# modify the data path at generate_pktlig_data.py
# process small data for understanding training process
python 01_dataset/generate_pktlig_data.py --mode train --end 1000 --processor 12
python 01_dataset/generate_pktlig_data.py --mode valid --end 200 --processor 12

# process full data for training 
python 01_dataset/generate_pktlig_data.py --mode train --processor 12
python 01_dataset/generate_pktlig_data.py --mode valid --processor 12
```

For storage estimation, 1000 protein-ligand pairs with h5 format occupy 597 M space. The `generate_pktlig_data.py` firstly saves .npy file separately at the cache path, followed by fusing them into the single h5 file for fast training. You will get `success_indexs.ply`, `cache directory`, and `xxx.h5` file as the output. 

**A common problem of generate_pktlig_data.py is that you do not properly set the xtb command path.** 

### Prepare data for **ECloudDecipher** from smiles txt or crossdock
You can download the raw data or processed data from the [this link](https://drive.google.com/drive/folders/1CzwxmTpjbrt83z_wBzcQncq84OVDPurM). 

```
# prepare the ecloud from smiles info 
python 02_generate_ligecloud_data.py --smiles data/demo.smi --output data/ecloud_decipher.h5 --num_workers 8

# after obtaining the ecloud, tokenize the corresponding smiles
python 02_tokenize.py --data data/ecloud_decipher.h5

# prepare the ecloud from crossdock
python 02_generate_crossdock_data.py --crossdock_dir data/crossdocked_pocket10/ --output data/ecloud_decipher_crossdock.h5 --num_workers 8

# get train and val dataset
python 02_merge_data.py
```

## Generation 

You can download the [pretrained checkpoints](https://zenodo.org/records/14935431), and put them in the `ECloudGen/model_ckpts` .

<div align=center>
<img src="./configs/figs/ECloudGen.png" width="90%" height="90%" alt="TOC" align=center />
</div>


```shell
# modify the data path and batch_size in the ./configs/eclouddiff.yml 
python generate_from_pdb.py --pdb_file pdb_file ./play_around/peptide_example/7ux5_protein.pdb --lig_file ./play_around/peptide_example/7ux5_peptide.sdf --outputs_dir results
```

Generate from ECloud, which can be sampled from the ECloudDiff module or derived from hit ligands, with or without protein pocket constraints.

```shell
# without pocket
python generate_from_ecloud.py --input_data play_around/example/BRD4_gen_ecloud.npy --model model_ckpts/ecloudgen_decipher_ckpt --num_gen 100 --batch_size 32 --noise 0.6 --output output/test_no_pocket.sdf

# with pocket
python generate_from_ecloud.py --input_data play_around/example/demo_with_pocket.h5 --model model_ckpts/ecloudgen_decipher_ckpt --num_gen 100 --batch_size 32 --noise 0.6 --output output/test_with_pocket.sdf --with_pocket
```

## Optimization 

The model-agnostic optimizer can be found at `ECloudGen/play_around/model_agnostic_optimizer.ipynb`

## Training 

The training process is released as train.py, the following command is an example of how to train a model.

```shell
# modify the data path and batch_size in the ./configs/eclouddiff.yml 
python train_eclouddiff.py 
python train_eclouddecipher.py
```


