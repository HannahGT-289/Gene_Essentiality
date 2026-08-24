# Gene Essentiality

Scripts, input data, trained model checkpoints, and example outputs for fungal gene essentiality prediction associated with the Liao 2026 manuscript.

This repository contains a two-stage PyTorch workflow:

1. Jointly pretrain a multimodal gene essentiality model on *Candida albicans* (Ca), *Saccharomyces cerevisiae* (Sc), and *Schizosaccharomyces pombe* (Sp).
2. Fine-tune the pretrained model on *Aspergillus fumigatus* A1163 and generate essentiality probabilities for all A1163 genes with DNA embeddings.

The model combines three feature sources:

- DNA embeddings
- protein-protein interaction (PPI) embeddings
- ortholog-derived essentiality signals

## Repository Structure

```text
.
|-- model_pretrain_ca_sc_sp/
|   |-- run_model_pretrain.py
|   |-- input/
|   |   |-- dna_embeddings/
|   |   |-- essential_genes/
|   |   |-- ortholog_orthofinder/
|   |   `-- ppi_embeddings/
|   `-- output/
|       |-- joint_three_species_dna_flashppi_orth3_masked.pth
|       |-- joint_three_species_dna_flashppi_orth3_masked.full.pt
|       `-- joint_three_species_train_val_summary.csv
|-- finetune_afumigatus_a1163/
|   |-- run_finetune_af_a1163.py
|   |-- input/
|   |   |-- dna_embeddings/
|   |   |-- essential_genes/
|   |   |-- ortholog_orthofinder/
|   |   `-- ppi_embeddings/
|   |-- output/
|   |   |-- afumigatus_from_joint_best_val.pth
|   |   |-- afumigatus_from_joint_best_val.full.pt
|   |   |-- afumigatus_train_val_summary.csv
|   |   `-- afumigatus_all_gene_probabilities.csv
|   `-- veupathdb-file-download/
|-- LICENSE
`-- README.md
```

## Data

The repository includes the input files used by the scripts:

- essentiality labels in `input/essential_genes/`
- DNA embedding CSV files in `input/dna_embeddings/`
- PPI embedding CSV files in `input/ppi_embeddings/`
- OrthoFinder-derived ortholog mappings in `input/ortholog_orthofinder/`

The *A. fumigatus* folder also includes downloaded reference files from VEuPathDB/FungiDB in `veupathdb-file-download/`.

Large data and model files are tracked with Git LFS. If files appear as small pointer files after cloning, install Git LFS and pull the large files:

```bash
git lfs install
git lfs pull
```

## Requirements

The scripts require Python 3 and the following Python packages:

- `numpy`
- `pandas`
- `scikit-learn`
- `torch`
- `openpyxl` if using Excel-format essentiality labels

Install the core dependencies with:

```bash
pip install numpy pandas scikit-learn torch openpyxl
```

PyTorch will use CUDA when available, Apple Silicon MPS when available, and CPU otherwise.

## Usage

Run commands from the repository root.

### 1. Pretrain the Ca/Sc/Sp model

```bash
python model_pretrain_ca_sc_sp/run_model_pretrain.py
```

This script:

- loads Ca, Sc, and Sp essentiality labels
- loads DNA and FlashPPI embeddings
- builds ortholog-derived essentiality features with self-species masking
- trains an 80/20 stratified train/validation split
- saves the best validation checkpoint and a training summary

Main outputs:

```text
model_pretrain_ca_sc_sp/output/joint_three_species_dna_flashppi_orth3_masked.pth
model_pretrain_ca_sc_sp/output/joint_three_species_dna_flashppi_orth3_masked.full.pt
model_pretrain_ca_sc_sp/output/joint_three_species_train_val_summary.csv
```

### 2. Fine-tune on A. fumigatus A1163

```bash
python finetune_afumigatus_a1163/run_finetune_af_a1163.py
```

This script:

- loads the pretrained Ca/Sc/Sp checkpoint from `model_pretrain_ca_sc_sp/output/`
- loads A1163 labels, DNA embeddings, PPI embeddings, and Af-to-Ca/Sc/Sp ortholog mappings
- fine-tunes the model on labeled A1163 genes
- scores all A1163 genes with DNA embeddings
- saves fine-tuned checkpoints, validation metrics, and gene-level probabilities

Main outputs:

```text
finetune_afumigatus_a1163/output/afumigatus_from_joint_best_val.pth
finetune_afumigatus_a1163/output/afumigatus_from_joint_best_val.full.pt
finetune_afumigatus_a1163/output/afumigatus_train_val_summary.csv
finetune_afumigatus_a1163/output/afumigatus_all_gene_probabilities.csv
```

The probability file contains:

- `Feature_Name`: A1163 gene identifier
- `y_prob`: predicted probability of essentiality
- `used_in_finetuning`: whether the gene was used in the train or validation split, when labeled
- `Essentiality`: known label where available

## Model Overview

Both scripts define the same multimodal neural network architecture. The model encodes DNA embeddings, PPI embeddings, and ortholog essentiality features separately, then combines them with bilinear interaction terms before producing a single essentiality logit.

Default training settings include:

- DNA embedding dimension: `4096`
- PPI embedding dimension: `128`
- hidden dimensions: `256` and `16`
- learning rate: `4e-5`
- weight decay: `0.05`
- dropout: `0.3`
- maximum epochs: `500`
- early-stopping patience: `20`

## Notes

- The pretraining script expects binary essentiality labels encoded as `1` for essential and `-1` for nonessential.
- Missing PPI embeddings are filled with zero vectors.
- Ortholog-derived features use `1` if any mapped ortholog is essential, `-1` if mapped binary labels are only nonessential, and `0` when no usable mapped label is available.
- The fine-tuning script requires the pretrained checkpoint in `model_pretrain_ca_sc_sp/output/`.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
