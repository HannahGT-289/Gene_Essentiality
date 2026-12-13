"""
Joint training of gene essentiality for C. albicans, S. cerevisiae, S. pombe, and N. crassa
using three inputs together:
  1) DNA embeddings per species (CSV under ``input/dna_embeddings/``)
  2) PPI embeddings per species (CSV under ``input/ppi_embeddings/``)
  3) Ortholog essentiality from ortholog mappings (``input/ortholog_orthofinder/``) and essentiality labels (``input/essential_genes/``)
"""
import os
import random

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "input"
OUTPUT_DIR = SCRIPT_DIR / "output"

# Paths to essentiality CSVs for each species
ESS_DIR = INPUT_DIR / "essential_genes"
CA_ESS_PATH = ESS_DIR / "Ca_essentiality.csv"
SC_ESS_PATH = ESS_DIR / "Sc_essentiality.csv"
SP_ESS_PATH = ESS_DIR / "Sp_essentiality.csv"
NC_ESS_PATH = ESS_DIR / "Nc_essentiality.csv"

# Paths to DNA embedding CSVs for each species
DNA_PATHS = {
    "Ca": INPUT_DIR / "dna_embeddings" / "Ca_dna_emb.csv",
    "Sc": INPUT_DIR / "dna_embeddings" / "Sc_dna_emb.csv",
    "Sp": INPUT_DIR / "dna_embeddings" / "Sp_dna_emb.csv",
    "Nc": INPUT_DIR / "dna_embeddings" / "Nc_dna_emb.csv",
}

#  Paths to ortholog mapping CSVs for each species pair
ORTHOLOG_DIR = INPUT_DIR / "ortholog_orthofinder"
ORTHOLOG_PATHS = {
    ("Ca", "Sc"): ORTHOLOG_DIR / "Ca_ortholog_in_Sc.csv",
    ("Ca", "Sp"): ORTHOLOG_DIR / "Ca_ortholog_in_Sp.csv",
    ("Sc", "Ca"): ORTHOLOG_DIR / "Sc_ortholog_in_Ca.csv",
    ("Sc", "Sp"): ORTHOLOG_DIR / "Sc_ortholog_in_Sp.csv",
    ("Sp", "Ca"): ORTHOLOG_DIR / "Sp_ortholog_in_Ca.csv",
    ("Sp", "Sc"): ORTHOLOG_DIR / "Sp_ortholog_in_Sc.csv",
    ("Ca", "Nc"): ORTHOLOG_DIR / "Ca_ortholog_in_Nc.csv",
    ("Sc", "Nc"): ORTHOLOG_DIR / "Sc_ortholog_in_Nc.csv",
    ("Sp", "Nc"): ORTHOLOG_DIR / "Sp_ortholog_in_Nc.csv",
    ("Nc", "Ca"): ORTHOLOG_DIR / "Nc_ortholog_in_Ca.csv",
    ("Nc", "Sc"): ORTHOLOG_DIR / "Nc_ortholog_in_Sc.csv",
    ("Nc", "Sp"): ORTHOLOG_DIR / "Nc_ortholog_in_Sp.csv",
}

# Paths to FlashPPI PPI embedding CSVs for each species
PPI_EMBED_DIR = INPUT_DIR / "ppi_embeddings"
PPI_FLASHPPI_PATHS = {
    "Ca": PPI_EMBED_DIR / "Ca_ppi_flashppi_emb.csv",
    "Sc": PPI_EMBED_DIR / "Sc_ppi_flashppi_emb.csv",
    "Sp": PPI_EMBED_DIR / "Sp_ppi_flashppi_emb.csv",
    "Nc": PPI_EMBED_DIR / "Nc_ppi_flashppi_emb.csv",
}

# Hyperparameters
SPECIES = ["Ca", "Sc", "Sp", "Nc"]
SEED = 42
DNA_DIM = 4096
PPI_DIM = 128
HIDDEN_DIM = 256
HIDDEN_DIM2 = 16
LEARNING_RATE = 4e-5
WEIGHT_DECAY = 0.05
DROPOUT_RATE = 0.3
BATCH_SIZE = 256
EPOCHS = 500
PATIENCE = 20
DNA_FEATURE_PREFIX = "x"
PPI_FEATURE_PREFIX = "x"
DEVICE = "cpu"


def load_essentiality_simple(path):
    df = pd.read_csv(path)
    if "Essentiality" not in df.columns or "Feature_Name" not in df.columns:
        raise ValueError(f"Missing columns in {path}")
    df["Feature_Name"] = df["Feature_Name"].astype(str).str.strip()
    if df.duplicated(subset=["Feature_Name"]).any():
        dupes = df[df.duplicated(subset=["Feature_Name"], keep=False)]["Feature_Name"].unique().tolist()
        raise ValueError(f"Feature_Name must be unique in {path}. Duplicates: {dupes[:10]}{'...' if len(dupes) > 10 else ''}")
    return dict(zip(df["Feature_Name"], df["Essentiality"]))


def load_ortholog_mapping(path, orth_col="Orthologs_Feature"):
    out = defaultdict(list)
    if not path or not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if orth_col not in df.columns:
        orth_col = df.columns[1]
    if df.empty or any(df[c].isna().any() or not df[c].is_unique for c in ("Feature_Name", orth_col)):
        raise ValueError(f"Expected one-to-one orthologs in {path}")
    for _, row in df.iterrows():
        out[str(row["Feature_Name"]).strip()].append(str(row[orth_col]).strip())
    return dict(out)


def _compute_ortholog_ess(gene, source_sp, target_sp, ortholog_maps, ess_dicts):
    """
    Collapse all mapped ortholog labels for one target species.

    If any mapped ortholog is essential, use 1. If no mapped ortholog is
    essential but at least one has a binary nonessential label, use -1.
    Genes with no mapped ortholog or no binary label stay at 0.
    """

    # self-masking is needed to prevent label leakage from the same species' ortholog channel!!
    if source_sp == target_sp:
        return 0.0
    path = ORTHOLOG_PATHS.get((source_sp, target_sp))
    if not path or not path.exists():
        raise FileNotFoundError(path)
    orth_map = ortholog_maps.get((source_sp, target_sp))
    if orth_map is None:
        orth_map = load_ortholog_mapping(path)
        ortholog_maps[(source_sp, target_sp)] = orth_map
    ess_dict = ess_dicts[target_sp]
    orth_ids = orth_map.get(str(gene).strip(), [])
    vals = [
        ess_dict.get(orth_id)
        for orth_id in orth_ids
        if ess_dict.get(orth_id) in (1, -1)
    ]
    if 1 in vals:
        return 1.0
    if -1 in vals:
        return -1.0
    return 0.0


def build_ortholog_masked(all_genes, gene_to_species, ess_dicts, ortholog_maps):
    """
    One dimension per species: ortholog-derived essentiality signal from that species' gene set.
    For a gene native to species S, the S dimension is masked (0).
    Order of dimensions follows SPECIES: Ca, Sc, Sp, Nc.
    """
    out = {}
    for g in all_genes:
        sp = gene_to_species.get(g)
        if sp is None:
            out[g] = np.zeros(len(SPECIES), dtype=np.float32)
            continue
        dims = []
        for target_sp in SPECIES:
            if sp == target_sp:
                dims.append(0.0)
            else:
                dims.append(float(_compute_ortholog_ess(g, sp, target_sp, ortholog_maps, ess_dicts)))
        out[g] = np.array(dims, dtype=np.float32)
    return out


def load_dna_embeddings_as_dict(path, x_prefix=DNA_FEATURE_PREFIX):
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    x_cols = [c for c in df.columns if c.startswith(x_prefix) and c[len(x_prefix):].replace("_", "").isdigit()]
    if not x_cols:
        x_cols = [c for c in df.columns if c != "Feature_Name"]
    if not x_cols or not all(c.startswith(x_prefix) for c in x_cols):
        raise ValueError(f"DNA embedding columns must start with '{x_prefix}' in {path}")
    values = df[x_cols].to_numpy(dtype=np.float32)
    if not df["Feature_Name"].is_unique or df["Feature_Name"].isna().any() or not np.isfinite(values).all():
        raise ValueError(f"Invalid or duplicate DNA embedding in {path}")
    out = dict(zip(df["Feature_Name"], values))
    return out, x_cols


def load_ppi_embeddings(ppi_path, feature_name_col="Feature_Name"):
    df = pd.read_csv(ppi_path)
    if df.columns[0] != feature_name_col and "gene_id" in df.columns:
        df = df.rename(columns={"gene_id": feature_name_col})
    elif df.columns[0] != feature_name_col:
        df = df.rename(columns={df.columns[0]: feature_name_col})
    feat_cols = [c for c in df.columns if c.startswith(PPI_FEATURE_PREFIX) and c[len(PPI_FEATURE_PREFIX):].replace("_", "").isdigit()]
    if not feat_cols:
        feat_cols = [c for c in df.columns if c != feature_name_col]
    if not feat_cols or not all(c.startswith(PPI_FEATURE_PREFIX) for c in feat_cols):
        raise ValueError(f"PPI columns must start with '{PPI_FEATURE_PREFIX}' in {ppi_path}")
    return df[[feature_name_col] + feat_cols], feat_cols


def load_ppi_by_species(ppi_paths_dict):
    """Load PPI embeddings for each species. Returns dict sp -> (df with Feature_Name + ppi_cols, raw_cols), and ppi_cols_renamed."""
    out = {}
    ppi_cols_global = [f"ppi_{i}" for i in range(PPI_DIM)]
    for sp in SPECIES:
        path = ppi_paths_dict.get(sp)
        if not path or not path.exists():
            raise FileNotFoundError(path)
        df_ppi, feat_cols = load_ppi_embeddings(path)
        if df_ppi.empty or not df_ppi["Feature_Name"].is_unique or not np.isfinite(df_ppi[feat_cols].to_numpy()).all():
            raise ValueError(f"Invalid or duplicate PPI embedding in {path}")
        if len(feat_cols) != PPI_DIM:
            raise ValueError(f"PPI dim mismatch for {sp}: expected {PPI_DIM}, got {len(feat_cols)}")
        out[sp] = (df_ppi, feat_cols)
    return out, ppi_cols_global


class fungal_gene_ess_dataset(Dataset):
    def __init__(self, df, dna_cols, ppi_cols, orth_by_gene):
        self.df = df[["Feature_Name", "y"]].reset_index(drop=True)
        self.dna = np.ascontiguousarray(df[dna_cols], dtype=np.float32)
        self.ppi = np.ascontiguousarray(df[ppi_cols], dtype=np.float32)
        self.orth_by_gene = orth_by_gene

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        g = self.df.at[i, "Feature_Name"]
        dna = self.dna[i]
        orth = self.orth_by_gene[g]
        ppi = self.ppi[i]
        y = np.float32(self.df.at[i, "y"])
        return dna, orth, ppi, y


def collate_batch_ppi(batch):
    dna_list, orth_list, ppi_list, y_list = zip(*batch)
    dna = torch.tensor(np.stack(dna_list), dtype=torch.float32)
    orth = torch.tensor(np.stack(orth_list), dtype=torch.float32)
    ppi = torch.tensor(np.stack(ppi_list), dtype=torch.float32)
    y = torch.tensor(np.stack(y_list), dtype=torch.float32).unsqueeze(1)
    return dna, orth, ppi, y


class multimodal_bilinear(nn.Module):
    """DNA + ortholog + PPI with three bilinear synergy terms."""

    def __init__(self, dna_dim, ppi_dim, orth_dim, hidden_dim, hidden_dim2, dropout_rate):
        super().__init__()
        self.dna_encoder = nn.Sequential(
            nn.LayerNorm(dna_dim),
            nn.Linear(dna_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.ReLU(),
        )
        self.ortholog_encoder = nn.Linear(orth_dim, hidden_dim2)
        self.ppi_encoder = nn.Sequential(
            nn.LayerNorm(ppi_dim),
            nn.Linear(ppi_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.ReLU(),
        )
        self.synergy_ppi_dna = nn.Bilinear(hidden_dim2, hidden_dim2, hidden_dim2)
        self.synergy_ppi_ortholog = nn.Bilinear(hidden_dim2, hidden_dim2, hidden_dim2)
        self.synergy_dna_ortholog = nn.Bilinear(hidden_dim2, hidden_dim2, hidden_dim2)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim2 * 6, hidden_dim2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim2, 1),
        )

    def forward(self, x_dna, x_orth, x_ppi):
        z_dna = self.dna_encoder(x_dna)
        z_ortholog = self.ortholog_encoder(x_orth)
        z_ppi = self.ppi_encoder(x_ppi)
        z_ppi_dna = torch.tanh(self.synergy_ppi_dna(z_ppi, z_dna))
        z_ppi_ortholog = torch.tanh(self.synergy_ppi_ortholog(z_ppi, z_ortholog))
        z_dna_ortholog = torch.tanh(self.synergy_dna_ortholog(z_dna, z_ortholog))
        x = torch.cat((z_dna, z_ortholog, z_ppi, z_ppi_dna, z_ppi_ortholog, z_dna_ortholog), dim=1)
        return self.output_head(x)


def train_joint_four_species(
    train_df,
    dna_cols,
    ppi_cols,
    orth_by_gene,
    orth_dim,
    model_save_path,
    random_state=42,
):
    """
    Split the pooled yeasts and N. crassa separately, then train on their combined training genes.
    Saves best-on-validation weights to model_save_path.
    Returns training stats and validation AUROC/AUPRC on the val split.
    """
    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    is_val = np.zeros(len(train_df), dtype=bool)
    for is_nc in (False, True):
        group = train_df.index[train_df["Species"].eq("Nc") == is_nc]
        _, val = train_test_split(group, test_size=0.2, stratify=train_df.loc[group, "y"],
                                  random_state=random_state)
        is_val[val] = True
    train_df_tr, train_df_val = train_df.loc[~is_val], train_df.loc[is_val]
    train_ds = fungal_gene_ess_dataset(train_df_tr, dna_cols, ppi_cols, orth_by_gene)
    val_ds = fungal_gene_ess_dataset(train_df_val, dna_cols, ppi_cols, orth_by_gene)
    collate_fn = collate_batch_ppi
    model = multimodal_bilinear(DNA_DIM, PPI_DIM, orth_dim, HIDDEN_DIM, HIDDEN_DIM2, DROPOUT_RATE).to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn,
                              generator=torch.Generator().manual_seed(random_state))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_train_loss = 0.0
        for batch in train_loader:
            dna, orth, ppi, y = batch
            dna, orth, ppi, y = dna.to(DEVICE), orth.to(DEVICE), ppi.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(dna, orth, ppi)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_train_loss += loss.item() * len(y)
        avg_train_loss = epoch_train_loss / len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                dna, orth, ppi, y = batch
                dna, orth, ppi, y = dna.to(DEVICE), orth.to(DEVICE), ppi.to(DEVICE), y.to(DEVICE)
                val_loss += criterion(model(dna, orth, ppi), y).item() * len(y)
        v_loss = val_loss / len(val_ds)
        print(f"     Epoch {epoch+1:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {v_loss:.4f}")

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    if not np.isfinite(best_val_loss):
        raise RuntimeError("No finite validation loss was obtained.")
    model.load_state_dict(torch.load(model_save_path, map_location=DEVICE, weights_only=True))
    model.eval()
    val_probs = []
    val_y = []
    with torch.no_grad():
        for batch in val_loader:
            dna, orth, ppi, y = batch
            dna, orth, ppi = dna.to(DEVICE), orth.to(DEVICE), ppi.to(DEVICE)
            val_probs.append(torch.sigmoid(model(dna, orth, ppi)).cpu().numpy().flatten())
            val_y.append(y.numpy().flatten())
    val_probs = np.concatenate(val_probs)
    val_y = np.concatenate(val_y)
    val_auroc = roc_auc_score(val_y, val_probs)
    val_auprc = average_precision_score(val_y, val_probs)

    # Full model checkpoint (state_dict + meta) for downstream use
    torch.save(
        {
            "state_dict": model.state_dict(),
            "orth_dim": orth_dim,
            "dna_dim": DNA_DIM,
            "ppi_dim": PPI_DIM,
            "hidden_dim": HIDDEN_DIM,
            "hidden_dim2": HIDDEN_DIM2,
            "species_order": SPECIES,
        },
        model_save_path.with_suffix(".full.pt"),
    )

    return avg_train_loss, best_val_loss, val_auroc, val_auprc


def load_input_data():
    """Load essentiality labels, DNA embeddings, and PPI tables for Ca, Sc, Sp, and Nc."""
    print("Loading essentiality...")
    ca_ess = load_essentiality_simple(CA_ESS_PATH)
    sc_ess = load_essentiality_simple(SC_ESS_PATH)
    sp_ess = load_essentiality_simple(SP_ESS_PATH)
    nc_ess = load_essentiality_simple(NC_ESS_PATH)
    ess_dicts = {"Ca": ca_ess, "Sc": sc_ess, "Sp": sp_ess, "Nc": nc_ess}

    print("Loading DNA embeddings...")
    dna_dicts = {}
    dna_cols = None
    for sp in SPECIES:
        emb, cols = load_dna_embeddings_as_dict(DNA_PATHS[sp])
        if len(cols) != DNA_DIM:
            raise ValueError(f"DNA dim mismatch for {sp}: expected {DNA_DIM}, got {len(cols)}")
        dna_dicts[sp] = (emb, [f"dna_{i}" for i in range(len(cols))])
        if dna_cols is None:
            dna_cols = dna_dicts[sp][1]

    # create one row with gene_name, dna embedding, and label y for each species
    def build_labeled_dna_table(species):
        ess = ess_dicts[species]
        emb, cols = dna_dicts[species]
        genes = [g for g in emb if ess.get(g) in (1, -1)]
        if species != "Nc":
            genes.sort()
        df = pd.DataFrame(np.stack([emb[g] for g in genes]), columns=cols)
        df.insert(0, "Feature_Name", genes)
        df["y"] = [float(ess[g] == 1) for g in genes]
        df["Species"] = species
        return df

    def add_ppi_to_species_dfs(base_dfs, ppi_by_species, ppi_cols_renamed):
        """Left-merge PPI per species; missing genes get zero PPI vector."""
        out = {}
        for sp in SPECIES:
            df = base_dfs[sp].copy()
            ppi_df, raw_cols = ppi_by_species.get(sp, (None, None))
            rename = dict(zip(raw_cols, ppi_cols_renamed))
            ppi_df = ppi_df.rename(columns=rename)
            df = df.merge(ppi_df[["Feature_Name"] + ppi_cols_renamed], on="Feature_Name", how="left")
            df[ppi_cols_renamed] = df[ppi_cols_renamed].fillna(0.0)
            out[sp] = df
        return out

    species_dna_label_dfs = {sp: build_labeled_dna_table(sp) for sp in SPECIES}
    gene_to_species = {}
    for sp in SPECIES:
        for g in species_dna_label_dfs[sp]["Feature_Name"].tolist():
            if g in gene_to_species:
                raise ValueError(f"Duplicate gene identifier across species: {g}")
            gene_to_species[g] = sp

    print("Loading FlashPPI PPI embeddings...")
    ppi_by_species, ppi_cols_global = load_ppi_by_species(PPI_FLASHPPI_PATHS)
    species_dfs = add_ppi_to_species_dfs(species_dna_label_dfs, ppi_by_species, ppi_cols_global)

    return ess_dicts, species_dfs, gene_to_species, dna_cols, ppi_cols_global


def run_model_pretrain(ess_dicts, species_dfs, gene_to_species, dna_cols, ppi_cols_global):
    """Pool Ca, Sc, Sp and Nc, masking the gene's own species in the four ortholog inputs."""
    ortholog_maps = {}
    train_df = pd.concat([species_dfs[s] for s in SPECIES], ignore_index=True)
    all_genes = train_df["Feature_Name"].tolist()
    orth_by_gene = build_ortholog_masked(all_genes, gene_to_species, ess_dicts, ortholog_maps)

    model_path = OUTPUT_DIR / "joint_four_species_dna_flashppi_orth4_masked.pth"
    print("\n" + "=" * 60)
    print(" Joint 4-species training (DNA + FlashPPI + ortholog[4], self-species masked) ".center(60, "="))
    print("=" * 60)
    print(f"  Pooled genes: {len(train_df)}  |  Train/val split: 80%/20% (stratified)  |  No test set")
    print(f"  Saving best val checkpoint to: {model_path}")
    print(f"  Full checkpoint (state_dict + meta): {model_path.with_suffix('.full.pt')}")

    tr_loss, val_loss, val_auroc, val_auprc = train_joint_four_species(
        train_df,
        dna_cols,
        ppi_cols_global,
        orth_by_gene,
        orth_dim=len(SPECIES),
        model_save_path=model_path,
        random_state=SEED,
    )
    print("\n" + "-" * 60)
    print(f"  Best validation loss: {val_loss:.4f}")
    print(f"  Validation AUROC: {val_auroc:.4f}  |  AUPRC: {val_auprc:.4f}")
    print(f"  Done. Model weights: {model_path}")
    print("-" * 60)

    summary_path = OUTPUT_DIR / "joint_four_species_train_val_summary.csv"
    pd.DataFrame(
        [
            {
                "Train_Species": "+".join(SPECIES),
                "Val_fraction": 0.2,
                "Train_Loss_last": tr_loss,
                "Val_Loss_best": val_loss,
                "Val_AUROC": val_auroc,
                "Val_AUPRC": val_auprc,
                "Model_path": model_path.name,
                "Full_checkpoint": model_path.with_suffix(".full.pt").name,
            }
        ]
    ).to_csv(summary_path, index=False)
    print(f"  Summary CSV: {summary_path}")


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {DEVICE}")
    print("Output directory:", OUTPUT_DIR)

    ess_dicts, species_dfs, gene_to_species, dna_cols, ppi_cols_global = load_input_data()
    run_model_pretrain(
        ess_dicts, species_dfs, gene_to_species, dna_cols, ppi_cols_global
    )


if __name__ == "__main__":
    main()
