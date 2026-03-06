"""PP grafting monomer Graph CGAN (WGAN-GP) training script.

This script implements three core modules:
1) ConditionEncoder: 11D -> 64D (2-layer MLP)
2) Generator: official TorchDrug GCGAN backbone, conditioned on [z, cond]
3) Discriminator: 3-layer GCN + condition fusion MLP for realness/condition score

Data paths (default):
- SMILES CSV: pp_grafting_monomers_final.csv
- condition tensor: conditions_final.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

try:
    from torchdrug import data, layers
    from torchdrug.models import GCGAN
except ImportError as exc:  # pragma: no cover - env dependent
    raise ImportError(
        "This script requires torchdrug. Please install torchdrug first."
    ) from exc


@dataclass
class TrainConfig:
    smiles_csv: str = "pp_grafting_monomers_final.csv"
    conditions_pt: str = "conditions_final.pt"
    batch_size: int = 32
    epochs: int = 100
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.9
    z_dim: int = 64
    cond_dim: int = 11
    cond_hidden_dim: int = 64
    num_critic: int = 5
    gp_lambda: float = 10.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir: str = "checkpoints"


class ConditionEncoder(nn.Module):
    """2-layer MLP that encodes 11D condition vector into 64D embedding."""

    def __init__(self, input_dim: int = 11, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, cond: Tensor) -> Tensor:
        return self.net(cond)


class PPGraftingDataset(Dataset):
    """Dataset reading SMILES + condition tensor for conditional generation."""

    def __init__(self, smiles_csv: str, conditions_pt: str):
        csv_path = Path(smiles_csv)
        cond_path = Path(conditions_pt)
        if not csv_path.exists():
            raise FileNotFoundError(f"SMILES CSV not found: {csv_path}")
        if not cond_path.exists():
            raise FileNotFoundError(f"Condition PT not found: {cond_path}")

        df = pd.read_csv(csv_path)
        if "smiles" not in df.columns:
            raise ValueError("CSV must contain a 'smiles' column")

        conditions = torch.load(cond_path)
        if not isinstance(conditions, torch.Tensor):
            conditions = torch.tensor(conditions, dtype=torch.float32)
        if len(df) != conditions.size(0):
            raise ValueError(
                f"Length mismatch: {len(df)} smiles rows vs {conditions.size(0)} conditions"
            )

        self.smiles: List[str] = df["smiles"].astype(str).tolist()
        self.conditions: Tensor = conditions.float()

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> Tuple[data.Molecule, Tensor]:
        mol = data.Molecule.from_smiles(self.smiles[idx])
        cond = self.conditions[idx]
        return mol, cond


class Generator(nn.Module):
    """TorchDrug GCGAN generator conditioned by encoded condition vector."""

    def __init__(self, z_dim: int = 64, cond_emb_dim: int = 64):
        super().__init__()
        self.input_dim = z_dim + cond_emb_dim
        # Official TorchDrug GCGAN graph generator backbone.
        self.gcgan = GCGAN(
            input_dim=self.input_dim,
            hidden_dims=[256, 256, 256],
            num_relation=4,
        )

    def forward(self, z: Tensor, cond_emb: Tensor):
        latent = torch.cat([z, cond_emb], dim=-1)
        return self.gcgan(latent)


class Discriminator(nn.Module):
    """3-layer GCN + condition fusion MLP to score authenticity and condition match."""

    def __init__(self, cond_emb_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.gcn1 = layers.GraphConv(input_dim=None, output_dim=hidden_dim)
        self.gcn2 = layers.GraphConv(input_dim=hidden_dim, output_dim=hidden_dim)
        self.gcn3 = layers.GraphConv(input_dim=hidden_dim, output_dim=hidden_dim)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim + cond_emb_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, graph, cond_emb: Tensor) -> Tensor:
        node_feat = graph.node_feature.float()
        h = F.leaky_relu(self.gcn1(graph, node_feat), 0.2)
        h = F.leaky_relu(self.gcn2(graph, h), 0.2)
        h = F.leaky_relu(self.gcn3(graph, h), 0.2)

        graph_feat = graph.mean(h)
        fused = torch.cat([graph_feat, cond_emb], dim=-1)
        score = self.head(fused)
        return score.squeeze(-1)


def collate_fn(batch):
    mols, conds = zip(*batch)
    graph = data.Graph.pack(mols)
    cond = torch.stack(conds, dim=0)
    return graph, cond


def gradient_penalty(discriminator: nn.Module, real_graph, fake_graph, cond_emb: Tensor, device: str) -> Tensor:
    # Approximate interpolation in feature space by mixing graph-level representations.
    # For strict graph interpolation, custom differentiable graph mixing is required.
    alpha = torch.rand(cond_emb.size(0), 1, device=device)

    real_score = discriminator(real_graph, cond_emb)
    fake_score = discriminator(fake_graph, cond_emb)
    interp_score = alpha.squeeze(-1) * real_score + (1 - alpha.squeeze(-1)) * fake_score

    grad_outputs = torch.ones_like(interp_score)
    grads = torch.autograd.grad(
        outputs=interp_score,
        inputs=cond_emb,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return gp


def to_device_graph(graph, device: str):
    return graph.to(device)


def train_step(
    generator: Generator,
    discriminator: Discriminator,
    cond_encoder: ConditionEncoder,
    batch,
    opt_g,
    opt_d,
    cfg: TrainConfig,
) -> Dict[str, float]:
    real_graph, cond = batch
    cond = cond.to(cfg.device)
    real_graph = to_device_graph(real_graph, cfg.device)

    for _ in range(cfg.num_critic):
        opt_d.zero_grad(set_to_none=True)
        cond_emb = cond_encoder(cond)

        z = torch.randn(cond.size(0), cfg.z_dim, device=cfg.device)
        with torch.no_grad():
            fake_graph = generator(z, cond_emb)

        real_score = discriminator(real_graph, cond_emb)
        fake_score = discriminator(fake_graph, cond_emb)
        d_loss = fake_score.mean() - real_score.mean()
        gp = gradient_penalty(discriminator, real_graph, fake_graph, cond_emb, cfg.device)
        loss_d_total = d_loss + cfg.gp_lambda * gp
        loss_d_total.backward()
        opt_d.step()

    opt_g.zero_grad(set_to_none=True)
    cond_emb = cond_encoder(cond)
    z = torch.randn(cond.size(0), cfg.z_dim, device=cfg.device)
    fake_graph = generator(z, cond_emb)
    fake_score = discriminator(fake_graph, cond_emb)
    g_loss = -fake_score.mean()
    g_loss.backward()
    opt_g.step()

    return {
        "d_loss": float(d_loss.detach().cpu()),
        "g_loss": float(g_loss.detach().cpu()),
        "gp": float(gp.detach().cpu()),
    }


def train(cfg: TrainConfig):
    dataset = PPGraftingDataset(cfg.smiles_csv, cfg.conditions_pt)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    cond_encoder = ConditionEncoder(
        input_dim=cfg.cond_dim,
        output_dim=cfg.cond_hidden_dim,
    ).to(cfg.device)
    generator = Generator(z_dim=cfg.z_dim, cond_emb_dim=cfg.cond_hidden_dim).to(cfg.device)
    discriminator = Discriminator(cond_emb_dim=cfg.cond_hidden_dim).to(cfg.device)

    opt_g = torch.optim.Adam(
        list(generator.parameters()) + list(cond_encoder.parameters()),
        lr=cfg.lr_g,
        betas=(cfg.beta1, cfg.beta2),
    )
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, cfg.beta2))

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        metrics_epoch = {"d_loss": 0.0, "g_loss": 0.0, "gp": 0.0}
        for i, batch in enumerate(loader, start=1):
            metrics = train_step(generator, discriminator, cond_encoder, batch, opt_g, opt_d, cfg)
            for k in metrics_epoch:
                metrics_epoch[k] += metrics[k]

            if i % 20 == 0:
                print(
                    f"[Epoch {epoch}/{cfg.epochs}] [Iter {i}/{len(loader)}] "
                    f"D: {metrics['d_loss']:.4f} G: {metrics['g_loss']:.4f} GP: {metrics['gp']:.4f}"
                )

        n = max(1, len(loader))
        print(
            f"==> Epoch {epoch}: "
            f"D={metrics_epoch['d_loss']/n:.4f}, "
            f"G={metrics_epoch['g_loss']/n:.4f}, "
            f"GP={metrics_epoch['gp']/n:.4f}"
        )

        torch.save(
            {
                "epoch": epoch,
                "cond_encoder": cond_encoder.state_dict(),
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "cfg": vars(cfg),
            },
            save_dir / f"pp_graph_cgan_epoch_{epoch}.pt",
        )


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="PP Graph CGAN (WGAN-GP) trainer")
    parser.add_argument("--smiles_csv", type=str, default="pp_grafting_monomers_final.csv")
    parser.add_argument("--conditions_pt", type=str, default="conditions_final.pt")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr_g", type=float, default=1e-4)
    parser.add_argument("--lr_d", type=float, default=1e-4)
    parser.add_argument("--z_dim", type=int, default=64)
    parser.add_argument("--num_critic", type=int, default=5)
    parser.add_argument("--gp_lambda", type=float, default=10.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    return TrainConfig(
        smiles_csv=args.smiles_csv,
        conditions_pt=args.conditions_pt,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        z_dim=args.z_dim,
        num_critic=args.num_critic,
        gp_lambda=args.gp_lambda,
        device=args.device,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    config = parse_args()
    train(config)
