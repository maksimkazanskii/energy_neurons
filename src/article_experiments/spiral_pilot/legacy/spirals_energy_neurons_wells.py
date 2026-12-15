
#!/usr/bin/env python3
"""
Two Spirals: Gaussian-energy neurons, Hebbian plasticity,
backpropagation, and residual energy mixing.

Local energy:
    E_i(z) = kappa*z^2/2
             - sum_j w_ij exp(-(z-c_ij)^2/(2*sigma^2))

Conditioned energy:
    E_i(z | u) = E_i(z) + gamma*(z-u)^2/2

Hebbian update:
    w <- (1-decay)*w
         + eta*phi(u)*((1-rho)*phi(z_cond)+rho*phi(u))

Residual output:
    h = (1-alpha)*u + alpha*z

The coupled model adds:
    -0.5*z^T J z

Dependencies: numpy, torch, matplotlib.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_spirals(n_per_class=500, turns=2.0,
                 noise=0.08, seed=0):
    rng = np.random.default_rng(seed)

    t = np.linspace(0.15, 1.0, n_per_class)
    angle = 2 * np.pi * turns * t
    r = 1.5 * t

    a = np.stack([
        r * np.cos(angle),
        r * np.sin(angle)
    ], axis=1)

    b = -a

    x = np.concatenate([a, b])
    x += rng.normal(0, noise, (2*n_per_class, 2))

    y = np.repeat([0, 1], n_per_class)

    p = rng.permutation(len(y))

    return (
        torch.tensor(x[p], dtype=torch.float32),
        torch.tensor(y[p], dtype=torch.long)
    )


class GaussianEnergyBank(nn.Module):
    """
    N scalar Gaussian-energy neurons.

    Gaussian centers and strengths are buffers,
    updated through local Hebbian plasticity.
    """

    def __init__(
            self,
            n,
            sigma=0.2,
            kappa=0.12,
            gamma=1.2,
            eta=0.035,
            decay=0.0,
            rho=0.95,
            novelty=1.5,
            max_basis=64,
            initial_weight=0.05
    ):
        super().__init__()

        self.n = n
        self.sigma = sigma
        self.kappa = kappa
        self.gamma = gamma
        self.eta = eta
        self.decay = decay
        self.rho = rho
        self.novelty = novelty
        self.max_basis = max_basis
        self.initial_weight = initial_weight

        self.register_buffer(
            "centers",
            torch.zeros(n, max_basis)
        )

        self.register_buffer(
            "weights",
            torch.zeros(n, max_basis)
        )

        self.register_buffer(
            "counts",
            torch.zeros(n, dtype=torch.long)
        )

        self.max_weight = None

    def phi(self, z):
        dist = (
                       z.unsqueeze(-1)
                       - self.centers.unsqueeze(0)
               ) / self.sigma

        phi = torch.exp(-0.5 * dist.square())

        mask = (
                torch.arange(
                    self.max_basis,
                    device=z.device
                )[None, None, :]
                < self.counts[None, :, None]
        )

        return phi * mask

    def energy(self, z):
        return (
                0.5 * self.kappa * z.square()
                - (
                        self.phi(z)
                        * self.weights.unsqueeze(0)
                ).sum(-1)
        ).sum(-1)

    def energy_grad(self, z):
        delta = (
                z.unsqueeze(-1)
                - self.centers.unsqueeze(0)
        )

        return (
                self.kappa * z
                + (
                        self.phi(z)
                        * self.weights.unsqueeze(0)
                        * delta
                ).sum(-1) / self.sigma**2
        )

    @torch.no_grad()
    def hebbian_update(self, u, z_cond):
        for b in range(len(u)):
            for i in range(self.n):

                x = float(u[b, i])
                k = int(self.counts[i])

                if (
                        k == 0
                        or (
                        k < self.max_basis
                        and torch.min(
                    torch.abs(
                        self.centers[i, :k] - x
                    )
                ).item() > self.novelty*self.sigma
                )
                ):
                    self.centers[i, k] = x
                    self.weights[i, k] = self.initial_weight
                    self.counts[i] += 1
                    k += 1

                c = self.centers[i, :k]

                pre = torch.exp(
                    -0.5 * ((x-c)/self.sigma)**2
                )

                post = torch.exp(
                    -0.5 * (
                            (z_cond[b, i]-c)/self.sigma
                    )**2
                )

                self.weights[i, :k].mul_(
                    1-self.decay
                )

                self.weights[i, :k].add_(
                    self.eta
                    * pre
                    * (
                            (1-self.rho)*post
                            + self.rho*pre
                    )
                )

                if self.max_weight is not None:
                    self.weights[i, :k].clamp_(
                        max=self.max_weight
                    )

    def min_hessian(self, z):
        delta = (
                z.unsqueeze(-1)
                - self.centers.unsqueeze(0)
        )

        wf = (
                self.phi(z)
                * self.weights.unsqueeze(0)
        )

        return (
                self.kappa
                + (
                        wf * (
                        1/self.sigma**2
                        - delta.square()/self.sigma**4
                )
                ).sum(-1)
        )


class TwoLayerEnergyNet(nn.Module):
    """
    2 -> width -> width -> 2

    Each hidden layer contains Gaussian-energy neurons.

    alpha=0.1:
        90% direct cue
        10% energy-relaxed state
    """

    def __init__(
            self,
            width=8,
            mode="hybrid",
            sigma=0.2,
            rho=0.95,
            max_basis=32,
            steps=8,
            step_size=0.04,
            coupling_scale=0.04,
            readout_stage="conditioned",
            eta=0.035,
            decay=0.0,
            max_weight=1.0,
            normalization="layer",
            cue_scale=0.6,
            gamma=1.2,
            alpha=0.1
    ):
        super().__init__()

        assert mode in (
            "bp_only",
            "hybrid",
            "coupled"
        )

        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                "alpha must be between 0 and 1"
            )

        self.mode = mode
        self.width = width
        self.steps = steps
        self.step_size = step_size
        self.coupling_scale = coupling_scale
        self.readout_stage = readout_stage
        self.alpha = alpha

        self.projections = nn.ModuleList([
            nn.Linear(2, width),
            nn.Linear(width, width)
        ])

        self.normalization = normalization
        self.cue_scale = cue_scale

        self.norms = (
            nn.ModuleList([
                nn.LayerNorm(width)
                for _ in range(2)
            ])
            if normalization == "layer"
            else None
        )

        self.banks = nn.ModuleList([
            GaussianEnergyBank(
                width,
                sigma=sigma,
                rho=rho,
                max_basis=max_basis,
                eta=eta,
                decay=decay,
                gamma=gamma
            )
            for _ in range(2)
        ])

        for bank in self.banks:
            bank.max_weight = max_weight

        self.couplings = nn.ParameterList([
            nn.Parameter(
                torch.zeros(width, width)
            )
            for _ in range(2)
        ])

        self.head = nn.Linear(width, 2)

        if mode != "coupled":
            for p in self.couplings:
                p.requires_grad_(False)

    def cue(self, h, layer):
        v = self.projections[layer](h)

        if self.norms is not None:
            v = self.norms[layer](v)
            v = self.cue_scale * v

        return torch.tanh(v)

    def interaction(self, layer):
        a = self.couplings[layer]

        j = (a+a.T)/2
        j = j - torch.diag(torch.diagonal(j))

        return (
                self.coupling_scale
                * j
                / (1 + torch.linalg.matrix_norm(j, ord=2))
        )

    def relax(self, u, layer, autonomous=False):
        bank = self.banks[layer]

        z = u

        for _ in range(self.steps):
            g = bank.energy_grad(z)

            if self.mode == "coupled":
                g = (
                        g
                        - z @ self.interaction(layer)
                )

            if not autonomous:
                g = (
                        g
                        + bank.gamma*(z-u)
                )

            z = (
                    z-self.step_size*g
            ).clamp(-2.3, 2.3)

        return z

    def residual_mix(self, u, z):
        return (
                (1.0-self.alpha)*u
                + self.alpha*z
        )

    def forward(self, x, return_states=False):
        states = []
        h = x

        for i in range(2):
            u = self.cue(h, i)

            zc = self.relax(u, i)

            z = (
                self.relax(
                    zc,
                    i,
                    autonomous=True
                )
                if self.readout_stage == "autonomous"
                else zc
            )

            states.append((u, zc, z))

            # NEW: residual energy mixing
            h = self.residual_mix(u, z)

        logits = self.head(h)

        if return_states:
            return logits, states

        return logits

    @torch.no_grad()
    def update_hebb(self, x):
        if self.mode == "bp_only":
            return

        h = x

        for i in range(2):
            u = self.cue(h, i)

            zc = self.relax(u, i)

            self.banks[i].hebbian_update(
                u,
                zc
            )

            z = (
                self.relax(
                    zc,
                    i,
                    autonomous=True
                )
                if self.readout_stage == "autonomous"
                else zc
            )

            # Same representation as forward()
            h = self.residual_mix(u, z)

    @torch.no_grad()
    def initialize_fixed_banks(self, x, seed=0, initial_basis=4):
        h = x

        for i in range(2):
            u = self.cue(h, i)
            bank = self.banks[i]

            for k in range(bank.n):
                q = torch.linspace(
                    0.1,
                    0.9,
                    min(initial_basis, bank.max_basis),
                    device=u.device
                )

                vals = torch.quantile(
                    u[:, k],
                    q
                )

                bank.centers[
                    k, :len(vals)
                ] = vals

                bank.weights[
                    k, :len(vals)
                ].fill_(bank.initial_weight)

                bank.counts[k] = len(vals)

            zc = self.relax(u, i)

            z = (
                self.relax(
                    zc,
                    i,
                    autonomous=True
                )
                if self.readout_stage == "autonomous"
                else zc
            )

            # NEW: initialize layer 2 using
            # the same residual representation
            h = self.residual_mix(u, z)


def accuracy(model, x, y, batch=512):
    model.eval()
    n = 0

    with torch.no_grad():
        for xb, yb in zip(
                x.split(batch),
                y.split(batch)
        ):
            n += (
                    model(xb).argmax(-1) == yb
            ).sum().item()

    return n / len(y)


@torch.no_grad()
def visualize_energy(
        model,
        x,
        y,
        outdir,
        prefix,
        grid_points=350
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    model.eval()

    _, states = model(
        x,
        return_states=True
    )

    for layer, (u, zc, z) in enumerate(states):
        bank = model.banks[layer]

        grid = torch.linspace(
            -2.3,
            2.3,
            grid_points
        )

        fig, axes = plt.subplots(
            2,
            model.width,
            figsize=(3.0*model.width, 7),
            sharex="col"
        )

        if model.width == 1:
            axes = axes.reshape(2, 1)

        for neuron in range(model.width):
            ax = axes[0, neuron]

            count = int(
                bank.counts[neuron]
            )

            phi = torch.exp(
                -0.5 * (
                        (
                                grid[:, None]
                                - bank.centers[
                                    neuron
                                ][None, :]
                        ) / bank.sigma
                )**2
            )

            energy = (
                    0.5
                    * bank.kappa
                    * grid.square()
                    - (
                            phi[:, :count]
                            * bank.weights[
                                neuron, :count
                            ]
                    ).sum(-1)
            )

            ax.plot(
                grid.numpy(),
                energy.numpy(),
                color="black",
                lw=1.6
            )

            ax.set_title(
                f"Layer {layer+1} / "
                f"neuron {neuron+1} / "
                f"{count} centers",
                fontsize=9
            )

            if count:
                centers = (
                    bank.centers[
                        neuron, :count
                    ].numpy()
                )

                ax.scatter(
                    centers,
                    np.interp(
                        centers,
                        grid.numpy(),
                        energy.numpy()
                    ),
                    marker="|",
                    color="tab:green",
                    s=90
                )

            ax.set_ylabel("Local energy")
            ax.grid(alpha=0.15)

            bx = axes[1, neuron]

            for cls, color in [
                (0, "tab:blue"),
                (1, "tab:orange")
            ]:
                mask = y == cls

                bx.hist(
                    u[mask, neuron].numpy(),
                    bins=35,
                    range=(-2.3, 2.3),
                    density=True,
                    histtype="step",
                    lw=1.4,
                    color=color,
                    label=f"class {cls} cue"
                )

                bx.hist(
                    z[mask, neuron].numpy(),
                    bins=35,
                    range=(-2.3, 2.3),
                    density=True,
                    histtype="step",
                    ls="--",
                    lw=1.3,
                    color=color,
                    label=f"class {cls} relaxed"
                )

            bx.set_xlabel(
                "Scalar neuron state z"
            )
            bx.set_ylabel("Density")
            bx.grid(alpha=0.15)

        axes[1, 0].legend(fontsize=7)

        fig.suptitle(
            f"{prefix}: local energy and "
            f"cue / relaxed-state distributions "
            f"- layer {layer+1}",
            fontsize=13
        )

        fig.tight_layout()

        fig.savefig(
            outdir / (
                f"{prefix}_layer{layer+1}"
                "_energy_distributions.png"
            ),
            dpi=140
        )

        plt.close(fig)

        if model.width >= 2:
            fig, axes = plt.subplots(
                1, 2,
                figsize=(10, 4.5)
            )

            for ax, data, title in zip(
                    axes,
                    (u, z),
                    ("Input cues", "Relaxed states")
            ):
                for cls, color in [
                    (0, "tab:blue"),
                    (1, "tab:orange")
                ]:
                    sel = y == cls

                    ax.scatter(
                        data[sel, 0],
                        data[sel, 1],
                        s=5,
                        alpha=0.35,
                        c=color,
                        label=f"class {cls}"
                    )

                ax.set(
                    xlabel="Neuron 1",
                    ylabel="Neuron 2",
                    title=(
                        f"Layer {layer+1}: {title}"
                    )
                )

                ax.legend(markerscale=2)

            fig.tight_layout()

            fig.savefig(
                outdir / (
                    f"{prefix}_layer{layer+1}"
                    "_state_scatter.png"
                ),
                dpi=150
            )

            plt.close(fig)


def run_one(args, seed, mode, out):
    seed_all(seed)

    xtr, ytr = make_spirals(
        args.train_per_class,
        args.turns,
        args.noise,
        seed+100
    )

    xte, yte = make_spirals(
        args.test_per_class,
        args.turns,
        args.noise,
        seed+200
    )

    model = TwoLayerEnergyNet(
        width=args.neurons,
        mode=mode,
        sigma=args.sigma,
        rho=args.rho,
        max_basis=args.max_basis,
        steps=args.steps,
        step_size=args.step_size,
        coupling_scale=args.coupling_scale,
        readout_stage=args.readout_stage,
        eta=args.hebb_eta,
        decay=args.decay,
        max_weight=args.max_weight,
        normalization=args.normalization,
        cue_scale=args.cue_scale,
        gamma=args.gamma,
        alpha=args.alpha
    )

    model.initialize_fixed_banks(
        xtr,
        seed,
        initial_basis=args.initial_basis
    )

    optimizer = torch.optim.Adam(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=args.lr
    )

    rows = []

    for epoch in range(args.epochs+1):
        if epoch:
            model.train()

            for ix in torch.randperm(
                    len(ytr)
            ).split(args.batch_size):

                xb = xtr[ix]
                yb = ytr[ix]

                if mode != "bp_only":
                    model.update_hebb(xb)

                optimizer.zero_grad()

                logits = model(xb)

                loss = F.cross_entropy(
                    logits,
                    yb
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    5.0
                )

                optimizer.step()

        if (
                epoch % args.eval_every == 0
                or epoch == args.epochs
        ):
            train = accuracy(
                model,
                xtr,
                ytr
            )

            test = accuracy(
                model,
                xte,
                yte
            )

            row = {
                "seed": seed,
                "mode": mode,
                "alpha": args.alpha,
                "epoch": epoch,
                "train_acc": train,
                "test_acc": test,
                "centers_layer1": int(
                    model.banks[0].counts.sum()
                ),
                "centers_layer2": int(
                    model.banks[1].counts.sum()
                ),
                "max_weight_layer1": float(
                    model.banks[0].weights.max()
                ),
                "max_weight_layer2": float(
                    model.banks[1].weights.max()
                )
            }

            rows.append(row)

            print(
                f"seed={seed} "
                f"{mode} "
                f"alpha={args.alpha:.2f} "
                f"epoch={epoch} "
                f"train={train:.3f} "
                f"test={test:.3f} "
                f"weights=("
                f"{row['max_weight_layer1']:.2f},"
                f"{row['max_weight_layer2']:.2f})",
                flush=True
            )

    with (
            out / f"{mode}_seed{seed}.csv"
    ).open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    torch.save(
        model.state_dict(),
        out / f"{mode}_seed{seed}.pt"
    )

    if args.energy_plots:
        visualize_energy(
            model,
            xte,
            yte,
            out,
            f"{mode}_seed{seed}"
        )

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        grid = torch.linspace(
            -1.7,
            1.7,
            120
        )

        xx, yy = torch.meshgrid(
            grid,
            grid,
            indexing="xy"
        )

        pts = torch.stack([
            xx.ravel(),
            yy.ravel()
        ], dim=-1)

        model.eval()

        with torch.no_grad():
            pred = torch.cat([
                model(t).softmax(-1)[:, 1]
                for t in pts.split(256)
            ]).reshape(120, 120)

        plt.figure(figsize=(6, 5))

        plt.contourf(
            xx.numpy(),
            yy.numpy(),
            pred.numpy(),
            levels=20,
            cmap="coolwarm",
            alpha=0.75
        )

        plt.scatter(
            xte[:, 0],
            xte[:, 1],
            c=yte,
            s=3,
            cmap="coolwarm"
        )

        plt.title(
            f"{mode} seed {seed} "
            f"alpha={args.alpha}"
        )

        plt.tight_layout()

        plt.savefig(
            out / f"{mode}_seed{seed}.png",
            dpi=160
        )

        plt.close()

    return rows[-1]


def main():
    p = argparse.ArgumentParser(
        description=__doc__
    )

    p.add_argument(
        "--sanity",
        action="store_true"
    )

    p.add_argument(
        "--neurons",
        type=int,
        default=8
    )

    p.add_argument(
        "--seeds",
        default="0,1,2,3,4"
    )

    p.add_argument(
        "--modes",
        default="bp_only,hybrid,coupled"
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=80
    )

    p.add_argument(
        "--eval-every",
        type=int,
        default=10
    )

    p.add_argument(
        "--train-per-class",
        type=int,
        default=500
    )

    p.add_argument(
        "--test-per-class",
        type=int,
        default=500
    )

    p.add_argument(
        "--turns",
        type=float,
        default=2.0
    )

    p.add_argument(
        "--noise",
        type=float,
        default=0.08
    )

    p.add_argument(
        "--sigma",
        type=float,
        default=0.2
    )

    p.add_argument(
        "--rho",
        type=float,
        default=0.95
    )

    p.add_argument(
        "--normalization",
        choices=["none", "layer"],
        default="layer"
    )

    p.add_argument(
        "--cue-scale",
        type=float,
        default=0.6
    )

    p.add_argument(
        "--gamma",
        type=float,
        default=1.2
    )

    p.add_argument(
        "--hebb-eta",
        type=float,
        default=0.035
    )

    p.add_argument(
        "--decay",
        type=float,
        default=0.0
    )

    p.add_argument(
        "--max-basis",
        type=int,
        default=16
    )

    p.add_argument(
        "--max-weight",
        type=float,
        default=1.0
    )

    p.add_argument(
        "--steps",
        type=int,
        default=8
    )

    p.add_argument(
        "--step-size",
        type=float,
        default=0.04
    )

    p.add_argument(
        "--coupling-scale",
        type=float,
        default=0.04
    )

    p.add_argument(
        "--readout-stage",
        choices=[
            "conditioned",
            "autonomous"
        ],
        default="conditioned"
    )

    p.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    p.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    # NEW: residual mixing parameter
    p.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help=(
            "Energy contribution in "
            "h=(1-alpha)*u+alpha*z"
        )
    )

    p.add_argument(
        "--plots",
        action="store_true"
    )

    p.add_argument(
        "--energy-plots",
        action="store_true"
    )

    p.add_argument(
        "--visualize-only",
        action="store_true"
    )

    p.add_argument(
        "--out",
        default="results/spirals_2x8"
    )

    p.add_argument("--initial-basis", type=int, default=4)

    a = p.parse_args()
    if not 1 <= a.initial_basis <= a.max_basis:
        p.error("--initial-basis must be between 1 and --max-basis")

    if a.cue_scale <= 0 or a.gamma <= 0:
        p.error(
            "--cue-scale and --gamma "
            "must be positive"
        )

    if not 0.0 <= a.alpha <= 1.0:
        p.error(
            "--alpha must be between 0 and 1"
        )

    if a.sanity:
        bank = GaussianEnergyBank(1)

        bank.hebbian_update(
            torch.tensor([[0.2]]),
            torch.tensor([[0.15]])
        )

        z = torch.tensor(
            [[0.31]],
            requires_grad=True
        )

        g = torch.autograd.grad(
            bank.energy(z).sum(),
            z,
            create_graph=True
        )[0]

        assert torch.allclose(
            g,
            bank.energy_grad(z),
            atol=1e-5
        )

        h = torch.autograd.grad(
            g.sum(),
            z
        )[0]

        assert torch.allclose(
            h,
            bank.min_hessian(z),
            atol=1e-4
        )

        print("SANITY PASS")
        return

    out = Path(a.out)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    (
            out / "config.json"
    ).write_text(
        json.dumps(
            vars(a),
            indent=2
        )
    )

    if a.visualize_only:
        for seed in map(
                int,
                a.seeds.split(",")
        ):
            x, y = make_spirals(
                a.test_per_class,
                a.turns,
                a.noise,
                seed+200
            )

            for mode in a.modes.split(","):
                checkpoint = (
                        out / f"{mode}_seed{seed}.pt"
                )

                if not checkpoint.exists():
                    print(
                        "Skipping missing checkpoint:",
                        checkpoint,
                        flush=True
                    )
                    continue

                model = TwoLayerEnergyNet(
                    width=a.neurons,
                    mode=mode,
                    sigma=a.sigma,
                    rho=a.rho,
                    max_basis=a.max_basis,
                    steps=a.steps,
                    step_size=a.step_size,
                    coupling_scale=a.coupling_scale,
                    readout_stage=a.readout_stage,
                    eta=a.hebb_eta,
                    decay=a.decay,
                    max_weight=a.max_weight,
                    normalization=a.normalization,
                    cue_scale=a.cue_scale,
                    gamma=a.gamma,
                    alpha=a.alpha
                )

                model.load_state_dict(
                    torch.load(
                        checkpoint,
                        map_location="cpu",
                        weights_only=True
                    )
                )

                visualize_energy(
                    model,
                    x,
                    y,
                    out,
                    f"{mode}_seed{seed}"
                )

                print(
                    "Plotted:",
                    checkpoint,
                    flush=True
                )

        return

    results = []

    for seed in map(
            int,
            a.seeds.split(",")
    ):
        for mode in a.modes.split(","):
            if mode not in (
                    "bp_only",
                    "hybrid",
                    "coupled"
            ):
                p.error("Invalid mode")

            results.append(
                run_one(
                    a,
                    seed,
                    mode,
                    out
                )
            )

            with (
                    out / "summary.csv"
            ).open("w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=list(results[0])
                )

                writer.writeheader()
                writer.writerows(results)

    print(
        "Saved:",
        out.resolve()
    )


if __name__ == "__main__":
    main()
