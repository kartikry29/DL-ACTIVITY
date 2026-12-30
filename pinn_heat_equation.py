"""Physics-Informed Neural Network for the 1D transient heat equation.

PDE: u_t = alpha * u_xx, 0 < x < 1, t > 0
IC:  u(x, 0) = sin(pi*x)
BC:  u(0, t) = u(1, t) = 0
Exact solution: exp(-alpha*pi^2*t) * sin(pi*x)

Run: python pinn_heat_equation.py --steps 1500 --alpha 0.1
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures safely in terminal/headless environments.
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


class HeatPINN(nn.Module):
    """Fully connected network: 2 -> 32 -> 32 -> 32 -> 1, tanh activations."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, z):
        return self.net(z)


def analytical_solution(x, t, alpha):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)


def train(args, device):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)

    model = HeatPINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = {"total": [], "pde": [], "initial": [], "boundary": []}

    for step in range(args.steps + 1):
        # Interior collocation points: enforce u_t - alpha*u_xx = 0.
        x = torch.rand(args.pde_points, 1, device=device)
        t = torch.rand(args.pde_points, 1, device=device)
        z = torch.cat([x, t], dim=1).requires_grad_(True)
        u = model(z)

        grad = torch.autograd.grad(
            u, z, grad_outputs=torch.ones_like(u), create_graph=True
        )[0]
        u_x, u_t = grad[:, 0:1], grad[:, 1:2]
        grad_x = torch.autograd.grad(
            u_x, z, grad_outputs=torch.ones_like(u_x), create_graph=True
        )[0]
        u_xx = grad_x[:, 0:1]
        loss_pde = torch.mean((u_t - args.alpha * u_xx) ** 2)

        # Initial condition: u(x, 0) = sin(pi*x).
        x0 = torch.rand(args.condition_points, 1, device=device)
        u0 = model(torch.cat([x0, torch.zeros_like(x0)], dim=1))
        loss_initial = torch.mean((u0 - torch.sin(math.pi * x0)) ** 2)

        # Boundary conditions: u(0,t) = u(1,t) = 0.
        tb = torch.rand(args.condition_points, 1, device=device)
        ub0 = model(torch.cat([torch.zeros_like(tb), tb], dim=1))
        ub1 = model(torch.cat([torch.ones_like(tb), tb], dim=1))
        loss_boundary = torch.mean(ub0**2) + torch.mean(ub1**2)

        total = (loss_pde + args.initial_weight * loss_initial
                 + args.boundary_weight * loss_boundary)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        if step % args.log_every == 0 or step == args.steps:
            values = {
                "total": float(total.detach().cpu()),
                "pde": float(loss_pde.detach().cpu()),
                "initial": float(loss_initial.detach().cpu()),
                "boundary": float(loss_boundary.detach().cpu()),
            }
            for key, value in values.items():
                history[key].append(value)
            print(
                f"Step {step:5d} | total={values['total']:.6e} "
                f"PDE={values['pde']:.6e} IC={values['initial']:.6e} "
                f"BC={values['boundary']:.6e}"
            )

    return model, history


def evaluate_and_plot(model, alpha, device, grid_size=101):
    xs = np.linspace(0.0, 1.0, grid_size)
    ts = np.linspace(0.0, 1.0, grid_size)
    X, T = np.meshgrid(xs, ts)
    points = torch.tensor(
        np.column_stack([X.ravel(), T.ravel()]),
        dtype=torch.float32, device=device
    )
    model.eval()
    with torch.no_grad():
        prediction = model(points).cpu().numpy().reshape(X.shape)

    exact = analytical_solution(X, T, alpha)
    error = np.abs(prediction - exact)
    relative_l2 = np.linalg.norm(prediction - exact) / np.linalg.norm(exact)
    mae = float(np.mean(error))
    max_error = float(np.max(error))

    print("\nEvaluation on a {} x {} grid:".format(grid_size, grid_size))
    print(f"Relative L2 error: {relative_l2:.6f}")
    print(f"Mean absolute error: {mae:.6f}")
    print(f"Maximum absolute error: {max_error:.6f}")

    # Analytical solution surface.
    for values, title, filename, cmap in [
        (exact, "Analytical temperature distribution", "analytical_solution.png", "viridis"),
        (prediction, "PINN predicted temperature distribution", "pinn_solution.png", "viridis"),
        (error, "Absolute prediction error", "absolute_error.png", "magma"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 5))
        mesh = ax.contourf(X, T, values, levels=30, cmap=cmap)
        fig.colorbar(mesh, ax=ax, label="Temperature" if "error" not in filename else "Absolute error")
        ax.set(xlabel="Position x", ylabel="Time t", title=title)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=180)
        plt.close(fig)

    # Compare exact and PINN profiles at selected times.
    fig, ax = plt.subplots(figsize=(7, 5))
    for time_value in [0.0, 0.25, 0.5, 0.75, 1.0]:
        row = int(round(time_value * (grid_size - 1)))
        ax.plot(xs, exact[row], linestyle="--", label=f"Exact t={time_value:.2f}")
        ax.plot(xs, prediction[row], label=f"PINN t={time_value:.2f}")
    ax.set(xlabel="Position x", ylabel="Temperature u(x,t)",
           title="Exact and PINN temperature profiles")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "temperature_profiles.png", dpi=180)
    plt.close(fig)

    return relative_l2, mae, max_error


def save_loss_plot(history):
    steps = np.arange(len(history["total"]))
    # The log axis is useful because losses typically decrease by orders of magnitude.
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, label in [
        ("total", "Total loss"), ("pde", "Physics/PDE loss"),
        ("initial", "Initial-condition loss"), ("boundary", "Boundary-condition loss")
    ]:
        ax.plot(steps, np.maximum(history[key], 1e-12), label=label)
    ax.set_yscale("log")
    ax.set(xlabel="Logged training checkpoint", ylabel="Loss (log scale)",
           title="PINN training loss components")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "training_loss.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a PINN for the 1D heat equation.")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--pde-points", type=int, default=256)
    parser.add_argument("--condition-points", type=int, default=128)
    parser.add_argument("--initial-weight", type=float, default=10.0)
    parser.add_argument("--boundary-weight", type=float, default=10.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--grid-size", type=int, default=101)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.alpha <= 0 or args.learning_rate <= 0:
        parser.error("steps, alpha and learning-rate must be positive.")
    if min(args.pde_points, args.condition_points, args.log_every, args.grid_size) < 1:
        parser.error("Point counts, log interval and grid size must be positive.")
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")
    model, history = train(args, device)
    save_loss_plot(history)
    relative_l2, mae, max_error = evaluate_and_plot(
        model, args.alpha, device, args.grid_size
    )
    torch.save({
        "model_state_dict": model.state_dict(),
        "alpha": args.alpha,
        "architecture": "2-32-32-32-1 tanh",
        "training_steps": args.steps,
        "relative_l2_error": relative_l2,
        "mean_absolute_error": mae,
        "maximum_absolute_error": max_error,
    }, OUT / "heat_pinn.pt")
    print(f"\nSaved model and figures in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
