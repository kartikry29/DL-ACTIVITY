# Solving the 1D Heat Equation Using a Physics-Informed Neural Network (PINN)

Python source project based on the uploaded **PINN Heat Equation Program and Output Report** for Neural Networks and Deep Learning (22CS73).

## Mathematical problem

Solve the one-dimensional transient heat equation:

\[
u_t = \alpha u_{xx}, \quad 0 < x < 1,\; t > 0
\]

with:
- Thermal diffusivity: `alpha = 0.1`
- Initial condition: `u(x, 0) = sin(pi*x)`
- Boundary conditions: `u(0,t) = 0`, `u(1,t) = 0`
- Analytical reference: `u(x,t) = exp(-alpha*pi^2*t) * sin(pi*x)`

## Implementation
- Fully connected network: 2 inputs → 32 → 32 → 32 → 1 output
- `tanh` hidden activations
- Automatic differentiation for `u_t` and `u_xx`
- Adam optimizer, learning rate `0.001`
- 256 interior collocation points and 128 points for each condition per iteration
- Loss: `PDE loss + 10 × initial loss + 10 × boundary loss`
- Deterministic random seed: 42

## Install and run

Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python pinn_heat_equation.py --steps 1500 --alpha 0.1
```

Quick test:
```bash
python pinn_heat_equation.py --steps 100 --log-every 20
```

## Generated outputs
Saved in `outputs/`:
- `heat_pinn.pt` — trained PyTorch model checkpoint and evaluation metadata
- `training_loss.png` — total, PDE, initial and boundary losses
- `analytical_solution.png` — analytical temperature field
- `pinn_solution.png` — neural-network temperature field
- `absolute_error.png` — absolute error field
- `temperature_profiles.png` — exact and predicted profiles at selected times

## Note about numerical results
The report lists relative L2 error 0.006633, MAE 0.002697 and maximum error 0.009526 for its recorded run. Training is stochastic and framework/device details can affect the result, so your run may not reproduce those exact values. The script prints the actual metrics from the run. It uses PyTorch automatic differentiation and saves figures without requiring a graphical display.
