"""A quantum GAN whose generator runs on cosmiq's neutral-atom emulator (PennyLane plugin)."""

import pennylane as qml
import torch

import cosmiq as cq
from cosmiq.pennylane import RydbergEvolution
from cosmiq.units import um

torch.manual_seed(7)
N = 3  # three atoms -> 8 outcomes, read as the integers 0..7

# The target: a log-normal distribution (mu = 1, sigma = 1) on 0..7, as in Zoufal et al. (2019)
values = torch.arange(2**N, dtype=torch.float64)
pdf = torch.exp(-((torch.log(values + 0.5) - 1.0) ** 2) / 2) / (values + 0.5)
target = pdf / pdf.sum()

# The generator: single-atom rotations around one analog block (a global Rydberg pulse)
register = cq.Register.chain(N, spacing=7.0 * um)
T = [0.0, 0.1, 0.4, 0.5]  # breakpoints in microseconds


def pulse(p):
    omega = 15.0 * torch.sigmoid(p["omega"])  # Rabi frequency in rad/us, below the device maximum
    return cq.GlobalDrive(cq.pwl(T, [0.0, omega, omega, 0.0]), cq.pwl(T, [p["delta"]] * 4))


dev = qml.device("cosmiq.emulator", wires=N, seed=7)


@qml.qnode(dev, interface="torch", diff_method="device", device_vjp=True)
def generator(angles, block):
    for q in range(N):
        qml.RY(angles[0, q], wires=q)
    RydbergEvolution(
        block, register=register, drive_fn=pulse, names=("omega", "delta"), wires=range(N)
    )
    for q in range(N):
        qml.RY(angles[1, q], wires=q)
    return qml.probs(wires=range(N))  # wire 0 is the most significant bit


angles = (0.1 * torch.randn(2, N, dtype=torch.float64)).requires_grad_(True)
block = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)

# The discriminator: a small classical network that scores an outcome, given as its three bits
disc = torch.nn.Sequential(
    torch.nn.Linear(N, 16, dtype=torch.float64),
    torch.nn.LeakyReLU(0.2),
    torch.nn.Linear(16, 1, dtype=torch.float64),
    torch.nn.Sigmoid(),
)
bits = torch.tensor([[int(b) for b in f"{x:03b}"] for x in range(2**N)], dtype=torch.float64)
opt_g = torch.optim.Adam([angles, block], lr=0.05)
opt_d = torch.optim.Adam(disc.parameters(), lr=0.05)


def kl(p, q):
    return float(torch.sum(p * torch.log(p / q.clamp_min(1e-12))))


for step in range(1, 61):
    p = generator(angles, block)
    for _ in range(5):
        # discriminator: real outcomes weighted by the target, fake ones by the generator
        d = disc(bits).squeeze(1)
        loss_d = -(target * torch.log(d) + p.detach() * torch.log(1 - d)).sum()
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
    d = disc(bits).squeeze(1).detach()
    loss_g = -(p * torch.log(d)).sum()  # generator: make the discriminator call its outcomes real
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
    if step % 10 == 0:
        print(
            f"step {step:3d}  D loss {loss_d.item():.3f}  G loss {loss_g.item():.3f}  "
            f"KL {kl(target, p.detach()):.4f}"
        )

with torch.no_grad():
    p = generator(angles, block)
for x in range(2**N):
    print(f"{x} ({x:03b})  target {target[x]:.3f}  generated {p[x]:.3f}")
print(f"Relative entropy KL(target || generated): {kl(target, p):.4f}")
