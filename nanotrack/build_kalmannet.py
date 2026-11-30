"""Train a four-coordinate KalmanNet Architecture 2 on synthetic motion; export one gain step."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from rknn.api import RKNN
from torch import nn
from torch.nn import functional as F

from .backend import checked
from .data import digest, write_json

OUT = Path("artifacts/kalmannet")


class Cell(nn.Module):
    """One GRU step, decomposed into RK3588-supported dense and elementwise operations."""

    def __init__(self, inputs):
        super().__init__()
        self.input = nn.Linear(inputs, 48)
        self.hidden = nn.Linear(16, 48)

    def forward(self, x, h):
        ir, iz, inn = self.input(x).chunk(3, dim=1)
        hr, hz, hn = self.hidden(h).chunk(3, dim=1)
        candidate = torch.tanh(inn + torch.sigmoid(ir + hr) * hn)
        return candidate + torch.sigmoid(iz + hz) * (h - candidate)


def dense(n, m):
    return nn.Sequential(nn.Linear(n, m), nn.ReLU())


class GainStep(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.sigma, self.s = Cell(8), Cell(24), Cell(32)
        self.fc5, self.fc6, self.fc7 = dense(4, 8), dense(4, 8), dense(8, 16)
        self.fc1 = dense(16, 16)
        self.fc2 = nn.Sequential(dense(32, 64), nn.Linear(64, 16))
        self.fc3, self.fc4 = dense(32, 16), dense(32, 16)
        with torch.no_grad():
            self.fc2[-1].weight.mul_(0.05)
            self.fc2[-1].bias.copy_((torch.eye(4) * 0.5).flatten())

    def forward(self, inputs):
        obs, innovation, evolution, correction, q, sigma, s = inputs.flatten(1).split(
            [4, 4, 4, 4, 16, 16, 16], 1
        )
        q = self.q(self.fc5(correction), q)
        sigma = self.sigma(torch.cat([q, self.fc6(evolution)], 1), sigma)
        s = self.s(
            torch.cat([self.fc1(sigma), self.fc7(torch.cat([obs, innovation], 1))], 1),
            s,
        )
        gain = self.fc2(torch.cat([sigma, s], 1))
        sigma = self.fc4(torch.cat([sigma, self.fc3(torch.cat([s, gain], 1))], 1))
        return torch.cat([gain, q, sigma, s], 1).unsqueeze(-1).unsqueeze(-1)


def rollout(model, batch=32, steps=16):
    state = torch.zeros(batch, 4)
    velocity = torch.randn_like(state) * 0.03
    estimate = previous = prior_previous = last_obs = state
    hidden = torch.eye(4).flatten().repeat(batch, 3)
    losses, raw_losses = [], []
    for _ in range(steps):
        velocity = 0.90 * velocity + torch.randn_like(state) * 0.012
        state = state + velocity
        obs = state + torch.randn_like(state) * (
            0.04 + 0.22 * (torch.rand(batch, 1) < 0.08)
        )
        prior = estimate + 0.7 * (estimate - previous)
        residual = obs - prior
        features = [
            F.normalize(x, dim=1)
            for x in (
                obs - last_obs,
                residual,
                estimate - previous,
                estimate - prior_previous,
            )
        ]
        output = model(torch.cat([*features, hidden], 1)).flatten(1)
        gain, hidden = output.split([16, 48], 1)
        previous, prior_previous, last_obs = estimate, prior, obs
        estimate = prior + (gain.reshape(batch, 4, 4) @ residual.unsqueeze(2)).squeeze(
            2
        )
        losses.append(F.mse_loss(estimate, state))
        raw_losses.append(F.mse_loss(obs, state))
    return torch.stack(losses).mean(), torch.stack(raw_losses).mean()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(630)
    torch.set_num_threads(1)
    model = GainStep()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(200):
        optimizer.zero_grad()
        loss, _ = rollout(model)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        torch.manual_seed(631)
        validation, raw = rollout(model, 256, 32)
        fixture = torch.randn(16, 64, 1, 1) * 0.4
        expected = model(fixture).numpy()
    assert validation < raw
    torch.save(model.state_dict(), OUT / "gain.pt")
    path = OUT / "gain.onnx"
    torch.onnx.export(
        model,
        fixture[:1],
        path,
        input_names=["features_and_memory"],
        output_names=["gain_and_memory"],
        opset_version=17,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for x, y in zip(fixture.numpy(), expected, strict=True):
        np.testing.assert_allclose(
            session.run(None, {"features_and_memory": x[None]})[0][0], y, atol=2e-5
        )
    np.savez(OUT / "fixtures.npz", inputs=fixture.numpy(), outputs=expected)
    compiler = RKNN(verbose=True)
    try:
        checked(
            compiler.config(target_platform="rk3588", optimization_level=3), "configure"
        )
        checked(compiler.load_onnx(model=str(path)), "import")
        checked(compiler.build(do_quantization=False), "build")
        checked(compiler.export_rknn(str(OUT / "gain.rknn")), "export")
    finally:
        compiler.release()
    write_json(
        OUT / "model.json",
        {
            "sha256": digest(OUT / "gain.rknn"),
            "fixture_sha256": digest(OUT / "fixtures.npz"),
            "synthetic_raw_mse": float(raw),
            "synthetic_filtered_mse": float(validation),
        },
    )


if __name__ == "__main__":
    main()
