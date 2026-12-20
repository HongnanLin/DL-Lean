"""A CPU-only low-rank adapter; one factor deliberately starts with a zero gradient."""
import json
import torch

from atlas_dl_lean.training import LightweightTrainTrace


class Adapter(torch.nn.Module):
    def __init__(self, d, rank):
        super().__init__()
        self.base = torch.nn.Linear(d, d, bias=False, device="cpu").requires_grad_(False)
        self.a = torch.nn.Linear(d, rank, bias=False, device="cpu")
        self.b = torch.nn.Linear(rank, d, bias=False, device="cpu")
        with torch.no_grad():
            self.b.weight.zero_()

    def forward(self, x):
        return self.base(x) + self.b(self.a(x))


def run():
    torch.random.default_generator.manual_seed(2026)
    torch.set_num_threads(1)
    model = Adapter(1024, 8)
    optimizer = torch.optim.SGD([dict(params=model.a.parameters(), lr=.02),
                                 dict(params=model.b.parameters(), lr=.03)])
    trace = LightweightTrainTrace(model, total_steps=60, optimizer=optimizer, expected_lr=[.02,.03])
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = model(torch.randn(4,1024,device="cpu")).square().mean()
        loss.backward()
        with trace.step(loss):
            optimizer.step()
    report = trace.report()
    return dict(status=report["status"], failures=report["failures"], steps=60,
                observations=report["checkpoints"], trainable=report["trainable_names"],
                dead_fraction_start=report["steps"][0]["groups"]["0"]["dead_fraction"],
                dead_fraction_last=report["steps"][-1]["groups"]["0"]["dead_fraction"],
                parameter_bytes=trace.model_bytes, sampled_bytes=trace.snapshot_bytes)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
