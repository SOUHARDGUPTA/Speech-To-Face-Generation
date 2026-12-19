import tempfile
import unittest
from pathlib import Path
import torch
from domain_adapter import BASE_COMMIT, DomainAdapter, load_domain_adapter


class AdapterTests(unittest.TestCase):
    def test_zero_init_preserves_embedding(self):
        model = DomainAdapter()
        x = torch.randn(3, 4096)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x), x))

    def test_residual_is_bounded(self):
        model = DomainAdapter()
        with torch.no_grad():
            model.net[-1].weight.fill_(0.3)
            model.net[-1].bias.fill_(0.2)
            x = torch.randn(3, 4096)
            bound = 0.075 * x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-3)
            self.assertTrue(((model(x) - x).abs() <= bound + 1e-6).all())

    def test_disabled_and_invalid_checkpoint(self):
        self.assertIsNone(load_domain_adapter(None, "cpu"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.pt"
            torch.save({"version": 3}, path)
            with self.assertRaises(ValueError):
                load_domain_adapter(path, "cpu")

    def test_valid_export_round_trip(self):
        model = DomainAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.pt"
            ck = dict(version=5, base_commit=BASE_COMMIT, scale=0.075,
                      status="internal_research_gate_passed", evaluation={"passed": True},
                      adapter=model.state_dict())
            torch.save(ck, path)
            loaded = load_domain_adapter(path, "cpu")
            x = torch.randn(2, 4096)
            self.assertTrue(torch.equal(model(x), loaded(x)))
            self.assertFalse(loaded.training)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))


if __name__ == "__main__":
    unittest.main()
