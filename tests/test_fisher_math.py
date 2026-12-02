"""Dependency-light mathematical identity check (PyTorch only)."""
import torch


def test_diagonal_gaussian_fisher_projection():
    mu0 = torch.tensor([[0.0, 1.0]])
    mu1 = torch.tensor([[2.0, 2.0]])
    log_std = torch.log(torch.tensor([2.0, 1.0]))
    q = torch.sum(((mu1 - mu0) / torch.exp(log_std)) ** 2, dim=-1)
    assert torch.allclose(q, torch.tensor([2.0]))
    assert torch.allclose(0.5 * q, torch.tensor([1.0]))
