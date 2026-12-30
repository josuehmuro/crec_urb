import torch


def pick_device():
    """The GPU if it really works, otherwise the CPU, with the reason."""
    if not torch.cuda.is_available():
        built = torch.version.cuda
        reason = "no NVIDIA GPU or driver found" if built else "this is the CPU build of PyTorch"
        return "cpu", reason
    try:
        # An unsupported card is only detected when it has to compute something
        torch.nn.Conv2d(1, 1, 3).cuda()(torch.ones(1, 1, 8, 8, device="cuda")).sum().item()
    except RuntimeError as e:
        return "cpu", f"the GPU cannot run this PyTorch build: {str(e).splitlines()[0]}"
    card = torch.cuda.get_device_properties(0)
    return "cuda", f"{card.name}, {card.total_memory / 1e9:.0f} GB"
