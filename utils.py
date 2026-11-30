"""Small helpers shared by all the training and sampling scripts."""
import torch
from torchvision.utils import save_image


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    """Wait for the GPU to finish. GPU work is asynchronous, so timings are wrong without this."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def save_grid(images, path, nrow=8):
    """Save a batch of images in [-1, 1] as one picture."""
    save_image((images.clamp(-1, 1) + 1) / 2, path, nrow=nrow, padding=2, pad_value=0.5)
