"""Pokémon dataset: download once, shrink to 64x64, cache as one tensor.

Run `python data.py` to build the cache and a preview image.
"""
import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).parent / "data"
CACHE_FILE = DATA_DIR / "pokemon_64.pt"
IMAGE_SIZE = 64


def prepare(cache_file=CACHE_FILE, exclude=frozenset()):
    """Build the cache: a uint8 tensor of shape (N, 3, 64, 64). `exclude` lists source indices to leave out."""
    import numpy as np
    from datasets import load_dataset
    from PIL import ImageOps
    from PIL.Image import Resampling

    source = load_dataset("huggan/pokemon", split="train", cache_dir=str(DATA_DIR / "hf_cache"))

    images, seen = [], set()
    for i in range(len(source)):
        if i in exclude:
            continue
        image = source[i]["image"].convert("RGB")
        # Pad instead of stretching, so non-square Pokémon keep their shape.
        # The padding is white because that is the background of almost every image.
        image = ImageOps.pad(image, (IMAGE_SIZE, IMAGE_SIZE), method=Resampling.BICUBIC, color="white")
        array = np.asarray(image)
        digest = hashlib.md5(array.tobytes()).hexdigest()
        if digest not in seen:  # some images become identical once they are this small
            seen.add(digest)
            images.append(array)

    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    DATA_DIR.mkdir(exist_ok=True)
    torch.save(tensor, cache_file)
    print(f"Kept {len(tensor)} of {len(source)} images -> {cache_file}")
    return tensor


class PokemonDataset(Dataset):
    """Serves images as floats in [-1, 1], the range the diffusion maths assumes."""

    def __init__(self, flip=True, cache_file=CACHE_FILE):
        cache_file = Path(cache_file)
        if not cache_file.exists() and cache_file != CACHE_FILE:
            raise FileNotFoundError(f"{cache_file} does not exist; build it first")
        self.images = torch.load(cache_file, weights_only=True) if cache_file.exists() else prepare()
        self.flip = flip

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index].float() / 127.5 - 1
        if self.flip and torch.rand(1) < 0.5:  # a mirrored Pokémon is still a valid Pokémon
            image = image.flip(-1)
        return image


def get_loader(batch_size, cache_file=CACHE_FILE):
    return DataLoader(PokemonDataset(cache_file=cache_file), batch_size=batch_size, shuffle=True, drop_last=True)


if __name__ == "__main__":
    from utils import save_grid

    tensor = prepare()
    Path("outputs").mkdir(exist_ok=True)
    picks = torch.randperm(len(tensor))[:64]
    save_grid(tensor[picks].float() / 127.5 - 1, "outputs/real_samples.png")
    print("Preview -> outputs/real_samples.png")
