from __future__ import annotations

import logging
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from ..utils import autocast

log = logging.getLogger("regvit")


def make_loader(ds: Dataset, cfg: dict, batch_size: int | None = None, shuffle: bool = False) -> DataLoader:
    run = cfg.get("run", {})
    return DataLoader(ds, batch_size=batch_size or run.get("batch_size", 16), shuffle=shuffle,
                      num_workers=run.get("num_workers", 2), pin_memory=torch.cuda.is_available())


def iterate(loader: DataLoader, device: torch.device, desc: str, amp: bool = True):
    """Yields (images_on_device, rest_of_batch...) inside autocast + no_grad."""
    for batch in tqdm(loader, desc=desc, leave=False, mininterval=5):
        x = batch[0].to(device, non_blocking=True)
        with torch.no_grad(), autocast(device, amp):
            yield (x, *batch[1:])


def downsample_mask(mask: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """[B,H,W] label mask -> [B,gh,gw] by nearest sampling at patch centres."""
    return torch.nn.functional.interpolate(mask[:, None].float(), size=grid, mode="nearest")[:, 0].long()


ExperimentFn = Callable[[dict, "object", "object", torch.device], dict]
