"""
Dataset wrapper for the warm-start HDF5 produced by
`build_warmstart_dataset.py`.

Returns (state, target) tuples where:
    state  : (R, L) LongTensor of integer nucleotides
    target : (R, L) LongTensor of gap counts (values in [0, max_gaps])

The HDF5 file is opened lazily per-worker to be compatible with
`DataLoader(num_workers > 0)`. Each worker gets its own file handle
on first access.
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class WarmStartDataset(Dataset):
    """
    Loads pairs (state, target_gap_counts) from an HDF5 file built by
    `build_warmstart_dataset.py`.

    Args:
        h5_path: path to the warm-start HDF5 file.
        states_key: HDF5 dataset name holding states.
        targets_key: HDF5 dataset name holding targets.
    """

    def __init__(
        self,
        h5_path: str,
        states_key: str = "states",
        targets_key: str = "targets",
    ):
        self.h5_path = str(h5_path)
        self.states_key = states_key
        self.targets_key = targets_key

        if not Path(self.h5_path).exists():
            raise FileNotFoundError(f"Warm-start HDF5 not found: {h5_path}")

        # Read length once (no file handle kept).
        with h5py.File(self.h5_path, "r") as hf:
            self._length = hf[states_key].shape[0]
            self._shape = tuple(hf[states_key].shape[1:])
            self._max_gaps = int(hf.attrs.get("max_gaps", 5))

        # Per-worker file handle (opened on first __getitem__ in each
        # worker process). See PyTorch HDF5 best-practices.
        self._file: h5py.File | None = None
        self._pid: int | None = None

    def __len__(self) -> int:
        return self._length

    @property
    def board_shape(self) -> tuple[int, int]:
        """Return (R, L) shape of each board."""
        return self._shape  # type: ignore[return-value]

    @property
    def max_gaps(self) -> int:
        return self._max_gaps

    def _ensure_open(self) -> h5py.File:
        """Open the file in the current process if not already open."""
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            self._file = h5py.File(self.h5_path, "r")
            self._pid = pid
        return self._file

    def close(self) -> None:
        """Explicitly close the underlying HDF5 handle.

        Important on Windows, where temporary files cannot be unlinked
        while a handle is open. Safe to call multiple times.
        """
        f = getattr(self, "_file", None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass
            self._file = None
            self._pid = None

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hf = self._ensure_open()
        state = hf[self.states_key][idx]       # (R, L) uint8
        target = hf[self.targets_key][idx]     # (R, L) uint8
        return (
            torch.from_numpy(state).long(),
            torch.from_numpy(target).long(),
        )

    def __del__(self):
        # Best-effort cleanup. During early __init__ failures, _file may
        # not exist yet, so we guard with getattr.
        f = getattr(self, "_file", None)
        if f is not None:
            try:
                f.close()
            except Exception:
                pass