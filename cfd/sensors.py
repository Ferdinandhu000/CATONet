import os
from abc import ABC, abstractmethod
from typing import List, Tuple
from functools import cache

import numpy as np
import torch


class SensorGenerator(ABC):

    def __init__(
        self, 
        n_sensors: int, 
    ) -> None:
        super().__init__()
        self.n_sensors: int = n_sensors
        self.__seed: int = 0
        self.__resolution: Tuple[int, int] | None = None

    @abstractmethod
    def __call__(self) -> torch.Tensor:
        pass

    @property
    def seed(self) -> int:
        return self.__seed
    
    @seed.setter
    def seed(self, value: int) -> None:
        self.__seed = value

    @property
    def resolution(self) -> Tuple[int, int]:
        return self.__resolution
    
    @resolution.setter
    def resolution(self, value: Tuple[int, int]) -> None:
        self.__resolution = value


class LHS(SensorGenerator):

    @cache
    def __call__(self) -> torch.Tensor:
        assert self.resolution is not None, 'self.resolution must be set before calling a SensorGenerator'
        lhs_samples: np.ndarray = self._sampling()
        # absolute positions
        sensor_positions = torch.from_numpy(lhs_samples).cuda() * torch.tensor(data=self.resolution, device='cuda')
        # Numerical noise can occasionally push a sample to exactly the upper bound.
        # Clamp to keep indices within [0, resolution_i - 1].
        sensor_positions = sensor_positions.clamp(min=0)
        for dim, limit in enumerate(self.resolution):
            sensor_positions[:, dim].clamp_(max=limit - 1)
        return sensor_positions.int()

    def _sampling(self) -> np.ndarray:
        np.random.seed(self.seed)
        samples = np.zeros((self.n_sensors, len(self.resolution)))
        for dim in range(len(self.resolution)):
            segment_size = 1.0 / self.n_sensors
            segment_starts = np.arange(0, 1, segment_size)
            shuffled_segments: np.ndarray = np.random.permutation(segment_starts)
            for sensor in range(self.n_sensors):
                samples[sensor, dim] = np.random.uniform(
                    low=shuffled_segments[sensor], high=shuffled_segments[sensor] + segment_size
                )
        return samples


class WakeShearLHS(SensorGenerator):
    """LHS-based sensor generator that concentrates 80% of sensors in the wake
    shear-layer region (y-index in [wake_y_min, wake_y_max]) and distributes the
    remaining 20% uniformly over the full domain.

    Both sub-groups use a 1-D Latin-Hypercube scheme for their respective y-axis
    to ensure stratified, non-collapsing coverage, while x is sampled uniformly
    with LHS over the full width in both cases.
    """

    def __init__(
        self,
        n_sensors: int,
        wake_y_min: int = 25,
        wake_y_max: int = 95,
        wake_ratio: float = 0.8,
    ) -> None:
        super().__init__(n_sensors=n_sensors)
        self.wake_y_min: int = wake_y_min
        self.wake_y_max: int = wake_y_max
        self.wake_ratio: float = wake_ratio

    @cache
    def __call__(self) -> torch.Tensor:
        assert self.resolution is not None, 'self.resolution must be set before calling a SensorGenerator'
        H, W = self.resolution

        n_wake: int  = round(self.n_sensors * self.wake_ratio)
        n_global: int = self.n_sensors - n_wake

        rng = np.random.default_rng(self.seed)

        # ---- helper: 1-D LHS sampling in [low, high) returning n integer indices ----
        def _lhs_int(n: int, low: float, high: float, rng_: np.random.Generator) -> np.ndarray:
            """Return n integer pixel indices drawn with LHS stratification."""
            span = high - low
            seg  = span / n
            starts = low + np.arange(n) * seg
            # shuffle segment assignment
            order = rng_.permutation(n)
            positions = starts[order] + rng_.uniform(0, seg, size=n)
            return np.clip(positions, low, high - 1).astype(int)

        # ---- wake-region sensors (80%) ----
        y_wake = _lhs_int(n_wake,   float(self.wake_y_min), float(self.wake_y_max + 1), rng)
        x_wake = _lhs_int(n_wake,   0.,                     float(W),                   rng)

        # ---- global sensors (20%) ----
        y_global = _lhs_int(n_global, 0., float(H), rng)
        x_global = _lhs_int(n_global, 0., float(W), rng)

        # ---- concatenate and shuffle ----
        y_all = np.concatenate([y_wake,  y_global])
        x_all = np.concatenate([x_wake,  x_global])
        perm  = rng.permutation(self.n_sensors)
        sensor_positions = np.stack([y_all[perm], x_all[perm]], axis=1)   # shape (N, 2): (y, x)

        tensor = torch.from_numpy(sensor_positions).cuda().int()
        # clamp for safety
        tensor[:, 0].clamp_(0, H - 1)
        tensor[:, 1].clamp_(0, W - 1)
        return tensor
