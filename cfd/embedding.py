from abc import ABC, abstractmethod
from typing import List, Tuple
from functools import cached_property
import random

import torch


class SensorEmbedding(ABC):

    def __init__(
        self,
        resolution: Tuple[int, int],
        sensor_positions: torch.Tensor, 
        dropout_probabilities: List[float] = [], 
        noise_level: float = 0.,
    ):
        self.resolution: Tuple[int, int] = resolution
        self.H, self.W = self.resolution
        assert sensor_positions.ndim == 2 and sensor_positions.shape[1] == 2
        self.sensor_positions: torch.Tensor = sensor_positions.float()
        assert sum(dropout_probabilities) <= 1, "Dropout probabilities must sum to less than 1"
        self.n_max_dropout_sensors: int = len(dropout_probabilities)
        self.dropout_probabilities: List[float] = [1. - sum(dropout_probabilities)] + dropout_probabilities
        self.noise_level: float = noise_level
        self.S: int = sensor_positions.shape[0]  # Number of sensors

    @abstractmethod
    def __call__(self, data: torch.Tensor, seed: int = 0) -> torch.Tensor:
        pass


class Voronoi(SensorEmbedding):

    def __call__(self, data: torch.Tensor, seed: int = 0) -> torch.Tensor:
        N, T, C, H, W = data.shape
        assert (H, W) == (self.H, self.W)

        device = self.sensor_positions.device
        data = data.float()
        random.seed(seed)
        torch.manual_seed(seed)
        n_dropout_sensors: torch.LongTensor = torch.multinomial(
            torch.tensor(self.dropout_probabilities, device=device),
            num_samples=N * T, replacement=True,
        ).reshape(N, T)
        masks: torch.Tensor = torch.ones((N, T, self.S), dtype=torch.bool, device=device)
        for i in range(N):
            for t in range(T):
                n_sensors_to_drop: int = n_dropout_sensors[i, t].item()
                if n_sensors_to_drop > 0:
                    dropout_indices = torch.randperm(self.S, device=device)[:n_sensors_to_drop]
                    masks[i, t, dropout_indices] = False

        del n_dropout_sensors
        masks = masks.unsqueeze(-1).expand(N, T, self.S, H * W)
        assert masks.shape == (N, T, self.S, H * W)
        precomputed_distances_masked: torch.Tensor = self.precomputed_distances.unsqueeze(0).unsqueeze(0).expand(N, T, self.S, H * W)
        assert precomputed_distances_masked.shape == (N, T, self.S, H * W)
        precomputed_distances_masked = precomputed_distances_masked.masked_fill(mask=~masks, value=float('inf'))
        assert precomputed_distances_masked.shape == (N, T, self.S, H * W)
        nearest_sensor_per_position: torch.Tensor = torch.argmin(precomputed_distances_masked, dim=2)
        del precomputed_distances_masked
        assert nearest_sensor_per_position.shape == (N, T, H * W)
        
        assigned_sensor_per_position: torch.Tensor = self.sensor_positions[nearest_sensor_per_position.reshape(-1)].long()
        assert assigned_sensor_per_position.shape == (N * T * H * W, 2)
        assigned_sensor_per_position = assigned_sensor_per_position.reshape(N, T, H, W, 2)
        del nearest_sensor_per_position
        
        h_indices: torch.LongTensor = assigned_sensor_per_position[..., 0]
        w_indices: torch.LongTensor = assigned_sensor_per_position[..., 1]
        output: torch.Tensor = torch.empty_like(data)
        noisy_data: torch.Tensor = data + torch.randn_like(data) * self.noise_level * data.abs()
        for i in range(N):
            for t in range(T):
                output[i, t] = noisy_data[i, t, :, h_indices[i, t], w_indices[i, t]]

        assert output.shape == data.shape == (N, T, C, H, W)
        return output

    @cached_property
    def precomputed_distances(self) -> torch.Tensor:
        device = self.sensor_positions.device
        grid_h, grid_w = torch.meshgrid(
            torch.arange(self.H, device=device), torch.arange(self.W, device=device),
            indexing='ij',
        )
        grid_positions: torch.Tensor = torch.stack(tensors=[grid_h, grid_w], dim=2).reshape(self.H * self.W, 2).float()
        differences: torch.Tensor = self.sensor_positions.unsqueeze(1) - grid_positions.unsqueeze(0)
        assert differences.shape == (self.S, self.H * self.W, 2)
        distance: torch.Tensor = (differences ** 2).sum(dim=2).sqrt()
        assert distance.shape == (self.S, self.H * self.W)
        return distance


class SoftVoronoi(SensorEmbedding):

    def __init__(
        self,
        resolution: Tuple[int, int],
        sensor_positions: torch.Tensor,
        dropout_probabilities: List[float] = [],
        noise_level: float = 0.,
        k: int = 4,
        alpha: float = 2.0,
    ):
        super().__init__(
            resolution=resolution,
            sensor_positions=sensor_positions,
            dropout_probabilities=dropout_probabilities,
            noise_level=noise_level,
        )
        self.k = k
        self.alpha = alpha

    def __call__(self, data: torch.Tensor, seed: int = 0) -> torch.Tensor:
        N, T, C, H, W = data.shape
        assert (H, W) == (self.H, self.W)
        device = data.device

        data = data.float()
        random.seed(seed)
        torch.manual_seed(seed)

        n_dropout_sensors: torch.LongTensor = torch.multinomial(
            torch.tensor(self.dropout_probabilities, device=device),
            num_samples=N * T, replacement=True,
        ).reshape(N, T)

        active_masks: torch.Tensor = torch.ones((N, T, self.S), dtype=torch.bool, device=device)
        for i in range(N):
            for t in range(T):
                n_drop: int = n_dropout_sensors[i, t].item()
                if n_drop > 0:
                    drop_idx = torch.randperm(self.S, device=device)[:n_drop]
                    active_masks[i, t, drop_idx] = False
        del n_dropout_sensors

        noisy_data: torch.Tensor = data + torch.randn_like(data) * self.noise_level * data.abs()
        sp = self.sensor_positions.to(device).long()
        sensor_vals = noisy_data[:, :, :, sp[:, 0], sp[:, 1]]

        dist_all = self.precomputed_distances.to(device)
        output = torch.empty(N, T, C, H * W, device=device)

        for i in range(N):
            for t in range(T):
                dist = dist_all.clone()
                dropped = ~active_masks[i, t]
                dist[dropped, :] = float('inf')

                n_active = int(active_masks[i, t].sum().item())
                k_eff = min(self.k, n_active)

                topk_dist, topk_idx = torch.topk(dist, k=k_eff, dim=0, largest=False)
                eps = 1e-6
                weights = 1.0 / (topk_dist.pow(self.alpha) + eps)
                weights = weights / weights.sum(dim=0, keepdim=True)

                sv = sensor_vals[i, t]
                sv_topk = sv[:, topk_idx]
                output[i, t] = (sv_topk * weights.unsqueeze(0)).sum(dim=1)

        output = output.reshape(N, T, C, H, W)
        assert output.shape == data.shape
        return output

    @cached_property
    def precomputed_distances(self) -> torch.Tensor:
        device = self.sensor_positions.device
        grid_h, grid_w = torch.meshgrid(
            torch.arange(self.H, device=device), torch.arange(self.W, device=device),
            indexing='ij',
        )
        grid_positions = torch.stack([grid_h, grid_w], dim=2).reshape(self.H * self.W, 2).float()
        differences = self.sensor_positions.unsqueeze(1) - grid_positions.unsqueeze(0)
        assert differences.shape == (self.S, self.H * self.W, 2)
        distance = (differences ** 2).sum(dim=2).sqrt()
        assert distance.shape == (self.S, self.H * self.W)
        return distance


class Mask(SensorEmbedding):

    def __call__(self, data: torch.Tensor, seed: int = 0) -> torch.Tensor:
        N, T, C, H, W = data.shape
        assert (H, W) == (self.H, self.W)

        data = data.float()
        random.seed(seed)
        torch.manual_seed(seed)
        noisy_data: torch.Tensor = data + torch.randn_like(data) * self.noise_level * data.abs()
        output: torch.Tensor = torch.zeros_like(data, dtype=torch.float)
        for i in range(N):
            for t in range(T):
                n_dropout_sensors: int = random.choices(
                    population=range(0, self.n_max_dropout_sensors + 1, 1), weights=self.dropout_probabilities, k=1
                )[0]
                dropout_indices: torch.Tensor = torch.randperm(self.S)[:n_dropout_sensors]
                mask: torch.Tensor = torch.ones(self.S, dtype=torch.bool)
                mask[dropout_indices] = False
                remaining_sensor_positions: torch.Tensor = self.sensor_positions[mask].long()
                n_remaining_sensors: int = self.S - n_dropout_sensors
                assert remaining_sensor_positions.shape == (n_remaining_sensors, 2)
                h_indices: torch.Tensor = remaining_sensor_positions[:, 0]
                w_indices: torch.Tensor = remaining_sensor_positions[:, 1]
                output[i, t, :, h_indices, w_indices] = noisy_data[i, t, :, h_indices, w_indices]
        
        assert output.shape == data.shape == (N, T, C, H, W)
        return output


class Vector(SensorEmbedding):

    def __call__(self, data: torch.Tensor, seed: int = 0) -> torch.Tensor:
        N, T, C, H, W = data.shape
        assert (H, W) == (self.H, self.W)

        data = data.float()
        random.seed(seed)
        torch.manual_seed(seed)
        noisy_data: torch.Tensor = data + torch.randn_like(data) * self.noise_level * data.abs()
        output: torch.Tensor = torch.zeros((N, T, C, self.S), dtype=torch.float, device=data.device)
        for i in range(N):
            for t in range(T):
                n_dropout_sensors: int = random.choices(
                    population=range(0, self.n_max_dropout_sensors + 1, 1), weights=self.dropout_probabilities, k=1
                )[0]
                dropout_indices: torch.Tensor = torch.randperm(self.S)[:n_dropout_sensors]
                mask: torch.Tensor = torch.ones(self.S, dtype=torch.bool)
                mask[dropout_indices] = False
                remaining_sensor_positions: torch.Tensor = self.sensor_positions[mask].long()
                n_remaining_sensors: int = self.S - n_dropout_sensors
                assert remaining_sensor_positions.shape == (n_remaining_sensors, 2)
                h_indices: torch.Tensor = remaining_sensor_positions[:, 0]
                w_indices: torch.Tensor = remaining_sensor_positions[:, 1]
                output[i, t, :, mask] = noisy_data[i, t, :, h_indices, w_indices]
        
        assert output.shape == (N, T, C, self.S)
        return output
