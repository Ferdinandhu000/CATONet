import os
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Literal
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam

from common.training import Accumulator, EarlyStopping, Timer, Logger, CheckpointSaver
from cfd.dataset import CFDDataset, DatasetMixin
from cfd.embedding import Voronoi, SoftVoronoi, Mask, Vector
from model import FLRONetFNO, CATONetAFNO, CATONetTransolver, FNO, AFNO, Transolver, FLRONetAFNO, FLRONetTransolver

from common.plotting import plot_frame
from common.functional import compute_velocity_field


class Worker:

    def __init__(self):
        raise ValueError('Base Worker class is not meant to be instantiated')

    def _validate_inputs(
        self,
        sensor_timeframes: torch.Tensor, sensor_frames: torch.Tensor,
        fullstate_timeframes: torch.Tensor, fullstate_frames: torch.Tensor, 
    ) -> Tuple[int, int, int, int, int, int]:
        assert fullstate_frames.ndim == 5
        assert sensor_timeframes.ndim == 2 and fullstate_timeframes.ndim == 2
        n_sensor_frames, n_fullstate_frames = sensor_timeframes.shape[1], fullstate_timeframes.shape[1]
        assert sensor_frames.shape[0] == fullstate_frames.shape[0]
        batch_size: int = sensor_frames.shape[0]

        assert sensor_frames.ndim == 5
        n_channels, H, W = sensor_frames.shape[-3:]
        assert sensor_frames.shape == (batch_size, n_sensor_frames, n_channels, H, W)
        assert fullstate_frames.shape == (batch_size, n_fullstate_frames, n_channels, H, W)

    def _validate_embedding_generator(self, embedding_generator: Voronoi | SoftVoronoi | Mask | Vector) -> None:
        assert isinstance(embedding_generator, (Voronoi, SoftVoronoi, Mask))


class Trainer(Worker):

    def __init__(
        self, 
        net: FLRONetFNO | FLRONetAFNO | FLRONetTransolver | FNO | AFNO | Transolver,
        lr: float,
        train_dataset: CFDDataset,
        val_dataset: CFDDataset,
        train_batch_size: int,
        val_batch_size: int,
    ):
        self.net: FLRONetFNO | FLRONetAFNO | FLRONetTransolver | FNO | AFNO | Transolver = net
        self.lr: float = lr
        self.train_dataset: CFDDataset = train_dataset
        self.val_dataset: CFDDataset = val_dataset
        self.train_batch_size: int = train_batch_size
        self.val_batch_size: int = val_batch_size

        self.mask = None

        self._validate_embedding_generator(embedding_generator=train_dataset.embedding_generator)
        self._validate_embedding_generator(embedding_generator=val_dataset.embedding_generator)
        self.train_dataloader = DataLoader(dataset=train_dataset, batch_size=train_batch_size, shuffle=True)
        self.val_dataloader = DataLoader(dataset=val_dataset, batch_size=val_batch_size, shuffle=False)
        self.loss_function: nn.Module = nn.MSELoss(reduction='sum')

        if torch.cuda.device_count() > 1:
            self.net = nn.DataParallel(self.net).cuda()
        elif torch.cuda.device_count() == 1:
            self.net = self.net.cuda()
        else:
            raise ValueError('No GPUs are found in the system')
        
        self.optimizer = Adam(params=self.net.parameters(), lr=lr)

    def train(
        self, 
        n_epochs: int,
        patience: int,
        tolerance: float,
        checkpoint_path: Optional[str] = None,
        logfile: Optional[str] = None,
        save_frequency: int = 5,
    ) -> None:
        
        train_metrics = Accumulator()
        early_stopping = EarlyStopping(patience, tolerance)
        timer = Timer()
        logger = Logger(logfile=logfile) if logfile is not None else Logger()
        checkpoint_saver = CheckpointSaver(model=self.net, dirpath=checkpoint_path)
        
        self.model_name = self.net.__class__.__name__.lower()
            
        self.net.train()
        
        for epoch in range(1, n_epochs + 1):
            timer.start_epoch(epoch)
            for batch, (
                sensor_timeframes, sensor_frames, fullstate_timeframes, fullstate_frames, _, _
            ) in enumerate(tqdm(self.train_dataloader, desc=f'Epoch {epoch}/{n_epochs}: '), start=1):
                timer.start_batch(epoch, batch)
                self._validate_inputs(sensor_timeframes, sensor_frames, fullstate_timeframes, fullstate_frames)
                self.optimizer.zero_grad()
                
                reconstruction_frames: torch.Tensor = self.net(
                    sensor_timeframes=sensor_timeframes,
                    sensor_values=sensor_frames,
                    fullstate_timeframes=fullstate_timeframes,
                    out_resolution=None,
                )

                total_mse: torch.Tensor = self.loss_function(input=reconstruction_frames, target=fullstate_frames)
                mean_mse: torch.Tensor = total_mse / reconstruction_frames.numel()
                mean_mse.backward()
                self.optimizer.step()
                train_metrics.add(total_mse=total_mse.item(), n_elems=reconstruction_frames.numel())
                timer.end_batch(epoch=epoch)
                train_mean_mse: float = train_metrics['total_mse'] / train_metrics['n_elems']
                logger.log(
                    epoch=epoch, n_epochs=n_epochs, 
                    batch=batch, n_batches=len(self.train_dataloader), took=timer.time_batch(epoch, batch), 
                    mean_train_rmse=train_mean_mse ** 0.5, mean_train_mse=train_mean_mse,
                )

            if checkpoint_path is not None and epoch % save_frequency == 0:
                checkpoint_saver.save(model_states=self.net.state_dict(), filename=f'{self.model_name}{epoch}.pt')

            train_metrics.reset()
            mean_val_mse: float = self.evaluate()
            mean_val_rmse: float = mean_val_mse ** 0.5
            timer.end_epoch(epoch)
            logger.log(
                epoch=epoch, n_epochs=n_epochs, took=timer.time_epoch(epoch), 
                mean_val_rmse=mean_val_rmse, mean_val_mse=mean_val_mse,
            )
            print('=' * 20)

            early_stopping(value=mean_val_rmse)
            if early_stopping:
                print('Early Stopped')
                break

        if checkpoint_path:
            checkpoint_saver.save(model_states=self.net.state_dict(), filename=f'{self.model_name}{epoch}.pt')

    def evaluate(self) -> float:
        val_metrics = Accumulator()
        self.net.eval()
        with torch.no_grad():
            for sensor_timeframes, sensor_frames, fullstate_timeframes, fullstate_frames, _, _ in self.val_dataloader:
                self._validate_inputs(sensor_timeframes, sensor_frames, fullstate_timeframes, fullstate_frames)
                reconstruction_frames: torch.Tensor = self.net(
                    sensor_timeframes=sensor_timeframes,
                    sensor_values=sensor_frames,
                    fullstate_timeframes=fullstate_timeframes,
                    out_resolution=None,
                )

                total_mse: torch.Tensor = self.loss_function(input=reconstruction_frames, target=fullstate_frames)
                val_metrics.add(total_mse=total_mse.item(), n_elems=reconstruction_frames.numel())

        mean_mse: float = val_metrics['total_mse'] / val_metrics['n_elems']
        return mean_mse


class Predictor(Worker, DatasetMixin):

    def __init__(self, net: FLRONetFNO | FLRONetAFNO | FLRONetTransolver | FNO | AFNO | Transolver):
        self.net: FLRONetFNO | FLRONetAFNO | FLRONetTransolver | FNO | AFNO | Transolver = net.cuda()
        self.rmse = nn.MSELoss(reduction='sum')
        self.mae = nn.L1Loss(reduction='sum')
        self.model_name = self.net.__class__.__name__.lower()

    def predict_from_dataset(self, dataset: CFDDataset, is_generate_plots: bool = False) -> None:
        self._validate_embedding_generator(embedding_generator=dataset.embedding_generator)
        self.net.eval()
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        trained_H, trained_W = dataset.resolution
        n_sensors: int = dataset.sensor_positions.shape[0]
        n_dropout_sensors: int = len(dataset.dropout_probabilities)
        n_active_sensors: int = n_sensors - n_dropout_sensors
        rmse_values: List[float] = []
        mae_values: List[float] = []
        L2Loss_values: List[float] = []

        with torch.no_grad():
            for sensor_timeframes, sensor_frames, fullstate_timeframes, fullstate_frames, case_names, sampling_ids in tqdm(dataloader):
                assert len(case_names) == len(sampling_ids) == 1
                case_name: str = case_names[0]
                sampling_id: int = sampling_ids[0]
                self._validate_inputs(sensor_timeframes, sensor_frames, fullstate_timeframes, fullstate_frames)
                
                reconstruction_frames: torch.Tensor = self.net(
                    sensor_timeframes=sensor_timeframes,
                    sensor_values=sensor_frames,
                    fullstate_timeframes=fullstate_timeframes,
                    out_resolution=None,
                )

                sensor_frames = sensor_frames.squeeze(dim=0)
                sensor_timeframes = sensor_timeframes.squeeze(dim=0)
                reconstruction_frames = reconstruction_frames.squeeze(dim=0)
                fullstate_frames = fullstate_frames.squeeze(dim=0)
                fullstate_timeframes = fullstate_timeframes.squeeze(dim=0)
                for frame_idx, timeframe in enumerate(fullstate_timeframes):
                    if timeframe not in sensor_timeframes:
                        sensor_frame = None
                    else:
                        sensor_frame = sensor_frames[sensor_timeframes == timeframe].squeeze(0)
                    reconstruction_frame: torch.Tensor = reconstruction_frames[frame_idx]
                    fullstate_frame: torch.Tensor = fullstate_frames[frame_idx]
                    frame_total_mse: torch.Tensor = self.rmse(
                        input=reconstruction_frame.unsqueeze(0).unsqueeze(0), 
                        target=fullstate_frame.unsqueeze(0).unsqueeze(0),
                    )
                    frame_mean_mse: float = frame_total_mse.item() / fullstate_frame.numel()
                    frame_mean_rmse: float = frame_mean_mse ** 0.5
                    frame_total_mae: torch.Tensor = self.mae(
                        input=reconstruction_frame.unsqueeze(0).unsqueeze(0), 
                        target=fullstate_frame.unsqueeze(0).unsqueeze(0),
                    )
                    frame_mean_mae: float = frame_total_mae.item() / fullstate_frame.numel()

                    L2_numerator = frame_total_mse.item() ** 0.5
                    L2_denominator = torch.linalg.norm(fullstate_frame).item()
                    frame_mean_L2 = L2_numerator / L2_denominator

                    at_timeframe = int(fullstate_timeframes[frame_idx].item())
                    if is_generate_plots:
                        plot_frame(
                            sensor_frame=sensor_frame,
                            fullstate_frame=fullstate_frame, 
                            reconstruction_frame=reconstruction_frame,
                            reduction=lambda x: compute_velocity_field(x, dim=0),
                            title=(
                                f't={at_timeframe * 0.001:.3f}s, '
                                f'active sensors: {str(n_active_sensors).zfill(2)}/{str(n_sensors).zfill(2)}, '
                                f'RMSE: {frame_mean_rmse:.3f}, MAE: {frame_mean_mae:.3f}, L2Loss: {frame_mean_L2:.3f}'
                            ),
                            filename=f'{self.model_name}_{case_name.lower()}s{sampling_id}_f{str(at_timeframe).zfill(3)}_d{n_dropout_sensors}_n{int(dataset.noise_level*100)}_{trained_H}x{trained_W}'
                        )
                    rmse_values.append(frame_mean_rmse)
                    mae_values.append(frame_mean_mae)
                    L2Loss_values.append(frame_mean_L2)

        return sum(rmse_values) / len(rmse_values), sum(mae_values) / len(mae_values), sum(L2Loss_values) / len(L2Loss_values)
