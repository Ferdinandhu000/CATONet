import os
import sys
import pathlib
import time
import warnings
from typing import List, Optional, Dict, TextIO, Any, Tuple, NamedTuple
from collections import defaultdict
import datetime as dt
import copy
import inspect

import torch
import torch.nn as nn


class Accumulator:
    """
    A utility class for accumulating values for multiple metrics.
    """

    def __init__(self) -> None:
        self.__records: defaultdict[str, float] = defaultdict(float)

    def add(self, **kwargs: Any) -> None:
        """
        Add values to the accumulator.

        Parameters:
            - **kwargs: named metric and the value is the amount to add.
        """
        metric: str
        value: float
        for metric, value in kwargs.items():
            self.__records[metric] += value
    
    def reset(self) -> None:
        """
        Reset the accumulator by clearing all recorded metrics.
        """
        self.__records.clear()

    def __getitem__(self, key: str) -> float:
        """
        Retrieve a record by key.

        Parameters:
            - key (str): The record key name.

        Returns:
            - float: The record value.
        """
        return self.__records[key]


class EarlyStopping:
    """
    A simple early stopping utility to terminate training when a monitored metric stops improving.
    """
    
    def __init__(self, patience: int, tolerance: float = 0.) -> None:
        """
        Initializes the EarlyStopping instance.
        """
        self.patience: int = patience
        self.tolerance: float = tolerance
        self.bestscore: float = float('inf')
        self.__counter: int = 0

    def __call__(self, value: float) -> None:
        """
        Update the state of the early stopping mechanism based on the new metric value.
        """
        if value <= self.bestscore + self.tolerance:
            self.bestscore: float = value
            self.__counter: int = 0
        else:
            self.__counter += 1

    def __bool__(self) -> bool:
        return self.__counter >= self.patience


class Timer:
    """
    A class used to time the duration of epochs and batches.
    """
    def __init__(self) -> None:
        self.__epoch_starts: Dict[int, float] = dict()
        self.__epoch_ends: Dict[int, float] = dict()
        self.__batch_starts: Dict[int, Dict[int, float]] = defaultdict(dict)
        self.__batch_ends: Dict[int, Dict[int, float]] = defaultdict(dict)

    def start_epoch(self, epoch: int) -> None:
        self.__epoch_starts[epoch] = time.time()

    def end_epoch(self, epoch: int) -> None:
        self.__epoch_ends[epoch] = time.time()

    def start_batch(self, epoch: int, batch: Optional[int] = None) -> None:
        if batch is None:
            if self.__batch_starts[epoch]:
                batch: int = max(self.__batch_starts[epoch].keys()) + 1
            else:
                batch: int = 1
        self.__batch_starts[epoch][batch] = time.time()
    
    def end_batch(self, epoch: int, batch: Optional[int] = None) -> None:
        if batch is None:
            if self.__batch_starts[epoch]:
                batch: int = max(self.__batch_starts[epoch].keys())
            else:
                raise RuntimeError(f"no batch has started")
        self.__batch_ends[epoch][batch] = time.time()
    
    def time_epoch(self, epoch: int) -> float:
        result: float = self.__epoch_ends[epoch] - self.__epoch_starts[epoch]
        if result > 0:
            return result
        else:
            raise RuntimeError(f"epoch {epoch} ends before starts")
    
    def time_batch(self, epoch: int, batch: int) -> float:
        start = self.__batch_starts[epoch].get(batch)
        end = self.__batch_ends[epoch].get(batch)
        if start is None or end is None:
            return 0.0
        result: float = end - start
        return result if result > 0 else 0.0
        

class Logger:
    """
    A class used to log the training process.
    """
    def __init__(self, logfile: str = f".logs/{dt.datetime.now().strftime('%Y%m%d%H%M%S')}") -> None:
        self.logfile: pathlib.Path = pathlib.Path(logfile)
        os.makedirs(name=self.logfile.parent, exist_ok=True)
        self._file: TextIO = open(self.logfile, mode='w')

    def log(
        self, 
        epoch: int, 
        n_epochs: int, 
        batch: Optional[int] = None, 
        n_batches: Optional[int] = None, 
        took: Optional[float] = None, 
        **kwargs: Any,
    ) -> None:
        suffix: str = ', '.join([f'{metric}: {value:.3e}' for metric, value in kwargs.items()])
        prefix: str = f'Epoch {epoch}/{n_epochs} | '
        if batch is not None:
            prefix += f'Batch {batch}/{n_batches} | '
        if took is not None:
            prefix += f'Took {took:.2f}s | '
        logstring: str = prefix + suffix
        self._file.write(logstring + '\n')

    def __del__(self) -> None:
        self._file.close()


class CheckpointSaver:
    """
    A class used to save PyTorch model checkpoints.
    """
    def __init__(self, model: nn.Module, dirpath: str) -> None:
        self.dirpath: pathlib.Path = pathlib.Path(dirpath)
        self.model_classname: str = model.__class__.__name__
        signature: inspect.Signature = inspect.signature(model.__init__)
        self.model_kwargs: Dict[str, Any] = {
            p: getattr(model, p) for p in signature.parameters.keys() if p != 'self'
        }
        os.makedirs(name=self.dirpath, exist_ok=True)

    def save(self, model_states: Dict[str, Any], filename: str) -> None:
        torch.save(
            obj={
                'model': {
                    'classname' : self.model_classname,
                    'kwargs'    : self.model_kwargs,
                    'states'    : copy.deepcopy(model_states),
                },
            },
            f=os.path.join(self.dirpath, filename)
        )


class CheckpointLoader:
    """
    A class used to load PyTorch model checkpoints.
    """
    def __init__(self, checkpoint_path: str) -> None:
        self.checkpoint_path: str = checkpoint_path
        self.__checkpoint: Dict[str, Any] = torch.load(checkpoint_path, weights_only=False)

        self.model_classname: str = self.__checkpoint['model']['classname']
        self.model_kwargs: Dict[str, Any] = self.__checkpoint['model']['kwargs']

    def load(
        self, 
        scope: Dict[str, Any], 
        ignored_modules: List[str] = [], 
        **overrided_params: Dict[str, Any]
    ) -> nn.Module:
        if self.model_classname not in scope.keys():
            raise ImportError(
                f'{self.model_classname} is not found in the current namespace, you might need to import it first.'
            )
        
        if overrided_params:
            print({'Original': self.model_kwargs, 'Changed params': overrided_params})
            if input('Enter "yes" to confirm new model parameters: ').lower() == 'yes':
                self.model_kwargs.update(overrided_params)
            else:
                sys.exit()
        print(self.model_kwargs)
        model: nn.Module = eval(self.model_classname, scope)(**self.model_kwargs)

        model_states: Dict[str, Any] = self.__checkpoint['model']['states']
        for ignored_module in ignored_modules:
            model_states = {k: v for k, v in model_states.items() if not k.startswith(ignored_module)}

        model_incompatible_keys: NamedTuple = model.load_state_dict(model_states, strict=False)
        if model_incompatible_keys.missing_keys:
            warnings.warn(
                f'Missing keys from the loaded model checkpoint: {model_incompatible_keys.missing_keys}', 
                category=UserWarning
            )
        if model_incompatible_keys.unexpected_keys:
            warnings.warn(
                f'Unexpected keys found in the loaded model checkpoint: {model_incompatible_keys.unexpected_keys}', 
                category=UserWarning
            )
        
        return model
