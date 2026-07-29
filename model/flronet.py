from typing import List, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange

from .transolver2D import Model as TransolverModel


class SpectralConv2d(nn.Module):

    def __init__(self, embedding_dim: int, n_hmodes: int, n_wmodes: int):
        super().__init__()
        self.embedding_dim: int = embedding_dim
        self.n_hmodes: int = n_hmodes
        self.n_wmodes: int = n_wmodes
        self.scale: float = 0.02    
        self.weights_real = nn.Parameter(
            self.scale * torch.randn(2, embedding_dim, embedding_dim, n_hmodes, n_wmodes, dtype=torch.float)
        )
        self.weights_imag = nn.Parameter(
            self.scale * torch.randn(2, embedding_dim, embedding_dim, n_hmodes, n_wmodes, dtype=torch.float)
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert input.ndim == 4
        n_frames, embedding_dim, H, W = input.shape
        assert embedding_dim == self.embedding_dim

        padded_H: int = self.next_power_of_2(H)
        padded_W: int = self.next_power_of_2(W)
        padded_input: torch.Tensor = F.pad(input=input, pad=(0, padded_W - W, 0, padded_H - H), mode='constant', value=0)
        # FFT
        fourier_coeff: torch.Tensor = torch.fft.rfft2(padded_input, dim=(2, 3), norm="ortho")
        output_real = torch.zeros((n_frames, embedding_dim, H, W), device=input.device)
        output_imag = torch.zeros((n_frames, embedding_dim, H, W), device=input.device)

        pos_freq_slice: Tuple[slice, slice, slice, slice] = (
            slice(None), slice(None), slice(None, self.n_hmodes), slice(None, self.n_wmodes)
        )
        neg_freq_slice: Tuple[slice, slice, slice, slice] = (
            slice(None), slice(None), slice(-self.n_hmodes, None), slice(None, self.n_wmodes)
        )
        output_real[pos_freq_slice], output_imag[pos_freq_slice] = self.complex_mul(
            input_real=fourier_coeff.real[pos_freq_slice], 
            input_imag=fourier_coeff.imag[pos_freq_slice],
            weights_real=self.weights_real[0],
            weights_imag=self.weights_imag[0],
        )
        output_real[neg_freq_slice], output_imag[neg_freq_slice] = self.complex_mul(
            input_real=fourier_coeff.real[neg_freq_slice], 
            input_imag=fourier_coeff.imag[neg_freq_slice],
            weights_real=self.weights_real[1],
            weights_imag=self.weights_imag[1],
        )
        # IFFT
        output: torch.Tensor = torch.complex(real=output_real, imag=output_imag)
        output = torch.fft.irfft2(input=output, s=(H, W), dim=(2, 3), norm="ortho")
        assert output.shape == input.shape == (n_frames, embedding_dim, H, W)
        return output

    @staticmethod
    def complex_mul(
        input_real: torch.Tensor,
        input_imag: torch.Tensor,
        weights_real: torch.Tensor,
        weights_imag: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ops: str = 'nihw,iohw->nohw'
        real_part: torch.Tensor = (
            torch.einsum(ops, input_real, weights_real) - torch.einsum(ops, input_imag, weights_imag)
        )
        imag_part: torch.Tensor = (
            torch.einsum(ops, input_real, weights_imag) + torch.einsum(ops, input_imag, weights_real)
        )
        return real_part, imag_part

    @staticmethod
    def next_power_of_2(x: int) -> int:
        return 1 if x == 0 else 2 ** (x - 1).bit_length()


class AFNOLayer(nn.Module):
    def __init__(self, embedding_dim, img_size=(48, 128), patch_size=(8, 8)):
        super().__init__()
        self.hidden_size = embedding_dim
        self.img_size = img_size
        self.patch_size = patch_size
        self.a = img_size[0] // patch_size[0]
        self.b = img_size[1] // patch_size[1]

        self.num_blocks = 8
        self.block_size = self.hidden_size // self.num_blocks
        assert self.hidden_size % self.num_blocks == 0

        self.scale = 0.02
        self.w1 = torch.nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size, self.block_size))
        self.b1 = torch.nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size))
        self.w2 = torch.nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size, self.block_size))
        self.b2 = torch.nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size))
        self.relu = nn.ReLU()
        self.bias = nn.Conv1d(self.hidden_size, self.hidden_size, 1)
        self.softshrink = 0.01

    def multiply(self, input, weights):
        return torch.einsum('...bd,bdk->...bk', input, weights)

    def forward(self, x):
        B, N, C = x.shape
        a, b = self.a, self.b

        if self.bias:
            bias = self.bias(x.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            bias = torch.zeros(x.shape, device=x.device)

        x = x.reshape(B, a, b, C).float()

        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        x = x.reshape(B, x.shape[1], x.shape[2], self.num_blocks, self.block_size)

        x_real_1 = F.relu(self.multiply(x.real, self.w1[0]) - self.multiply(x.imag, self.w1[1]) + self.b1[0])
        x_imag_1 = F.relu(self.multiply(x.real, self.w1[1]) + self.multiply(x.imag, self.w1[0]) + self.b1[1])
        x_real_2 = self.multiply(x_real_1, self.w2[0]) - self.multiply(x_imag_1, self.w2[1]) + self.b2[0]
        x_imag_2 = self.multiply(x_real_1, self.w2[1]) + self.multiply(x_imag_1, self.w2[0]) + self.b2[1]

        x = torch.stack([x_real_2, x_imag_2], dim=-1).float()
        x = F.softshrink(x, lambd=self.softshrink) if self.softshrink else x

        x = torch.view_as_complex(x)
        x = x.reshape(B, x.shape[1], x.shape[2], self.hidden_size)
        x = torch.fft.irfft2(x, s=(a, b), dim=(1, 2), norm='ortho')
        x = x.reshape(B, N, C)

        x = x + bias
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=(48, 128), patch_size=(8, 8), in_chans=64, embed_dim=768):
        super().__init__()
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class DePatchEmbed(nn.Module):
    def __init__(self, img_size=(48, 128), patch_size=(8, 8), out_chans=64, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.out_chans = out_chans
        self.patch_dim = patch_size[0] * patch_size[1] * out_chans
        self.proj = nn.Linear(embed_dim, self.patch_dim)

    def forward(self, x):
        x = self.proj(x)
        h_grid = self.img_size[0] // self.patch_size[0]
        w_grid = self.img_size[1] // self.patch_size[1]
        x = rearrange(
            x,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=h_grid,
            w=w_grid,
            p1=self.patch_size[0],
            p2=self.patch_size[1],
            c=self.out_chans
        )
        return x


class FNOBranchNet(nn.Module):

    def __init__(self, n_channels: int, n_fno_layers: int, n_hmodes: int, n_wmodes: int, embedding_dim: int, 
                 resolution: Tuple[int, int] = (48, 128), n_timeframes: int = 5, is_afno: bool = False, is_TC: bool = True):
        super().__init__()
        self.n_channels: int = n_channels
        self.n_timeframes: int = n_timeframes
        self.n_fno_layers: int = n_fno_layers
        self.n_hmodes: int = n_hmodes
        self.n_wmodes: int = n_wmodes
        self.embedding_dim: int = embedding_dim
        self.resolution = resolution
        self.is_afno = is_afno
        self.is_TC = is_TC
        
        in_chans_total = n_timeframes * n_channels if is_TC else n_channels
        
        patch_size = (8, 8) if resolution[0] % 8 == 0 and resolution[1] % 8 == 0 else (resolution[0], resolution[1])

        self.embedding_layer = nn.Sequential(
            nn.Linear(in_features=in_chans_total, out_features=128),
            nn.GELU(),
            nn.Linear(in_features=128, out_features=256),
            nn.GELU(),
            nn.Linear(in_features=256, out_features=embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(in_features=embedding_dim, out_features=128),
            nn.GELU(),
            nn.Linear(in_features=128, out_features=128),
            nn.GELU(),
            nn.Linear(in_features=128, out_features=in_chans_total),
        ) 

        if self.is_afno:
            self.patch_embed = PatchEmbed(img_size=resolution, patch_size=patch_size, in_chans=in_chans_total, embed_dim=768)
            self.num_patches = self.patch_embed.num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, 768))
            self.de_patch_embed = DePatchEmbed(img_size=resolution, patch_size=patch_size, out_chans=in_chans_total, embed_dim=768)

            self.spectral_conv_layers = nn.ModuleList(
                modules=[AFNOLayer(embedding_dim=768, img_size=resolution, patch_size=patch_size) for _ in range(n_fno_layers)]
            )

        else:
            self.spectral_conv_layers = nn.ModuleList(
                modules=[SpectralConv2d(embedding_dim=embedding_dim, n_hmodes=n_hmodes, n_wmodes=n_wmodes) for _ in range(n_fno_layers)]
            )
            self.Ws = nn.ModuleList([
                nn.Conv2d(in_channels=embedding_dim, out_channels=embedding_dim, kernel_size=1)
                for _ in range(n_fno_layers)
            ])

    def forward(self, sensor_values: torch.Tensor, out_resolution: Tuple[int, int]) -> torch.Tensor:
        batch_size, in_timeframes, n_channels, in_H, in_W = sensor_values.shape
        assert n_channels == self.n_channels
        assert in_timeframes == self.n_timeframes
        
        if self.is_TC:
            flattened_sensor_value: torch.Tensor = sensor_values.flatten(start_dim=1, end_dim=2)
        else:
            flattened_sensor_value: torch.Tensor = sensor_values.flatten(start_dim=0, end_dim=1)
        
        if self.is_afno:
            output = flattened_sensor_value
        else:
            output = self.embedding_layer(flattened_sensor_value.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        if out_resolution != (in_H, in_W):
            output = F.interpolate(input=output, size=out_resolution, mode='bilinear', align_corners=False)

        if self.is_afno:
            output = self.patch_embed(output)
            output = output + self.pos_embed
            for i in range(self.n_fno_layers):
                spectral_conv_layer = self.spectral_conv_layers[i]
                output = spectral_conv_layer(output)
            output = self.de_patch_embed(output)

        else:   
            for i in range(self.n_fno_layers):
                spectral_conv_layer: SpectralConv2d = self.spectral_conv_layers[i]
                out1: torch.Tensor = spectral_conv_layer(input=output)
                W: nn.Conv2d = self.Ws[i]
                out2: torch.Tensor = W(input=output)
                output = out1 + out2
                if i < self.n_fno_layers - 1:
                    output = F.gelu(output)
            output = self.decoder(output.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)      
            
        out_H, out_W = out_resolution
        output = output.reshape(batch_size, self.n_timeframes, self.n_channels, out_H, out_W)
        return output


class TransolverBranchNet(nn.Module):
    def __init__(
        self, 
        n_channels: int, 
        n_layers: int, 
        n_hidden: int, 
        n_head: int, 
        resolution: Tuple[int, int], 
        n_timeframes: int = 5,
        slice_num: int = 32,
        out_dim: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.resolution = resolution
        self.H, self.W = resolution
        
        grid_x = torch.linspace(0, 1, self.H)
        grid_y = torch.linspace(0, 1, self.W)
        grid_x, grid_y = torch.meshgrid(grid_x, grid_y, indexing='ij')
        self.register_buffer('grid', torch.stack([grid_x, grid_y], dim=-1).reshape(1, self.H * self.W, 2))

        in_chans_total = n_timeframes * n_channels
        out_chans_total = n_timeframes * out_dim

        self.model = TransolverModel(
            space_dim=2,
            n_layers=n_layers,
            n_hidden=n_hidden,
            n_head=n_head,
            fun_dim=in_chans_total,
            out_dim=out_chans_total,
            slice_num=slice_num,
            H=self.H,
            W=self.W,
            dropout=dropout,
            unified_pos=False
        )

    def forward(self, sensor_values: torch.Tensor, out_resolution: Tuple[int, int] | None = None) -> torch.Tensor:
        batch_size, in_timeframes, n_channels, in_H, in_W = sensor_values.shape
        assert n_channels == self.n_channels
        
        v: torch.Tensor = sensor_values.flatten(start_dim=1, end_dim=2)
        
        if (in_H, in_W) != self.resolution:
            v = F.interpolate(input=v, size=self.resolution, mode='bilinear', align_corners=False)
            curr_H, curr_W = self.resolution
        else:
            curr_H, curr_W = in_H, in_W
            
        fx = v.permute(0, 2, 3, 1).reshape(batch_size, curr_H * curr_W, in_timeframes * n_channels)
        x = self.grid.repeat(batch_size, 1, 1)
        
        output = self.model(x, fx)
        
        output = output.reshape(batch_size, curr_H, curr_W, -1).permute(0, 3, 1, 2)
        
        if out_resolution is not None and out_resolution != (curr_H, curr_W):
            output = F.interpolate(input=output, size=out_resolution, mode='bilinear', align_corners=False)
            final_H, final_W = out_resolution
        else:
            final_H, final_W = curr_H, curr_W
            
        output = output.reshape(batch_size, in_timeframes, -1, final_H, final_W)
        return output


class SinusoidEmbedding(nn.Module):

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim: int = embedding_dim

        self.register_buffer('w', 1. / torch.pow(
            input=torch.tensor(10_000., dtype=torch.float),
            exponent=torch.arange(0, embedding_dim, 2, dtype=torch.float) / embedding_dim,
        ))

    def forward(self, timeframes: torch.Tensor) -> torch.Tensor:
        assert timeframes.ndim == 2
        batch_size, n_timeframes = timeframes.shape
        timeframes = timeframes.unsqueeze(-1)
        sinusoid = torch.zeros(*timeframes.shape[:-1], self.embedding_dim, device=timeframes.device)
        sinusoid[:, :, 0::2] = torch.sin(timeframes * self.w)
        sinusoid[:, :, 1::2] = torch.cos(timeframes * self.w)
        assert sinusoid.shape == (batch_size, n_timeframes, self.embedding_dim)
        return sinusoid


class TrunkNet(nn.Module):
    def __init__(self, embedding_dim: int, n_outputs: int, is_cross_attn: bool = True):
        super().__init__()
        self.embedding_dim: int = embedding_dim
        self.n_outputs: int = n_outputs
        self.scale: float = 1.0 / math.sqrt(embedding_dim)
        self.is_cross_attn: bool = is_cross_attn

        self.query_mlps = nn.ModuleList(
            modules=[
                nn.Sequential(
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.GELU(),
                    nn.Linear(embedding_dim, embedding_dim),
                )
                for _ in range(n_outputs)
            ]
        )
        self.key_mlps = nn.ModuleList(
            modules=[
                nn.Sequential(
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.GELU(),
                    nn.Linear(embedding_dim, embedding_dim),
                )
                for _ in range(n_outputs)
            ]
        )
        self.mlps = nn.ModuleList(
            modules=[
                nn.Sequential(
                    nn.Linear(embedding_dim, embedding_dim),
                    nn.GELU(),
                    nn.Linear(embedding_dim, embedding_dim),
                )
                for _ in range(n_outputs)
            ]
        )

    def forward(
        self,
        fullstate_time_embeddings: torch.Tensor,
        sensor_time_embeddings: torch.Tensor,
    ) -> List[torch.Tensor]:
        assert fullstate_time_embeddings.ndim == sensor_time_embeddings.ndim == 3
        assert fullstate_time_embeddings.shape[0] == sensor_time_embeddings.shape[0]
        assert fullstate_time_embeddings.shape[2] == sensor_time_embeddings.shape[2] == self.embedding_dim
        batch_size: int = fullstate_time_embeddings.shape[0]
        n_fullstate_timeframes: int = fullstate_time_embeddings.shape[1]
        n_sensor_timeframes: int = sensor_time_embeddings.shape[1]

        outputs: List[torch.Tensor] = []
        for i in range(self.n_outputs):
            if self.is_cross_attn:
                Q = self.query_mlps[i](fullstate_time_embeddings)
                K = self.key_mlps[i](sensor_time_embeddings)

                attn = torch.softmax(
                    torch.einsum('nfe,nse->nfs', Q, K) * self.scale,
                    dim=-1,
                )
            else:
                mlp = self.mlps[i]
                attn = torch.einsum(
                    'nse,nfe->nfs',
                    mlp(sensor_time_embeddings),
                    mlp(fullstate_time_embeddings),
                )

            assert attn.shape == (batch_size, n_fullstate_timeframes, n_sensor_timeframes)
            outputs.append(attn)
        return outputs


class _MeanFieldBase(nn.Module):
    def __init__(self, n_channels: int, time_embedding_dim: int = 32):
        super().__init__()
        self.n_channels = n_channels
        self.time_embedding_dim = time_embedding_dim
        self.time_embed = SinusoidEmbedding(embedding_dim=time_embedding_dim)
        self.temporal_proj = nn.Linear(time_embedding_dim, 1, bias=True)
        nn.init.zeros_(self.temporal_proj.weight)
        nn.init.zeros_(self.temporal_proj.bias)

    def _temporal_weights(
        self,
        sensor_times: torch.Tensor,
        fullstate_times: torch.Tensor,
    ) -> torch.Tensor:
        dt = fullstate_times.unsqueeze(2) - sensor_times.unsqueeze(1)
        B, T_f, T_s = dt.shape
        dt_flat = dt.reshape(B, T_f * T_s)
        e = self.time_embed(dt_flat).reshape(B, T_f, T_s, self.time_embedding_dim)
        logits = self.temporal_proj(e).squeeze(-1)
        return F.softmax(logits, dim=-1)

    def _spatial_process(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        sensor_values: torch.Tensor,
        sensor_times: torch.Tensor,
        fullstate_times: torch.Tensor,
    ) -> torch.Tensor:
        assert sensor_values.ndim == 5
        B, T_s, C, H, W = sensor_values.shape
        T_f = fullstate_times.shape[1]
        w = self._temporal_weights(sensor_times, fullstate_times)
        x = torch.einsum('bfs,bschw->bfchw', w, sensor_values)
        x = x.reshape(B * T_f, C, H, W)
        x = self._spatial_process(x)
        return x.reshape(B, T_f, C, H, W)


class MeanFieldNet(_MeanFieldBase):
    def __init__(self, n_channels: int, hidden_channels: int = 32, time_embedding_dim: int = 32):
        super().__init__(n_channels=n_channels, time_embedding_dim=time_embedding_dim)

        def _res_block(ch_in: int, ch_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(ch_in, ch_out, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, ch_out), num_channels=ch_out),
                nn.GELU(),
                nn.Conv2d(ch_out, ch_out, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, ch_out), num_channels=ch_out),
            )

        self.stem = nn.Conv2d(n_channels, hidden_channels, kernel_size=1, bias=True)
        self.res1 = _res_block(hidden_channels, hidden_channels)
        self.res2 = _res_block(hidden_channels, hidden_channels)
        self.res3 = _res_block(hidden_channels, hidden_channels)
        self.head = nn.Conv2d(hidden_channels, n_channels, kernel_size=1, bias=True)
        self.act  = nn.GELU()
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _spatial_process(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.stem(x))
        x = self.act(self.res1(x) + x)
        x = self.act(self.res2(x) + x)
        x = self.act(self.res3(x) + x)
        return self.head(x)


class FNOMeanFieldNet(_MeanFieldBase):
    def __init__(
        self,
        n_channels: int,
        n_fno_layers: int,
        n_hmodes: int,
        n_wmodes: int,
        embedding_dim: int,
        time_embedding_dim: int = 32,
    ):
        super().__init__(n_channels=n_channels, time_embedding_dim=time_embedding_dim)
        self.n_fno_layers = n_fno_layers

        self.lift = nn.Sequential(
            nn.Linear(n_channels, 128),  nn.GELU(),
            nn.Linear(128, 256),         nn.GELU(),
            nn.Linear(256, embedding_dim),
        )
        self.spectral_convs = nn.ModuleList([
            SpectralConv2d(embedding_dim, n_hmodes, n_wmodes)
            for _ in range(n_fno_layers)
        ])
        self.Ws = nn.ModuleList([
            nn.Conv2d(embedding_dim, embedding_dim, kernel_size=1)
            for _ in range(n_fno_layers)
        ])
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 128), nn.GELU(),
            nn.Linear(128, 128),           nn.GELU(),
            nn.Linear(128, n_channels),
        )

    def _spatial_process(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for i in range(self.n_fno_layers):
            x = self.spectral_convs[i](x) + self.Ws[i](x)
            if i < self.n_fno_layers - 1:
                x = F.gelu(x)
        x = self.decoder(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x


class AFNOMeanFieldNet(_MeanFieldBase):
    def __init__(
        self,
        n_channels: int,
        n_fno_layers: int,
        resolution: Tuple[int, int],
        time_embedding_dim: int = 32,
    ):
        super().__init__(n_channels=n_channels, time_embedding_dim=time_embedding_dim)
        self.n_fno_layers = n_fno_layers
        patch_size = (8, 8) if resolution[0] % 8 == 0 and resolution[1] % 8 == 0 else resolution
        layer_embed_dim = 768

        self.patch_embed    = PatchEmbed(img_size=resolution, patch_size=patch_size,
                                         in_chans=n_channels, embed_dim=layer_embed_dim)
        self.pos_embed      = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, layer_embed_dim))
        self.afno_layers    = nn.ModuleList([
            AFNOLayer(embedding_dim=layer_embed_dim, img_size=resolution, patch_size=patch_size)
            for _ in range(n_fno_layers)
        ])
        self.de_patch_embed = DePatchEmbed(img_size=resolution, patch_size=patch_size,
                                           out_chans=n_channels, embed_dim=layer_embed_dim)

    def _spatial_process(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        for layer in self.afno_layers:
            x = layer(x)
        return self.de_patch_embed(x)


class VoronoiMeanFieldNet(_MeanFieldBase):
    def __init__(self, n_channels: int, time_embedding_dim: int = 32):
        super().__init__(n_channels=n_channels, time_embedding_dim=time_embedding_dim)

    def _spatial_process(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _BaseFLRONet(nn.Module):

    _MEAN_FIELD_MODES = ('operator', 'voronoi_output', 'branch_output', 'none')

    def __init__(
        self,
        n_channels: int,
        embedding_dim: int,
        n_stacked_networks: int,
        is_cross_attn: bool = True,
        use_mean_field: str = 'operator',
        mean_field_hidden: int = 32,
        mean_field_time_embed_dim: int = 32,
    ):
        super().__init__()
        if isinstance(use_mean_field, bool):
            _use_mean_field_str: str = 'operator' if use_mean_field else 'none'
        else:
            _use_mean_field_str = use_mean_field
        assert _use_mean_field_str in self._MEAN_FIELD_MODES, (
            f"use_mean_field must be one of {self._MEAN_FIELD_MODES}, got '{use_mean_field}'"
        )
        self.n_channels: int = n_channels
        self.embedding_dim: int = embedding_dim
        self.n_stacked_networks: int = n_stacked_networks
        self.use_mean_field: str = _use_mean_field_str
        self.mean_field_hidden: int = mean_field_hidden
        self.mean_field_time_embed_dim: int = mean_field_time_embed_dim
        self.is_cross_attn: bool = is_cross_attn
        self.sinusoid_embedding = SinusoidEmbedding(embedding_dim=embedding_dim)
        self.trunk_net = TrunkNet(
            embedding_dim=embedding_dim,
            n_outputs=n_stacked_networks,
            is_cross_attn=is_cross_attn,
        )
        _mode = self.use_mean_field
        if _mode in ('operator', 'branch_output'):
            self.mean_field_net = MeanFieldNet(
                n_channels=n_channels,
                hidden_channels=mean_field_hidden,
                time_embedding_dim=mean_field_time_embed_dim,
            )
            self.bias = None
        elif _mode == 'voronoi_output':
            self.mean_field_net = VoronoiMeanFieldNet(
                n_channels=n_channels,
                time_embedding_dim=mean_field_time_embed_dim,
            )
            self.bias = None
        else:
            self.mean_field_net = None
            self.bias = nn.Parameter(data=torch.zeros(n_channels, 1, 1))

    def forward(
        self,
        sensor_timeframes: torch.Tensor,
        sensor_values: torch.Tensor,
        fullstate_timeframes: torch.Tensor,
        out_resolution: Tuple[int, int] | None = None,
    ) -> torch.Tensor:
        assert sensor_timeframes.ndim == fullstate_timeframes.ndim == 2
        assert sensor_timeframes.shape[0] == sensor_values.shape[0] == fullstate_timeframes.shape[0]
        batch_size, n_sensor_timeframes = sensor_timeframes.shape
        n_fullstate_timeframes: int = fullstate_timeframes.shape[1]
        
        assert sensor_values.ndim == 5
        in_H, in_W = sensor_values.shape[-2:]
        assert sensor_values.shape == (batch_size, n_sensor_timeframes, self.n_channels, in_H, in_W)

        if out_resolution is None:
            out_H, out_W = in_H, in_W
        else:
            out_H, out_W = out_resolution

        fullstate_time_embeddings: torch.Tensor = self.sinusoid_embedding(timeframes=fullstate_timeframes)
        sensor_time_embeddings: torch.Tensor = self.sinusoid_embedding(timeframes=sensor_timeframes)
        
        trunk_outputs: List[torch.Tensor] = self.trunk_net(
            fullstate_time_embeddings=fullstate_time_embeddings, sensor_time_embeddings=sensor_time_embeddings
        )
        assert len(trunk_outputs) == self.n_stacked_networks

        branch_outputs: List[torch.Tensor] = []
        for i in range(self.n_stacked_networks):
            branch_net = self.branch_nets[i]
            branch_output: torch.Tensor = branch_net(sensor_values=sensor_values, out_resolution=(out_H, out_W))
            assert branch_output.shape == (batch_size, n_sensor_timeframes, self.n_channels, out_H, out_W)
            branch_outputs.append(branch_output)

        output: torch.Tensor = torch.zeros(
            batch_size, n_fullstate_timeframes, self.n_channels, out_H, out_W,
            device=sensor_values.device
        )
        for i in range(self.n_stacked_networks):
            output += torch.einsum('nfs,nschw->nfchw', trunk_outputs[i], branch_outputs[i])

        if self.mean_field_net is not None and sensor_values.ndim == 5:
            if self.use_mean_field == 'branch_output':
                mean_field_input: torch.Tensor = sum(branch_outputs)
            else:
                mean_field_input = sensor_values

            mu = self.mean_field_net(
                sensor_values=mean_field_input,
                sensor_times=sensor_timeframes,
                fullstate_times=fullstate_timeframes,
            )
            if mu.shape[-2:] != (out_H, out_W):
                mu = F.interpolate(
                    mu.flatten(0, 1), size=(out_H, out_W), mode='bilinear', align_corners=False
                ).reshape(batch_size, n_fullstate_timeframes, self.n_channels, out_H, out_W)
            output = output + mu
        else:
            output = output + self.bias

        return output

    def freeze_branchnets(self):
        for branch_net in self.branch_nets:
            for param in branch_net.parameters():
                param.requires_grad = False

    def freeze_trunknets(self):
        for trunk_net in self.trunk_nets:
            for param in trunk_net.parameters():
                param.requires_grad = False

    def freeze_bias(self):
        self.bias.requires_grad = False


class CATONetAFNO(_BaseFLRONet):

    def __init__(
        self,
        n_channels: int,
        n_fno_layers: int,
        embedding_dim: int,
        n_stacked_networks: int,
        resolution: Tuple[int, int] = (48, 128),
        is_cross_attn: bool = False,
        use_mean_field: str = 'operator',
        mean_field_hidden: int = 32,
        mean_field_time_embed_dim: int = 32,
    ):
        super().__init__(
            n_channels=n_channels,
            embedding_dim=embedding_dim,
            n_stacked_networks=n_stacked_networks,
            is_cross_attn=is_cross_attn,
            use_mean_field=use_mean_field,
            mean_field_hidden=mean_field_hidden,
            mean_field_time_embed_dim=mean_field_time_embed_dim,
        )
        self.n_fno_layers: int = n_fno_layers
        self.resolution = resolution

        self.branch_nets = nn.ModuleList(
            modules=[
                FNOBranchNet(
                    n_channels=n_channels,
                    n_fno_layers=n_fno_layers,
                    n_hmodes=1,
                    n_wmodes=1,
                    embedding_dim=embedding_dim,
                    resolution=resolution,
                    is_afno=True,
                )
                for _ in range(n_stacked_networks)
            ]
        )

        if self.use_mean_field in ('operator', 'branch_output'):
            self.mean_field_net = AFNOMeanFieldNet(
                n_channels=n_channels,
                n_fno_layers=n_fno_layers,
                resolution=resolution,
                time_embedding_dim=mean_field_time_embed_dim,
            )
        elif self.use_mean_field == 'voronoi_output':
            self.mean_field_net = VoronoiMeanFieldNet(
                n_channels=n_channels,
                time_embedding_dim=mean_field_time_embed_dim,
            )


class CATONetTransolver(_BaseFLRONet):

    def __init__(
        self,
        n_channels: int, n_layers: int, n_hidden: int, n_head: int,
        embedding_dim: int, n_stacked_networks: int, resolution: Tuple[int, int] = (48, 128), n_timeframes: int = 5,
        slice_num: int = 32, dropout: float = 0.0, is_cross_attn: bool = False,
        use_mean_field: str = 'operator', mean_field_hidden: int = 32, mean_field_time_embed_dim: int = 32,
    ):
        super().__init__(
            n_channels=n_channels,
            embedding_dim=embedding_dim,
            n_stacked_networks=n_stacked_networks,
            is_cross_attn=is_cross_attn,
            use_mean_field=use_mean_field,
            mean_field_hidden=mean_field_hidden,
            mean_field_time_embed_dim=mean_field_time_embed_dim,
        )
        self.n_layers = n_layers
        self.n_hidden = n_hidden
        self.n_head = n_head
        self.resolution = resolution
        self.n_timeframes = n_timeframes
        self.slice_num = slice_num
        self.dropout = dropout

        self.branch_nets = nn.ModuleList(
            modules=[
                TransolverBranchNet(
                    n_channels=n_channels, n_layers=n_layers, n_hidden=n_hidden, n_head=n_head,
                    resolution=resolution, n_timeframes=n_timeframes, slice_num=slice_num, out_dim=n_channels, dropout=dropout
                )
                for _ in range(n_stacked_networks)
            ]
        )


class FLRONetFNO(_BaseFLRONet):

    def __init__(
        self,
        n_channels: int, n_fno_layers: int, n_hmodes: int, n_wmodes: int, 
        embedding_dim: int, n_stacked_networks: int, resolution: Tuple[int, int] = (48, 128),
        is_TC: bool = True, is_cross_attn: bool = False, use_mean_field: str = 'operator',
        mean_field_hidden: int = 32, mean_field_time_embed_dim: int = 32,
    ):
        super().__init__(
            n_channels=n_channels,
            embedding_dim=embedding_dim,
            n_stacked_networks=n_stacked_networks,
            is_cross_attn=is_cross_attn,
            use_mean_field=use_mean_field,
            mean_field_hidden=mean_field_hidden,
            mean_field_time_embed_dim=mean_field_time_embed_dim,
        )
        self.n_fno_layers: int = n_fno_layers
        self.n_hmodes: int = n_hmodes
        self.n_wmodes: int = n_wmodes
        self.resolution = resolution
        self.is_TC = is_TC

        self.branch_nets = nn.ModuleList(
            modules=[
                FNOBranchNet(
                    n_channels=n_channels, n_fno_layers=n_fno_layers, n_hmodes=n_hmodes, n_wmodes=n_wmodes, 
                    embedding_dim=embedding_dim, resolution=resolution, is_afno=False, is_TC=is_TC,
                )
                for _ in range(n_stacked_networks)
            ]
        )

        if self.use_mean_field in ('operator', 'branch_output'):
            self.mean_field_net = FNOMeanFieldNet(
                n_channels=n_channels,
                n_fno_layers=n_fno_layers,
                n_hmodes=n_hmodes,
                n_wmodes=n_wmodes,
                embedding_dim=embedding_dim,
                time_embedding_dim=mean_field_time_embed_dim,
            )
        elif self.use_mean_field == 'voronoi_output':
            self.mean_field_net = VoronoiMeanFieldNet(
                n_channels=n_channels,
                time_embedding_dim=mean_field_time_embed_dim,
            )


class FNO(nn.Module):
    def __init__(
        self,
        n_channels: int, n_fno_layers: int, n_hmodes: int, n_wmodes: int, 
        embedding_dim: int, n_timeframes: int = 5,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_fno_layers = n_fno_layers
        self.n_hmodes = n_hmodes
        self.n_wmodes = n_wmodes
        self.embedding_dim = embedding_dim
        self.n_timeframes = n_timeframes

        in_chans_total = n_timeframes * n_channels

        self.embedding_layer = nn.Sequential(
            nn.Linear(in_features=in_chans_total, out_features=128),
            nn.GELU(),
            nn.Linear(in_features=128, out_features=256),
            nn.GELU(),
            nn.Linear(in_features=256, out_features=embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(in_features=embedding_dim, out_features=128),
            nn.GELU(),
            nn.Linear(in_features=128, out_features=128),
            nn.GELU(),
            nn.Linear(in_features=128, out_features=in_chans_total),
        ) 
        self.spectral_conv_layers = nn.ModuleList(
            modules=[SpectralConv2d(embedding_dim=embedding_dim, n_hmodes=n_hmodes, n_wmodes=n_wmodes) for _ in range(n_fno_layers)]
        )
        self.Ws = nn.ModuleList([
            nn.Conv2d(in_channels=embedding_dim, out_channels=embedding_dim, kernel_size=1)
            for _ in range(n_fno_layers)
        ])

    def forward(
        self,
        sensor_timeframes: torch.Tensor,
        sensor_values: torch.Tensor,
        fullstate_timeframes: torch.Tensor,
        out_resolution: Tuple[int, int] | None = None,
    ) -> torch.Tensor:
        batch_size, n_sensor_timeframes, n_channels, in_H, in_W = sensor_values.shape
        assert n_sensor_timeframes == self.n_timeframes
        assert n_channels == self.n_channels
        
        x = sensor_values.flatten(start_dim=1, end_dim=2)
        
        x = self.embedding_layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        for i in range(self.n_fno_layers):
            x1 = self.spectral_conv_layers[i](x)
            x2 = self.Ws[i](x)
            x = x1 + x2
            if i < self.n_fno_layers - 1:
                x = F.gelu(x)
        
        x = self.decoder(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        reconstructed_frames = x.reshape(batch_size, n_sensor_timeframes, n_channels, in_H, in_W)

        if out_resolution is not None and out_resolution != (in_H, in_W):
            reconstructed_frames = F.interpolate(
                input=reconstructed_frames.flatten(0, 1), 
                size=out_resolution, 
                mode='bilinear', 
                align_corners=False
            ).reshape(batch_size, n_sensor_timeframes, n_channels, *out_resolution)
            out_H, out_W = out_resolution
        else:
            out_H, out_W = in_H, in_W

        n_fullstate_timeframes = fullstate_timeframes.shape[1]
        output = torch.zeros(
            batch_size, n_fullstate_timeframes, n_channels, out_H, out_W, 
            device=sensor_values.device
        )
        
        for b in range(batch_size):
            times = sensor_timeframes[b]
            for t_idx in range(n_fullstate_timeframes):
                target_t = fullstate_timeframes[b, t_idx]
                
                idx = torch.searchsorted(times, target_t)
                
                if idx == 0:
                    t_prev, t_next = times[0], times[1]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, 0] + w_next * reconstructed_frames[b, 1]
                elif idx == len(times):
                    t_prev, t_next = times[-2], times[-1]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, -2] + w_next * reconstructed_frames[b, -1]
                else:
                    t_prev = times[idx-1]
                    t_next = times[idx]
                    weight_next = (target_t - t_prev) / (t_next - t_prev)
                    weight_prev = 1.0 - weight_next
                    output[b, t_idx] = weight_prev * reconstructed_frames[b, idx-1] + weight_next * reconstructed_frames[b, idx]
        
        return output


class AFNO(nn.Module):
    def __init__(
        self,
        n_channels: int, n_fno_layers: int, embedding_dim: int, 
        resolution: Tuple[int, int] = (48, 128), n_timeframes: int = 5
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_fno_layers = n_fno_layers
        self.embedding_dim = embedding_dim
        self.resolution = resolution
        self.n_timeframes = n_timeframes

        patch_size = (8, 8) if resolution[0] % 8 == 0 and resolution[1] % 8 == 0 else (resolution[0], resolution[1])

        layer_embed_dim = 768
        in_chans_total = n_timeframes * n_channels
        
        self.patch_embed = PatchEmbed(img_size=resolution, patch_size=patch_size, in_chans=in_chans_total, embed_dim=layer_embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, layer_embed_dim))
        
        self.spectral_conv_layers = nn.ModuleList(
            modules=[AFNOLayer(embedding_dim=layer_embed_dim, img_size=resolution, patch_size=patch_size) for _ in range(n_fno_layers)]
        )
        
        self.de_patch_embed = DePatchEmbed(img_size=resolution, patch_size=patch_size, out_chans=in_chans_total, embed_dim=layer_embed_dim)

    def forward(
        self,
        sensor_timeframes: torch.Tensor,
        sensor_values: torch.Tensor,
        fullstate_timeframes: torch.Tensor,
        out_resolution: Tuple[int, int] | None = None,
    ) -> torch.Tensor:
        batch_size, n_sensor_timeframes, n_channels, in_H, in_W = sensor_values.shape
        assert n_sensor_timeframes == self.n_timeframes
        
        x = sensor_values.flatten(start_dim=1, end_dim=2)
        
        if (in_H, in_W) != self.resolution:
            x = F.interpolate(input=x, size=self.resolution, mode='bilinear', align_corners=False)
            curr_H, curr_W = self.resolution
        else:
            curr_H, curr_W = in_H, in_W

        x = self.patch_embed(x)
        x = x + self.pos_embed
        for layer in self.spectral_conv_layers:
            x = layer(x)
        x = self.de_patch_embed(x)

        reconstructed_frames = x.reshape(batch_size, n_sensor_timeframes, n_channels, curr_H, curr_W)

        if out_resolution is not None and out_resolution != (curr_H, curr_W):
            reconstructed_frames = F.interpolate(
                input=reconstructed_frames.flatten(0, 1), 
                size=out_resolution, 
                mode='bilinear', 
                align_corners=False
            ).reshape(batch_size, n_sensor_timeframes, n_channels, *out_resolution)
            out_H, out_W = out_resolution
        else:
            out_H, out_W = curr_H, curr_W

        n_fullstate_timeframes = fullstate_timeframes.shape[1]
        output = torch.zeros(batch_size, n_fullstate_timeframes, n_channels, out_H, out_W, device=sensor_values.device)
        
        for b in range(batch_size):
            times = sensor_timeframes[b]
            for t_idx in range(n_fullstate_timeframes):
                target_t = fullstate_timeframes[b, t_idx]
                idx = torch.searchsorted(times, target_t)
                if idx == 0:
                    t_prev, t_next = times[0], times[1]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, 0] + w_next * reconstructed_frames[b, 1]
                elif idx == len(times):
                    t_prev, t_next = times[-2], times[-1]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, -2] + w_next * reconstructed_frames[b, -1]
                else:
                    t_prev, t_next = times[idx-1], times[idx]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, idx-1] + w_next * reconstructed_frames[b, idx]
        
        return output


class Transolver(nn.Module):
    def __init__(
        self, 
        n_channels: int, n_layers: int, n_hidden: int, n_head: int, 
        resolution: Tuple[int, int], n_timeframes: int = 5,
        slice_num: int = 32, dropout: float = 0.0,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_layers = n_layers
        self.n_hidden = n_hidden
        self.n_head = n_head
        self.resolution = resolution
        self.H, self.W = resolution
        self.n_timeframes = n_timeframes
        self.slice_num = slice_num
        self.dropout = dropout
        
        grid_x = torch.linspace(0, 1, self.H)
        grid_y = torch.linspace(0, 1, self.W)
        grid_x, grid_y = torch.meshgrid(grid_x, grid_y, indexing='ij')
        self.register_buffer('grid', torch.stack([grid_x, grid_y], dim=-1).reshape(1, self.H * self.W, 2))

        in_chans_total = n_timeframes * n_channels

        self.model = TransolverModel(
            space_dim=2, n_layers=n_layers, n_hidden=n_hidden, n_head=n_head,
            fun_dim=in_chans_total, out_dim=in_chans_total, slice_num=slice_num,
            H=self.H, W=self.W, dropout=dropout, unified_pos=False
        )

    def forward(
        self,
        sensor_timeframes: torch.Tensor,
        sensor_values: torch.Tensor,
        fullstate_timeframes: torch.Tensor,
        out_resolution: Tuple[int, int] | None = None,
    ) -> torch.Tensor:
        batch_size, n_sensor_timeframes, n_channels, in_H, in_W = sensor_values.shape
        assert n_sensor_timeframes == self.n_timeframes
        
        v = sensor_values.flatten(start_dim=1, end_dim=2)
        
        if (in_H, in_W) != self.resolution:
            v = F.interpolate(input=v, size=self.resolution, mode='bilinear', align_corners=False)
            curr_H, curr_W = self.resolution
        else:
            curr_H, curr_W = in_H, in_W
            
        fx = v.permute(0, 2, 3, 1).reshape(batch_size, curr_H * curr_W, -1)
        x_coord = self.grid.repeat(batch_size, 1, 1)
        
        output = self.model(x_coord, fx)
        output = output.reshape(batch_size, curr_H, curr_W, -1).permute(0, 3, 1, 2)
        
        reconstructed_frames = output.reshape(batch_size, n_sensor_timeframes, n_channels, curr_H, curr_W)

        if out_resolution is not None and out_resolution != (curr_H, curr_W):
            reconstructed_frames = F.interpolate(
                input=reconstructed_frames.flatten(0, 1), 
                size=out_resolution, mode='bilinear', align_corners=False
            ).reshape(batch_size, n_sensor_timeframes, n_channels, *out_resolution)
            out_H, out_W = out_resolution
        else:
            out_H, out_W = curr_H, curr_W

        n_fullstate_timeframes = fullstate_timeframes.shape[1]
        final_output = torch.zeros(batch_size, n_fullstate_timeframes, n_channels, out_H, out_W, device=sensor_values.device)
        
        for b in range(batch_size):
            times = sensor_timeframes[b]
            for t_idx in range(n_fullstate_timeframes):
                target_t = fullstate_timeframes[b, t_idx]
                idx = torch.searchsorted(times, target_t)
                if idx == 0:
                    t_prev, t_next = times[0], times[1]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    final_output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, 0] + w_next * reconstructed_frames[b, 1]
                elif idx == len(times):
                    t_prev, t_next = times[-2], times[-1]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    final_output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, -2] + w_next * reconstructed_frames[b, -1]
                else:
                    t_prev, t_next = times[idx-1], times[idx]
                    w_next = (target_t - t_prev) / (t_next - t_prev)
                    final_output[b, t_idx] = (1.0 - w_next) * reconstructed_frames[b, idx-1] + w_next * reconstructed_frames[b, idx]
        
        return final_output

# Aliases for backward compatibility
FLRONetAFNO = CATONetAFNO
FLRONetTransolver = CATONetTransolver

