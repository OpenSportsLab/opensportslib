"""
Copyright 2022 James Hong, Haotian Zhang, Matthew Fisher, Michael Gharbi,
Kayvon Fatahalian

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation and/or
other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from opensportslib.models.utils.common import SingleStageTCN
from .impl.asformer import MyTransformer


class FCPrediction(nn.Module):

    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self._fc_out = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        batch_size, clip_len, _ = x.shape
        return self._fc_out(x.reshape(batch_size * clip_len, -1)).view(
            batch_size, clip_len, -1
        )


class GRUPrediction(nn.Module):

    def __init__(self, feat_dim, num_classes, hidden_dim, num_layers=1):
        super().__init__()
        self._gru = nn.GRU(
            feat_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self._fc_out = FCPrediction(2 * hidden_dim, num_classes)
        self._dropout = nn.Dropout()

    def forward(self, x):
        y, _ = self._gru(x)
        return self._fc_out(self._dropout(y))


class MultiScaleGRUPrediction(nn.Module):
    """GRU* reconstruction from E2E-Spot supplement A.2.

    The released code has no GRU* implementation. We retain its bidirectional
    GRU width and dropout conventions, and add the specified 4/16-frame scales.
    Each coarse branch uses a feature-width projection, ReLU and ceil pooling;
    its outputs repeat back to the original frame axis before classification.
    """

    def __init__(self, feat_dim, num_classes, hidden_dim):
        super().__init__()
        self._scales = (4, 16)
        self._gru = nn.GRU(feat_dim, hidden_dim, batch_first=True, bidirectional=True)
        self._coarse = nn.ModuleList([
            nn.ModuleDict({
                "projection": nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU()),
                "pool": nn.MaxPool1d(scale, stride=scale, ceil_mode=True),
                "gru": nn.GRU(feat_dim, hidden_dim, batch_first=True, bidirectional=True),
            }) for scale in self._scales
        ])
        self._dropout = nn.Dropout()
        self._fc_out = FCPrediction(6 * hidden_dim, num_classes)

    def forward(self, x):
        fine, _ = self._gru(x)
        outputs = [fine]
        for scale, branch in zip(self._scales, self._coarse):
            pooled = branch["pool"](branch["projection"](x).transpose(1, 2)).transpose(1, 2)
            coarse, _ = branch["gru"](pooled)
            outputs.append(coarse.repeat_interleave(scale, dim=1)[:, :x.shape[1]])
        return self._fc_out(self._dropout(torch.cat(outputs, dim=2)))


class TCNPrediction(nn.Module):

    def __init__(self, feat_dim, num_classes, num_stages=1, num_layers=5):
        super().__init__()

        self._tcn = SingleStageTCN(feat_dim, 256, num_classes, num_layers, True)
        self._stages = None
        if num_stages > 1:
            self._stages = nn.ModuleList(
                [
                    SingleStageTCN(num_classes, 256, num_classes, num_layers, True)
                    for _ in range(num_stages - 1)
                ]
            )

    def forward(self, x):
        x = self._tcn(x)
        if self._stages is None:
            return x
        else:
            outputs = [x]
            for stage in self._stages:
                x = stage(F.softmax(x, dim=2))
                outputs.append(x)
            return torch.stack(outputs, dim=0)


class ASFormerPrediction(nn.Module):

    def __init__(self, feat_dim, num_classes, num_decoders=3, num_layers=5):
        super().__init__()

        r1, r2 = 2, 2
        num_f_maps = 64
        self._net = MyTransformer(
            num_decoders,
            num_layers,
            r1,
            r2,
            num_f_maps,
            feat_dim,
            num_classes,
            channel_masking_rate=0.3,
        )

    def forward(self, x):
        B, T, D = x.shape
        return self._net(
            x.permute(0, 2, 1), torch.ones((B, 1, T), device=x.device)
        ).permute(0, 1, 3, 2)
