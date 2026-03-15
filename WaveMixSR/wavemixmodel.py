
import torch.nn as nn
from wavemix import Level1Waveblock

class WaveMix(nn.Module):
    def __init__(
        self,
        *,
        depth,
        mult=2,
        ff_channel=16,
        final_dim=16,
        dropout=0.0,
    ):
        super().__init__()

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                Level1Waveblock(
                    mult=mult,
                    ff_channel=ff_channel,
                    final_dim=final_dim,
                    dropout=dropout,
                )
            )

        self.expand = nn.Sequential(
            nn.ConvTranspose2d(final_dim, int(final_dim / 2), 4, stride=2, padding=1),
            nn.Conv2d(int(final_dim / 2), 3, 1),
        )

        self.conv = nn.Sequential(
            nn.Conv2d(3, int(final_dim / 2), 3, 1, 1),
            nn.Conv2d(int(final_dim / 2), final_dim, 3, 1, 1),
        )

    def forward(self, img):
        x = self.conv(img)

        for attn in self.layers:
            x = attn(x) + x

        out = self.expand(x)

        return out





