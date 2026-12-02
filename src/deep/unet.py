"""Lightweight UNet for lane segmentation (PyTorch).

Input : image tensor  (B, 3, H, W)   H and W must be divisible by 16
Output: lane logits   (B, 1, H, W)   apply sigmoid -> probability that a pixel is a lane marking

Print the layer-by-layer description (shapes and parameters) with:
    python src/deep/unet.py
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Conv3x3 -> BatchNorm -> ReLU, twice. The basic building block of the UNet."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, base=16):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16  # 16, 32, 64, 128, 256

        # ---- Encoder (contracting path): extract features, shrink the image ----
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)                       # halves height and width

        # ---- Bottleneck: the most abstract features, smallest resolution ----
        self.bottleneck = DoubleConv(c4, c5)

        # ---- Decoder (expanding path): enlarge the image back, using skip connections ----
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)   # doubles height and width
        self.dec4 = DoubleConv(c4 * 2, c4)                # c4 (upsampled) + c4 (skip) channels in
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        # ---- Output head: 1x1 convolution -> one score per pixel ----
        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)                                 # full resolution
        e2 = self.enc2(self.pool(e1))                     # 1/2
        e3 = self.enc3(self.pool(e2))                     # 1/4
        e4 = self.enc4(self.pool(e3))                     # 1/8
        b = self.bottleneck(self.pool(e4))                # 1/16

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))    # skip connection from e4
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))   # skip connection from e3
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))   # skip connection from e2
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))   # skip connection from e1
        return self.head(d1)                              # logits (no sigmoid here)


def describe(model, input_shape=(1, 3, 256, 512)):
    """Print the output shape and parameter count of every main layer."""
    rows = []

    def hook(name):
        def fn(module, inp, out):
            n_params = sum(p.numel() for p in module.parameters())
            rows.append((name, tuple(out.shape), n_params))
        return fn

    handles = []
    for name, module in model.named_children():
        handles.append(module.register_forward_hook(hook(name)))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in handles:
        h.remove()

    print(f"{'layer':<12}{'output shape (B,C,H,W)':<28}{'parameters':>12}")
    print("-" * 52)
    print(f"{'input':<12}{str(input_shape):<28}{0:>12,}")
    for name, shape, n in rows:
        print(f"{name:<12}{str(shape):<28}{n:>12,}")
    total = sum(p.numel() for p in model.parameters())
    print("-" * 52)
    print(f"Total parameters: {total:,}")


if __name__ == "__main__":
    describe(UNet())
