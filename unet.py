import metrics
import torch
import torch.fft as fft
from config import RuntimeConfig
from registry import Registry
from torch import nn

models = Registry[type["BaseModel"]]("models")

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UpsampleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.seq(x)

class AttentionUNetGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)

        return x * alpha

class FourierBlock(nn.Module):
    def __init__(self, h, w):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(h, w // 2 + 1) / (h + w))
        self.w2 = nn.Parameter(torch.randn(h, w // 2 + 1) / (h + w))
        self.b1 = nn.Parameter(torch.zeros(h, w // 2 + 1))
        self.b2 = nn.Parameter(torch.zeros(h, w // 2 + 1))
        self.fn = nn.ReLU(inplace=True)

    def forward(self, x):
        f = fft.rfft2(x, norm='ortho')
        f = torch.abs(f)
        f = self.fn(self.w1 * f + self.b1)
        f = self.w2 * f + self.b2
        return fft.irfft2(f, norm='ortho').float()

class BaseLoss(nn.Module):
    def __init__(self):
        super().__init__()

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "BaseLoss":
        raise NotImplementedError

    def get_config(self) -> dict:
        raise NotImplementedError

    def forward(self, predictions, targets, **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def on_epoch_end(self):
        pass

class UNetLoss(BaseLoss):
    def __init__(self, weights, omega, kernel_size = None, sigma = None):
        super().__init__()

        self.register_buffer("weights", weights)
        self.omega = omega
        self.kernel_size = kernel_size
        self.sigma = sigma

        if kernel_size is not None and sigma is not None:
            gauss_kernel = metrics.gaussian_kernel(kernel_size, sigma)
            self.register_buffer("gauss_kernel", gauss_kernel)
            self.loss_fn = self._gaussian_loss
            self.cast_targets = lambda t: t
        else:
            self.gauss_kernel = None
            self.loss_fn = self._standard_loss
            self.cast_targets = lambda t: t.to(dtype=torch.float32)

    def _gaussian_loss(self, preds, targets):
        return metrics.compute_train_loss_unet_gaussian(
            preds, targets, self.weights, self.gauss_kernel, omega=self.omega
        )

    def _standard_loss(self, preds, targets):
        return metrics.compute_train_loss_unet(
            preds, targets, self.weights, omega=self.omega
        )

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "UNetLoss":
        return cls(
            weights = cfg.weights,
            omega = cfg.omega,
            kernel_size = cfg.kernel_size,
            sigma = cfg.sigma
        )

    def get_config(self):
        cfg = {
            'weights': self.weights,
            'omega': self.omega
        }

        if self.kernel_size is not None and self.omega is not None:
            cfg['kernel_size'] = self.kernel_size
            cfg['sigma'] = self.sigma

        return cfg

    def forward(self, predictions, targets, **kwargs):
        return self.loss_fn(predictions, self.cast_targets(targets))

class UNetPPLoss(BaseLoss):
    def __init__(self, weights, omega,
                 gamma=0.5, beta=0.5, supervision_weights=None,
                 kernel_size=None, sigma=None):
        super().__init__()

        self.register_buffer('weights', weights)
        self.omega = omega
        self.gamma = gamma
        self.beta = beta
        self.kernel_size = kernel_size
        self.sigma = sigma

        if supervision_weights is None:
            supervision_weights = torch.ones(3, dtype=torch.float32)
        else:
            supervision_weights = torch.as_tensor(supervision_weights, dtype=torch.float32)

        self.register_buffer("supervision_weights", supervision_weights)

        if kernel_size is not None and sigma is not None:
            gauss_kernel = metrics.gaussian_kernel(kernel_size, sigma)
            self.register_buffer("gauss_kernel", gauss_kernel)
            self.loss_fn = self._gaussian_loss
            self.cast_targets = lambda t: t
        else:
            self.gauss_kernel = None
            self.loss_fn = self._standard_loss
            self.cast_targets = lambda t: t.to(dtype=torch.float32)

    def _gaussian_loss(self, preds, targets):
        return metrics.compute_train_loss_unetpp_gaussian(
            preds, targets, self.weights, self.gauss_kernel, omega=self.omega,
            supervision_weights=self.supervision_weights, gamma=self.gamma
        )

    def _standard_loss(self, preds, targets):
        return metrics.compute_train_loss_unetpp(
            preds, targets, self.weights, omega=self.omega,
            supervision_weights=self.supervision_weights, gamma=self.gamma
        )

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "UNetPPLoss":
        return cls(
            weights = cfg.weights,
            omega = cfg.omega,
            gamma = cfg.gamma,
            beta = cfg.beta,
            supervision_weights = cfg.supervision_weights,
            kernel_size = cfg.kernel_size,
            sigma = cfg.sigma
        )

    def get_config(self):
        cfg = {
            'weights': self.weights,
            'omega': self.omega,
            'gamma': self.gamma,
            'beta': self.beta,
            'supervision_weights': self.supervision_weights.tolist()
        }

        if self.kernel_size is not None and self.sigma is not None:
            cfg['kernel_size'] = self.kernel_size
            cfg['sigma'] = self.sigma

        return cfg

    def forward(self, predictions, targets, **kwargs):
        return self.loss_fn(predictions, self.cast_targets(targets))

    def on_epoch_end(self):
        with torch.no_grad():
            self.supervision_weights.mul_(self.beta)

class BaseModel(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, img_size=(256,512), use_fourier=False):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.fourier = FourierBlock(*img_size) if use_fourier else lambda x: x

    @classmethod
    def build_loss(cls, **kwargs) -> BaseLoss:
        raise NotImplementedError

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "BaseModel":
        raise NotImplementedError

    def get_config(self) -> dict:
        return {
            'in_channels': self.in_channels,
            'num_classes': self.num_classes,
            'fourier': True
        }

    def forward(self, x):
        x = self.fourier(x)
        return x

@models.register("UNet")
class UNet(BaseModel):
    def __init__(self, in_channels=1, num_classes=3, img_size=(256,512), use_fourier=False):
        super().__init__(in_channels, num_classes, img_size, use_fourier)
        
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(512, 1024)

        self.up4 = UpsampleConv(1024, 512)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = UpsampleConv(512, 256)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = UpsampleConv(256, 128)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = UpsampleConv(128, 64)
        self.dec1 = DoubleConv(128, 64)

        self.out_conv = nn.Conv2d(64, num_classes, 1)

    @classmethod
    def build_loss(cls, cfg : "RuntimeConfig"):
        return UNetLoss(
            weights = cfg.weights,
            omega = cfg.omega,
            kernel_size = cfg.kernel_size,
            sigma = cfg.sigma
        )

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "UNet":
        return UNet(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            use_fourier=cfg.use_fourier
        )

    def forward(self, x):
        x = super().forward(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = torch.cat((e4, d4), dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat((e3, d3), dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat((e2, d2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat((e1, d1), dim=1)
        d1 = self.dec1(d1)

        logits = self.out_conv(d1)

        return {
            "main": logits
        }

@models.register("AttentionUNet")
class AttentionUNet(BaseModel):
    def __init__(self, in_channels=1, num_classes=3, img_size=(256,512), use_fourier=False):
        super().__init__(in_channels, num_classes, img_size, use_fourier)

        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(512, 1024)

        self.att1 = AttentionUNetGate(64, 64, 32)
        self.att2 = AttentionUNetGate(128, 128, 64)
        self.att3 = AttentionUNetGate(256, 256, 128)
        self.att4 = AttentionUNetGate(512, 512, 256)

        self.up4 = UpsampleConv(1024, 512)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = UpsampleConv(512, 256)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = UpsampleConv(256, 128)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = UpsampleConv(128, 64)
        self.dec1 = DoubleConv(128, 64)

        self.out_conv = nn.Conv2d(64, num_classes, 1)

    @classmethod
    def build_loss(cls, cfg : "RuntimeConfig"):
        return UNetLoss(
            weights = cfg.weights,
            omega = cfg.omega,
            kernel_size = cfg.kernel_size,
            sigma = cfg.sigma
        )

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "AttentionUNet":
        return AttentionUNet(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            use_fourier=cfg.use_fourier
        )

    def forward(self, x):
        x = super().forward(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        g4 = self.att4(d4, e4)
        d4 = torch.cat((d4, g4), dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        g3 = self.att3(d3, e3)
        d3 = torch.cat((d3, g3), dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        g2 = self.att2(d2, e2)
        d2 = torch.cat((d2, g2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        g1 = self.att1(d1, e1)
        d1 = torch.cat((d1, g1), dim=1)
        d1 = self.dec1(d1)

        logits = self.out_conv(d1)

        return {
            "main": logits
        }

@models.register("UNetPP")
class UNetPP(BaseModel):
    def __init__(self, in_channels=1, num_classes=3, img_size=(256,512), use_fourier=False):
        super().__init__(in_channels, num_classes, img_size, use_fourier)

        # Backbone
        self.x00 = DoubleConv(in_channels, 64)
        self.x10 = DoubleConv(64, 128)
        self.x20 = DoubleConv(128, 256)
        self.x30 = DoubleConv(256, 512)
        self.x40 = DoubleConv(512, 1024)

        self.pool = nn.MaxPool2d(2)

        # Rightmost
        self.x31 = DoubleConv(1536, 512)
        self.x22 = DoubleConv(1024, 256)
        self.x13 = DoubleConv(640, 128)
        self.x04 = DoubleConv(384, 64)

        # Level 1
        self.x01 = DoubleConv(192, 64)
        self.x02 = DoubleConv(256, 64)
        self.x03 = DoubleConv(320, 64)

        # Level 2
        self.x11 = DoubleConv(384, 128)
        self.x12 = DoubleConv(512, 128)

        # Level 3
        self.x21 = DoubleConv(768, 256)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # Outputs
        self.out1 = nn.Conv2d(64, num_classes, 1)
        self.out2 = nn.Conv2d(64, num_classes, 1)
        self.out3 = nn.Conv2d(64, num_classes, 1)
        self.out4 = nn.Conv2d(64, num_classes, 1)

    @classmethod
    def build_loss(cls, cfg : "RuntimeConfig"):
        return UNetPPLoss(
            weights = cfg.weights, omega = cfg.omega,
            gamma = cfg.gamma, beta = cfg.beta,
            supervision_weights = cfg.supervision_weights,
            kernel_size = cfg.kernel_size, sigma = cfg.sigma
        )

    @classmethod
    def from_config(cls, cfg : "RuntimeConfig") -> "UNetPP":
        return UNetPP(
            in_channels=cfg.in_channels,
            num_classes=cfg.num_classes,
            use_fourier=cfg.use_fourier
        )

    def forward(self, x):
        x = super().forward(x)

        e00 = self.x00(x)
        e10 = self.x10(self.pool(e00))
        e20 = self.x20(self.pool(e10))
        e30 = self.x30(self.pool(e20))
        e40 = self.x40(self.pool(e30))

        e31 = self.up(e40)
        e31 = torch.cat((e30, e31), dim=1)
        e31 = self.x31(e31)

        e21 = self.up(e30)
        e21 = torch.cat((e20, e21), dim=1)
        e21 = self.x21(e21)

        e22 = self.up(e31)
        e22 = torch.cat((e20, e21, e22), dim=1)
        e22 = self.x22(e22)

        e11 = self.up(e20)
        e11 = torch.cat((e10, e11), dim=1)
        e11 = self.x11(e11)

        e12 = self.up(e21)
        e12 = torch.cat((e10, e11, e12), dim=1)
        e12 = self.x12(e12)

        e13 = self.up(e22)
        e13 = torch.cat((e10, e11, e12, e13), dim=1)
        e13 = self.x13(e13)

        e01 = self.up(e10)
        e01 = torch.cat((e00, e01), dim=1)
        e01 = self.x01(e01)

        e02 = self.up(e11)
        e02 = torch.cat((e00, e01, e02), dim=1)
        e02 = self.x02(e02)

        e03 = self.up(e12)
        e03 = torch.cat((e00, e01, e02, e03), dim=1)
        e03 = self.x03(e03)

        e04 = self.up(e13)
        e04 = torch.cat((e00, e01, e02, e03, e04), dim=1)
        e04 = self.x04(e04)

        out1 = self.out1(e01)
        out2 = self.out2(e02)
        out3 = self.out3(e03)
        out4 = self.out4(e04)

        return {
            "main": out4,
            "aux": [out1, out2, out3]
        }