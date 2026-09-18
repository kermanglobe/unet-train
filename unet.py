import torch
import torch.nn as nn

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

class UnetPP(nn.Module):
    def __init__(self, in_channels=1, num_classes=3):
        super().__init__()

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

    def forward(self, x):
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

        return [out1, out2, out3, out4]