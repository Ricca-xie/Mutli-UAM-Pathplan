import math
import torch.nn as nn
import torch
import math
import torch.nn.functional as F

"""SHISRCNet: Super-resolution And Classification Network For Low-resolution Breast Cancer Histopathology Image"""

class oneConv(nn.Module):
    # 卷积+ReLU函数
    def __init__(self, in_channels, out_channels, kernel_sizes, paddings, dilations):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size = kernel_sizes, padding = paddings, dilation = dilations, bias=False),###, bias=False
            # nn.BatchNorm2d(out_channels),
            # nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class MSFblock(nn.Module):
    def __init__(self, in_channels):
        super(MSFblock, self).__init__()
        out_channels = in_channels
        self.convmap1 = nn.Sequential(
            nn.Conv1d(in_channels,in_channels,kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(128)
        )
        self.convmap2 = nn.Sequential(
            nn.Conv1d(in_channels,in_channels,kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(128)
        )
        self.convmap3 = nn.Sequential(
            nn.Conv1d(in_channels,in_channels,kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(128)
        )
        self.convmap4 = nn.Sequential(
            nn.Conv1d(in_channels,in_channels,kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(128)
        )
        self.convmap5 = nn.Sequential(
            nn.Conv1d(in_channels,in_channels,kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(128)
        )
        self.convmap6 = nn.Sequential(
            nn.Conv1d(in_channels,in_channels,kernel_size=3, padding=1),
            nn.AdaptiveAvgPool1d(128)
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),)
            #nn.Dropout(0.5))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.softmax = nn.Softmax(dim = 2)
        self.Sigmoid = nn.Sigmoid()
        self.SE1 = oneConv(in_channels,in_channels,1,0,1)
        self.SE2 = oneConv(in_channels,in_channels,1,0,1)
        self.SE3 = oneConv(in_channels,in_channels,1,0,1)
        self.SE4 = oneConv(in_channels,in_channels,1,0,1)
        self.SE5 = oneConv(in_channels,in_channels,1,0,1)

    def forward(self,x1,x2,x3,x4,x5):
        # x1/x2/x3/x4: (B,C,H,W)
        y1 = self.convmap1(x1).unsqueeze(2)
        y2 = self.convmap2(x2).unsqueeze(2)
        y3 = self.convmap3(x3).unsqueeze(2)
        y4 = self.convmap4(x4).unsqueeze(2)
        y5 = self.convmap5(x5).unsqueeze(2)
        # y6 = self.convmap6(x6).unsqueeze(2)

        # 通过池化聚合全局信息,然后通过1×1conv建模通道相关性: (B,C,H,W)-->GAP-->(B,C,1,1)-->SE1-->(B,C,1,1)

        y1_weight = self.SE1(self.gap(y1))
        y2_weight = self.SE2(self.gap(y2))
        y3_weight = self.SE3(self.gap(y3))
        y4_weight = self.SE4(self.gap(y4))
        y5_weight = self.SE5(self.gap(y5))
        # y6_weight = self.SE5(self.gap(y6))

        # 将多个尺度的全局信息进行拼接: (B,C,4,1)
        weight = torch.cat([y1_weight,y2_weight,y3_weight,y4_weight, y5_weight],2)
        # 首先通过sigmoid函数获得通道描述符表示, 然后通过softmax函数,求每个尺度的权重: (B,C,4,1)--> (B,C,4,1)
        weight = self.softmax(self.Sigmoid(weight))

        # weight[:,:,0]:(B,C,1); (B,C,1)-->unsqueeze-->(B,C,1,1)
        y1_weight = torch.unsqueeze(weight[:,:,0],2)
        y2_weight = torch.unsqueeze(weight[:,:,1],2)
        y3_weight = torch.unsqueeze(weight[:,:,2],2)
        y4_weight = torch.unsqueeze(weight[:,:,3],2)
        y5_weight = torch.unsqueeze(weight[:, :, 4], 2)
        # y6_weight = torch.unsqueeze(weight[:, :, 5], 2)

        # 将权重与对应的输入进行逐元素乘法: (B,C,1,1) * (B,C,H,W)= (B,C,H,W), 然后将多个尺度的输出进行相加
        x_att = y1_weight*y1+y2_weight*y2+y3_weight*y3+y4_weight*y4 + y5_weight*y5
        # return self.project(x_att)
        return x_att


if __name__ == '__main__':
    # (B,C,H,W)
    x0 = torch.rand(1, 64, 106)
    x1 = torch.rand(1, 64, 81)
    x2 = torch.rand(1, 64, 25)
    x3 = torch.rand(1, 64, 192)
    x4 = torch.rand(1, 64, 192)
    Model = MSFblock(in_channels=64)
    out = Model(x0,x1,x2,x3,x4)
    print(out.shape)