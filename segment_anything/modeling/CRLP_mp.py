import torch
import torch.nn as nn

class Channel_Reduction_SelfAttention(nn.Module):
    # 初始化函数，定义 输入通道数in_channels和 减少比率reduction_ratio，默认为16，案例为分别为 64 和 4
    def __init__(self, in_channels, reduction_ratio=16):
        super(Channel_Reduction_SelfAttention, self).__init__()
        # 计算减少后的通道数
        reduced_channels = in_channels // reduction_ratio

        # 定义用于将原始通道数映射到减少后通道数的线性层（Q投影）
        self.query_projection = nn.Linear(in_channels, reduced_channels)
        # 定义用于将原始通道数映射到减少后通道数的线性层（K投影）
        self.key_projection = nn.Linear(in_channels, reduced_channels)
        # 定义用于保持原始通道数不变的线性层（V投影）
        self.value_projection = nn.Linear(in_channels, in_channels)

    def forward(self, x):
        # 获取输入张量的尺寸信息：批次大小、通道数、高度和宽度
        batch_size, channels, height, width = x.size()

        # 将输入张量展平成二维矩阵形式
        input_flat = x.view(batch_size, channels, -1)   # torch.Size([8, 64, 1024])
        # 对展平后的数据在最后一个维度上取最大值，得到每个通道上的最大值
        max_pool, _ = torch.max(input_flat, dim=-1, keepdim=True) # torch.Size([8, 64, 1])

        # Q: torch.Size([8, 64, 1024]) ---> torch.Size([8, 1024, 64]) --->torch.Size([8, 1024, 16]) 【除以4】
        query = self.query_projection(input_flat.permute(0, 2, 1))
        # K: torch.Size([8, 64, 1]) ---> torch.Size([8, 1, 64]) ---> torch.Size([8, 1, 16]) 【除以4】
        key = self.key_projection(max_pool.permute(0, 2, 1))
        # V: torch.Size([8, 64, 1]) ---> torch.Size([8, 1, 64]) ---> torch.Size([8, 1, 64]) 【不变】
        value = self.value_projection(max_pool.permute(0, 2, 1))

        # 通过矩阵乘法来计算注意力图，使用softmax确保权重之和为1
        attention_map = torch.softmax(torch.bmm(query, key.permute(0, 2, 1)), dim=1) # torch.Size([8, 1024, 1])

        # 通过矩阵乘法来计算（注意力图与V），得到最终输出
        out = torch.bmm(attention_map, value)   # torch.Size([8, 1024, 64])

        # 将输出重新塑形回原始输入的形状
        out = out.view(batch_size, channels, height, width)  # 还原成原始形状 (8, 64, 32, 32)
        return out

if __name__ == "__main__":
    input = torch.randn(1, 32, 256, 256)
    CRA = Channel_Reduction_SelfAttention(in_channels=32, reduction_ratio=4)
    output = CRA(input)

    print('input_size:', input.size())
    print('output_size:', output.size())