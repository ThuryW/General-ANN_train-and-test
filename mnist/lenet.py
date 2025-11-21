import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet(nn.Module):
    """
    经典的 LeNet-5 神经网络架构。
    适用于单通道输入 (如 MNIST, 32x32 图像)。
    """
    
    def __init__(self, num_classes=10):
        """
        初始化 LeNet-5 模型层。
        
        Args:
            num_classes (int): 分类的类别数量，默认为 10 (对应 0-9 数字)。
        """
        super(LeNet, self).__init__()
        
        # 1. 卷积特征提取层 (ConvNet)
        # 输入: 1x32x32
        
        # C1: 6个 5x5 卷积核
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2)
        # S2: 2x2 平均池化 (默认 stride=kernel_size=2)
        # 输出: 6x14x14 (因为 32 -> (32-5)/1 + 1 = 28; 28/2 = 14)
        
        # C3: 16个 5x5 卷积核
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        # S4: 2x2 平均池化
        # 输出: 16x5x5 (因为 14 -> (14-5)/1 + 1 = 10; 10/2 = 5)

        # 2. 全连接分类层 (Classifier)
        # 输入: 16 * 5 * 5 = 400 个特征
        
        # F5: 120 个特征的全连接层
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        # F6: 84 个特征的全连接层
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        # 输出层: 类别数个特征的全连接层
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        """
        定义模型的前向传播过程。
        """
        # (1) 卷积层 C1 -> 激活 (ReLU) -> 池化层 S2
        x = F.relu(self.conv1(x))
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        
        # (2) 卷积层 C3 -> 激活 (ReLU) -> 池化层 S4
        x = F.relu(self.conv2(x))
        x = F.avg_pool2d(x, kernel_size=2, stride=2)
        
        # (3) 展平操作：将 16x5x5 的特征图展平成 400 维向量
        # -1 表示保持批量大小不变
        x = torch.flatten(x, 1) # 或者 x.view(x.size(0), -1)
        
        # (4) 全连接层 F5 -> 激活 (ReLU)
        x = F.relu(self.fc1(x))
        
        # (5) 全连接层 F6 -> 激活 (ReLU)
        x = F.relu(self.fc2(x))
        
        # (6) 输出层 F7 (最终的类别分数)
        x = self.fc3(x)
        
        return x

# --- 使用示例 ---
if __name__ == '__main__':
    # 实例化模型
    model = LeNet(num_classes=10)
    print("模型结构:")
    print(model)
    
    # 创建一个模拟的输入张量 (批量大小=64, 1通道, 32x32 图像)
    dummy_input = torch.randn(64, 1, 32, 32)
    
    # 运行前向传播
    output = model(dummy_input)
    
    print("\n输入张量大小:", dummy_input.shape)
    print("输出张量大小:", output.shape)
    print("模型定义成功，输出维度为 (批量大小, 类别数)。")