import torch
import torch.nn as nn
import torch.nn.functional as F

class DINN_30Neuron(nn.Module):
    """
    根据 Bourse et al. (2017) 论文描述的用于 MNIST 的 30 神经元网络架构。
    这是一个简单的 MLP 结构，激活函数已修改为 Hard Sigmoid。
    
    网络结构: 784 (输入) -> 30 (隐藏层, Hard Sigmoid) -> 10 (输出)
    """
    
    def __init__(self, input_size=784, hidden_size=30, num_classes=10):
        """
        Args:
            input_size (int): 输入特征数 (28 * 28 = 784)。
            hidden_size (int): 隐藏层神经元数 (30)。
            num_classes (int): 输出类别数 (10)。
        """
        super(DINN_30Neuron, self).__init__()
        
        # 隐藏层: 输入 784, 输出 30
        self.fc1 = nn.Linear(input_size, hidden_size)
        
        # 激活函数: Hard Sigmoid
        # 替代了论文中原始的 Sign 函数
        self.hardsigmoid = nn.Hardsigmoid()
        
        # 输出层: 输入 30, 输出 10
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        前向传播。
        
        Args:
            x (Tensor): 输入张量，应为 (Batch, 1, 28, 28) 或 (Batch, 784)。
        """
        # 1. 展平操作: 将 28x28 图像展平为 784 维向量
        # -1 表示保持批量大小不变
        x = torch.flatten(x, 1)
        
        # 2. 隐藏层计算 (线性变换)
        x = self.fc1(x)
        
        # 3. Hard Sigmoid 激活函数 (替代了 Sign function)
        x = self.hardsigmoid(x) 
        
        # 4. 输出层计算 (最终的类别 Logits)
        x = self.fc2(x)
        
        return x

# --- 使用示例 ---
if __name__ == '__main__':
    # 实例化模型
    model = DINN_30Neuron()
    print("模型结构:")
    print(model)
    
    # 创建一个模拟的输入张量 (批量大小=64, 1通道, 28x28 图像)
    # MNIST 图像通常是 28x28
    dummy_input = torch.randn(64, 1, 28, 28) 
    
    # 运行前向传播
    output = model(dummy_input)
    
    print("\n输入张量大小:", dummy_input.shape)
    print("输出张量大小 (Batch, Classes):", output.shape)