import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== Basic Block ====================
class BasicBlock(nn.Module):
    """
    ResNet基本残差块 (用于ResNet-20/32/44/56/110)
    不使用bottleneck结构
    """
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        
        # 第一个卷积层
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        
        # 第二个卷积层
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        
        # Shortcut连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


# ==================== ResNet for CIFAR-10 ====================
class ResNet_CIFAR(nn.Module):
    """
    ResNet for CIFAR-10/100
    输入: 32x32的RGB图像
    
    论文: "Deep Residual Learning for Image Recognition"
    """
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet_CIFAR, self).__init__()
        self.in_planes = 16
        
        # 初始卷积层 (CIFAR专用, 不下采样)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, 
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # 三个stage
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        
        # 全局平均池化和全连接层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(64 * block.expansion, num_classes)
        
        # 权重初始化
        self._initialize_weights()
    
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', 
                                       nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 初始卷积
        out = F.relu(self.bn1(self.conv1(x)))  # 32x32x16
        
        # 三个stage
        out = self.layer1(out)  # 32x32x16
        out = self.layer2(out)  # 16x16x32
        out = self.layer3(out)  # 8x8x64
        
        # 全局平均池化
        out = self.avgpool(out)  # 1x1x64
        out = out.view(out.size(0), -1)
        
        # 全连接层
        out = self.linear(out)
        
        return out


# ==================== 工厂函数 ====================
def ResNet20(num_classes=10):
    """
    ResNet-20 for CIFAR-10/100
    总层数: 1 + 3*2*3 + 1 = 20
    参数量: ~0.27M
    """
    return ResNet_CIFAR(BasicBlock, [3, 3, 3], num_classes=num_classes)


def ResNet32(num_classes=10):
    """
    ResNet-32 for CIFAR-10/100
    总层数: 1 + 5*2*3 + 1 = 32
    参数量: ~0.46M
    """
    return ResNet_CIFAR(BasicBlock, [5, 5, 5], num_classes=num_classes)


def ResNet44(num_classes=10):
    """
    ResNet-44 for CIFAR-10/100
    总层数: 1 + 7*2*3 + 1 = 44
    参数量: ~0.66M
    """
    return ResNet_CIFAR(BasicBlock, [7, 7, 7], num_classes=num_classes)


def ResNet56(num_classes=10):
    """
    ResNet-56 for CIFAR-10/100
    总层数: 1 + 9*2*3 + 1 = 56
    参数量: ~0.85M
    """
    return ResNet_CIFAR(BasicBlock, [9, 9, 9], num_classes=num_classes)


def ResNet110(num_classes=10):
    """
    ResNet-110 for CIFAR-10/100
    总层数: 1 + 18*2*3 + 1 = 110
    参数量: ~1.7M
    """
    return ResNet_CIFAR(BasicBlock, [18, 18, 18], num_classes=num_classes)


# ==================== 预激活版本 (更好的性能) ====================
class PreActBlock(nn.Module):
    """
    Pre-activation BasicBlock
    论文: "Identity Mappings in Deep Residual Networks"
    BN -> ReLU -> Conv的顺序,性能更好
    """
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(PreActBlock, self).__init__()
        
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                         kernel_size=1, stride=stride, bias=False)
            )
        else:
            self.shortcut = nn.Sequential()
    
    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out


class PreActResNet_CIFAR(nn.Module):
    """
    Pre-activation ResNet for CIFAR
    """
    def __init__(self, block, num_blocks, num_classes=10):
        super(PreActResNet_CIFAR, self).__init__()
        self.in_planes = 16
        
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.bn = nn.BatchNorm2d(64 * block.expansion)
        self.linear = nn.Linear(64 * block.expansion, num_classes)
        
        self._initialize_weights()
    
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                       nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.bn(out))
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def PreActResNet20(num_classes=10):
    """Pre-activation ResNet-20"""
    return PreActResNet_CIFAR(PreActBlock, [3, 3, 3], num_classes=num_classes)


def PreActResNet32(num_classes=10):
    """Pre-activation ResNet-32"""
    return PreActResNet_CIFAR(PreActBlock, [5, 5, 5], num_classes=num_classes)


def PreActResNet56(num_classes=10):
    """Pre-activation ResNet-56"""
    return PreActResNet_CIFAR(PreActBlock, [9, 9, 9], num_classes=num_classes)


# ==================== 测试代码 ====================
if __name__ == '__main__':
    # 测试ResNet-20
    print("=" * 60)
    print("Testing ResNet-20")
    print("=" * 60)
    
    model = ResNet20(num_classes=10)
    x = torch.randn(2, 3, 32, 32)  # CIFAR-10输入尺寸
    y = model(x)
    
    print(f'Input shape: {x.shape}')
    print(f'Output shape: {y.shape}')
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    print("\n" + "=" * 60)
    print("Testing Pre-activation ResNet-20")
    print("=" * 60)
    
    # 测试Pre-activation版本
    model_preact = PreActResNet20(num_classes=10)
    y_preact = model_preact(x)
    
    print(f'Input shape: {x.shape}')
    print(f'Output shape: {y_preact.shape}')
    
    total_params_preact = sum(p.numel() for p in model_preact.parameters())
    print(f'Total parameters: {total_params_preact:,}')
    
    print("\n" + "=" * 60)
    print("Model Comparison")
    print("=" * 60)
    print(f'{"Model":<20} {"Parameters":<15} {"Type"}')
    print("-" * 60)
    print(f'{"ResNet-20":<20} {total_params:<15,} {"Standard"}')
    print(f'{"PreActResNet-20":<20} {total_params_preact:<15,} {"Pre-activation"}')
    print("=" * 60)