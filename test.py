import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import argparse
import os
import sys
import importlib
import json
from tqdm import tqdm
import numpy as np

# ==================== 获取数据集 ====================
def get_dataset(args):
    """
    根据参数获取测试数据集
    """
    # 定义transforms (测试时不使用数据增强)
    if args.dataset in ['CIFAR10', 'CIFAR100', 'SVHN']:
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean, std=args.std)
        ])
    elif args.dataset in ['ImageNet', 'ImageFolder']:
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean, std=args.std)
        ])
    elif args.dataset in ['MNIST', 'FashionMNIST']:
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(args.mean[0],), std=(args.std[0],))
        ])
    else:
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean, std=args.std)
        ])
    
    # 获取测试数据集
    if args.dataset == 'CIFAR10':
        test_dataset = torchvision.datasets.CIFAR10(
            root=args.data_path,
            train=False,
            download=args.download,
            transform=test_transform
        )
    elif args.dataset == 'CIFAR100':
        test_dataset = torchvision.datasets.CIFAR100(
            root=args.data_path,
            train=False,
            download=args.download,
            transform=test_transform
        )
    elif args.dataset == 'MNIST':
        test_dataset = torchvision.datasets.MNIST(
            root=args.data_path,
            train=False,
            download=args.download,
            transform=test_transform
        )
    elif args.dataset == 'FashionMNIST':
        test_dataset = torchvision.datasets.FashionMNIST(
            root=args.data_path,
            train=False,
            download=args.download,
            transform=test_transform
        )
    elif args.dataset == 'SVHN':
        test_dataset = torchvision.datasets.SVHN(
            root=args.data_path,
            split='test',
            download=args.download,
            transform=test_transform
        )
    elif args.dataset == 'ImageNet':
        test_dataset = torchvision.datasets.ImageNet(
            root=args.data_path,
            split='val',
            transform=test_transform
        )
    elif args.dataset == 'ImageFolder':
        test_dataset = torchvision.datasets.ImageFolder(
            root=os.path.join(args.data_path, 'test'),
            transform=test_transform
        )
    else:
        raise ValueError(f'Unsupported dataset: {args.dataset}')
    
    return test_dataset


# ==================== 动态加载模型 ====================
def load_model(args, device):
    """
    从外部文件动态加载模型
    """
    model_dir = os.path.dirname(os.path.abspath(args.model_path))
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    
    module_name = os.path.splitext(os.path.basename(args.model_path))[0]
    
    try:
        model_module = importlib.import_module(module_name)
        
        if hasattr(model_module, args.model_name):
            model_class = getattr(model_module, args.model_name)
            
            if args.model_kwargs:
                model_kwargs = eval(args.model_kwargs)
                model = model_class(**model_kwargs)
            else:
                model = model_class()
        else:
            raise AttributeError(f'Model {args.model_name} not found in {args.model_path}')
        
        model = model.to(device)
        return model
        
    except Exception as e:
        raise ImportError(f'Failed to load model: {str(e)}')


# ==================== 测试函数 ====================
def test(model, dataloader, criterion, device, args):
    """
    测试模型
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Testing')
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # 保存预测结果用于混淆矩阵
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{test_loss/(pbar.n+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    avg_loss = test_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy, all_preds, all_targets


# ==================== 保存分类报告 ====================
def save_classification_report(y_true, y_pred, class_names, save_path):
    """
    保存详细的分类报告
    """
    report = classification_report(y_true, y_pred, 
                                   target_names=class_names,
                                   digits=4)
    
    with open(save_path, 'w') as f:
        f.write('Classification Report\n')
        f.write('=' * 80 + '\n')
        f.write(report)
    
    print(f'Classification report saved to {save_path}')


# ==================== 主测试流程 ====================
def main(args):
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('=' * 80)
    print('Test Configuration')
    print('=' * 80)
    print(f'Using device: {device}')
    print(f'Checkpoint: {args.checkpoint}')
    
    # 如果提供了训练目录,自动加载配置
    if args.train_dir and not args.checkpoint:
        # 自动选择检查点
        if args.use_best:
            checkpoint_path = os.path.join(args.train_dir, 'best.pth')
        elif args.use_latest:
            checkpoint_path = os.path.join(args.train_dir, 'latest.pth')
        else:
            # 列出所有可用的检查点
            available_checkpoints = []
            for f in os.listdir(args.train_dir):
                if f.endswith('.pth'):
                    available_checkpoints.append(f)
            
            if not available_checkpoints:
                raise FileNotFoundError(f'No checkpoint found in {args.train_dir}')
            
            print('\nAvailable checkpoints:')
            for i, ckpt in enumerate(available_checkpoints):
                print(f'{i+1}. {ckpt}')
            
            choice = input('\nSelect checkpoint number (or press Enter for best.pth): ')
            if choice.strip() == '':
                checkpoint_path = os.path.join(args.train_dir, 'best.pth')
            else:
                checkpoint_path = os.path.join(args.train_dir, available_checkpoints[int(choice)-1])
        
        args.checkpoint = checkpoint_path
        
        # 尝试加载训练配置
        config_path = os.path.join(args.train_dir, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                train_config = json.load(f)
            
            # 如果测试脚本没有提供这些参数,从训练配置加载
            if not args.model_path:
                args.model_path = train_config.get('model_path')
            if not args.model_name:
                args.model_name = train_config.get('model_name')
            if not args.model_kwargs:
                args.model_kwargs = train_config.get('model_kwargs', '')
            if not args.dataset:
                args.dataset = train_config.get('dataset')
            if args.mean == [0.5, 0.5, 0.5]:  # 默认值
                args.mean = train_config.get('mean', [0.5, 0.5, 0.5])
            if args.std == [0.5, 0.5, 0.5]:  # 默认值
                args.std = train_config.get('std', [0.5, 0.5, 0.5])
            
            print(f'Loaded training config from {config_path}')
    
    if not args.checkpoint:
        raise ValueError('Please provide --checkpoint or --train-dir')
    
    print(f'Dataset: {args.dataset}')
    print(f'Model: {args.model_name}')
    print('=' * 80)
    
    # 创建结果保存目录
    if args.train_dir:
        results_dir = os.path.join(args.train_dir, 'test_results')
    else:
        results_dir = './test_results'
    os.makedirs(results_dir, exist_ok=True)
    
    # ==================== 数据加载 ====================
    print(f'\nLoading {args.dataset} test dataset...')
    test_dataset = get_dataset(args)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    print(f'Test samples: {len(test_dataset)}')
    
    # 获取类别名称
    if hasattr(test_dataset, 'classes'):
        class_names = test_dataset.classes
    else:
        class_names = [str(i) for i in range(args.num_classes)]
    
    # ==================== 模型加载 ====================
    print(f'\nLoading model from {args.model_path}...')
    model = load_model(args, device)
    
    # 加载权重
    print(f'Loading checkpoint from {args.checkpoint}...')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'unknown')
        train_loss = checkpoint.get('loss', 'unknown')
        train_acc = checkpoint.get('acc', 'unknown')
        print(f'Checkpoint info: Epoch {epoch}, Train Loss: {train_loss}, Train Acc: {train_acc}')
    else:
        model.load_state_dict(checkpoint)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')
    
    # ==================== 损失函数 ====================
    criterion = nn.CrossEntropyLoss()
    
    # ==================== 测试 ====================
    print('\n' + '=' * 80)
    print('Starting test...')
    print('=' * 80)
    
    test_loss, test_acc, all_preds, all_targets = test(
        model, test_loader, criterion, device, args
    )
    
    # ==================== 打印结果 ====================
    print('\n' + '=' * 80)
    print('Test Results')
    print('=' * 80)
    print(f'Test Loss: {test_loss:.4f}')
    print(f'Test Accuracy: {test_acc:.2f}%')
    print(f'Error Rate: {100-test_acc:.2f}%')
    print('=' * 80)
    
    # ==================== 保存结果 ====================
    # 保存测试结果到文本文件
    results_file = os.path.join(results_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write('Test Results\n')
        f.write('=' * 80 + '\n')
        f.write(f'Checkpoint: {args.checkpoint}\n')
        f.write(f'Dataset: {args.dataset}\n')
        f.write(f'Test samples: {len(test_dataset)}\n')
        f.write(f'Test Loss: {test_loss:.4f}\n')
        f.write(f'Test Accuracy: {test_acc:.2f}%\n')
        f.write(f'Error Rate: {100-test_acc:.2f}%\n')
        f.write('=' * 80 + '\n')
    print(f'\nResults saved to {results_file}')
    
    # 保存分类报告
    if args.save_classification_report:
        report_path = os.path.join(results_dir, 'classification_report.txt')
        save_classification_report(all_targets, all_preds, class_names, report_path)
    
    print(f'\nAll results saved to {results_dir}')


# ==================== 参数解析 ====================
def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch Test Script')
    
    # 检查点相关
    parser.add_argument('--checkpoint', type=str, default='',
                        help='检查点文件路径 (例如: ./output/ResNet18_2411211430/best.pth)')
    parser.add_argument('--train-dir', type=str, default='',
                        help='训练输出目录 (例如: ./output/ResNet18_2411211430)')
    parser.add_argument('--use-best', action='store_true',
                        help='使用best.pth (配合--train-dir使用)')
    parser.add_argument('--use-latest', action='store_true',
                        help='使用latest.pth (配合--train-dir使用)')
    
    # 数据集相关
    parser.add_argument('--dataset', type=str, default='',
                        choices=['CIFAR10', 'CIFAR100', 'MNIST', 'FashionMNIST', 
                                'SVHN', 'ImageNet', 'ImageFolder'],
                        help='数据集名称')
    parser.add_argument('--data-path', type=str, default='./data', help='数据集路径')
    parser.add_argument('--download', action='store_true', help='是否自动下载数据集')
    parser.add_argument('--batch-size', type=int, default=128, help='批次大小')
    parser.add_argument('--num-workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--num-classes', type=int, default=10, help='分类数量')
    
    # 数据预处理
    parser.add_argument('--mean', type=float, nargs='+', default=[0.5, 0.5, 0.5],
                        help='归一化均值')
    parser.add_argument('--std', type=float, nargs='+', default=[0.5, 0.5, 0.5],
                        help='归一化标准差')
    
    # 模型相关
    parser.add_argument('--model-path', type=str, default='',
                        help='模型文件路径 (例如: models/resnet.py)')
    parser.add_argument('--model-name', type=str, default='',
                        help='模型类名或函数名 (例如: ResNet18)')
    parser.add_argument('--model-kwargs', type=str, default='',
                        help='模型初始化参数')
    
    # 结果保存
    parser.add_argument('--save-classification-report', action='store_true',
                        help='保存分类报告')
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda', help='测试设备')
    
    return parser.parse_args()


# ==================== 入口 ====================
if __name__ == '__main__':
    args = parse_args()
    main(args)