import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import argparse
import os
from tqdm import tqdm
import json
import importlib
import sys
from datetime import datetime
import logging


# ==================== 设置日志 ====================
def setup_logger(log_dir):
    """
    设置日志记录器
    """
    log_file = os.path.join(log_dir, 'train.log')
    
    # 创建logger
    logger = logging.getLogger('TrainingLogger')
    logger.setLevel(logging.INFO)
    
    # 避免重复添加handler
    if logger.handlers:
        logger.handlers.clear()
    
    # 文件handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 格式化
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


# ==================== 获取数据集 ====================
def get_dataset(args):
    """
    根据参数获取数据集和对应的transforms
    """
    # 定义transforms
    if args.dataset in ['CIFAR10', 'CIFAR100', 'SVHN']:
        if args.augmentation:
            train_transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=args.mean, std=args.std)
            ])
        else:
            train_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=args.mean, std=args.std)
            ])
    
    elif args.dataset in ['ImageNet', 'ImageFolder']:
        if args.augmentation:
            train_transform = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=args.mean, std=args.std)
            ])
        else:
            train_transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=args.mean, std=args.std)
            ])
    
    elif args.dataset in ['MNIST', 'FashionMNIST']:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(args.mean[0],), std=(args.std[0],))
        ])
    
    else:
        # 自定义transforms
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean, std=args.std)
        ])
    
    # 获取数据集
    if args.dataset == 'CIFAR10':
        train_dataset = torchvision.datasets.CIFAR10(
            root=args.data_path,
            train=True,
            download=args.download,
            transform=train_transform
        )
    elif args.dataset == 'CIFAR100':
        train_dataset = torchvision.datasets.CIFAR100(
            root=args.data_path,
            train=True,
            download=args.download,
            transform=train_transform
        )
    elif args.dataset == 'MNIST':
        train_dataset = torchvision.datasets.MNIST(
            root=args.data_path,
            train=True,
            download=args.download,
            transform=train_transform
        )
    elif args.dataset == 'FashionMNIST':
        train_dataset = torchvision.datasets.FashionMNIST(
            root=args.data_path,
            train=True,
            download=args.download,
            transform=train_transform
        )
    elif args.dataset == 'SVHN':
        train_dataset = torchvision.datasets.SVHN(
            root=args.data_path,
            split='train',
            download=args.download,
            transform=train_transform
        )
    elif args.dataset == 'ImageNet':
        train_dataset = torchvision.datasets.ImageNet(
            root=args.data_path,
            split='train',
            transform=train_transform
        )
    elif args.dataset == 'ImageFolder':
        train_dataset = torchvision.datasets.ImageFolder(
            root=os.path.join(args.data_path, 'train'),
            transform=train_transform
        )
    else:
        raise ValueError(f'Unsupported dataset: {args.dataset}')
    
    return train_dataset


# ==================== 动态加载模型 ====================
def load_model(args, device):
    """
    从外部文件动态加载模型
    args.model_path: 模型文件路径 (例如: models/resnet.py)
    args.model_name: 模型类名或函数名 (例如: ResNet18)
    """
    # 添加模型文件所在目录到系统路径
    model_dir = os.path.dirname(os.path.abspath(args.model_path))
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    
    # 获取模块名(去掉.py后缀)
    module_name = os.path.splitext(os.path.basename(args.model_path))[0]
    
    try:
        # 动态导入模块
        model_module = importlib.import_module(module_name)
        
        # 获取模型类或函数
        if hasattr(model_module, args.model_name):
            model_class = getattr(model_module, args.model_name)
            
            # 如果是函数,直接调用; 如果是类,实例化
            if callable(model_class):
                # 尝试使用提供的参数实例化模型
                if args.model_kwargs:
                    model_kwargs = eval(args.model_kwargs)
                    model = model_class(**model_kwargs)
                else:
                    model = model_class()
            else:
                raise TypeError(f'{args.model_name} is not callable')
            
        else:
            raise AttributeError(f'Model {args.model_name} not found in {args.model_path}')
        
        model = model.to(device)
        return model
        
    except Exception as e:
        raise ImportError(f'Failed to load model: {str(e)}')


# ==================== 训练一个epoch ====================
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, args, logger):
    """
    训练一个epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}/{args.epochs}')
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # 更新进度条
        if (batch_idx + 1) % args.log_interval == 0:
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


# ==================== 主训练流程 ====================
def main(args):
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # 创建输出目录: ./output/${model-name}_yymmddhhmm
    timestamp = datetime.now().strftime('%y%m%d%H%M')
    output_dir = os.path.join(args.output_dir, f'{args.model_name}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(output_dir)
    logger.info('=' * 80)
    logger.info('Training Configuration')
    logger.info('=' * 80)
    logger.info(f'Output directory: {output_dir}')
    logger.info(f'Using device: {device}')
    
    # 保存训练配置
    config_path = os.path.join(output_dir, 'config.json')
    config_dict = vars(args).copy()
    config_dict['output_dir'] = output_dir  # 更新为实际输出目录
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=4)
    logger.info(f'Config saved to {config_path}')
    
    # ==================== 数据加载 ====================
    logger.info(f'Loading {args.dataset} dataset...')
    train_dataset = get_dataset(args)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=args.drop_last
    )
    logger.info(f'Training samples: {len(train_dataset)}')
    logger.info(f'Batch size: {args.batch_size}')
    logger.info(f'Total batches per epoch: {len(train_loader)}')
    
    # ==================== 模型加载 ====================
    logger.info(f'Loading model from {args.model_path}...')
    model = load_model(args, device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Total parameters: {total_params:,}')
    logger.info(f'Trainable parameters: {trainable_params:,}')
    
    if args.verbose:
        logger.info('Model architecture:')
        logger.info(str(model))
    
    # ==================== 损失函数 ====================
    if args.loss == 'ce':
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    elif args.loss == 'mse':
        criterion = nn.MSELoss()
    elif args.loss == 'bce':
        criterion = nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f'Unknown loss function: {args.loss}')
    logger.info(f'Loss function: {args.loss}')
    
    # ==================== 优化器 ====================
    if args.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=args.nesterov
        )
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f'Unknown optimizer: {args.optimizer}')
    logger.info(f'Optimizer: {args.optimizer}, Initial LR: {args.lr}')
    
    # ==================== 学习率调度器 ====================
    if args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma
        )
    elif args.scheduler == 'multistep':
        milestones = [int(x) for x in args.milestones.split(',')]
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=args.gamma
        )
        logger.info(f'LR milestones: {milestones}')
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_lr
        )
    elif args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=args.gamma,
            patience=args.patience
        )
    elif args.scheduler == 'none':
        scheduler = None
    else:
        raise ValueError(f'Unknown scheduler: {args.scheduler}')
    
    if scheduler:
        logger.info(f'LR scheduler: {args.scheduler}')
    
    # ==================== 恢复训练 ====================
    start_epoch = 1
    best_loss = float('inf')
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f'Loading checkpoint from {args.resume}')
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_loss = checkpoint.get('best_loss', float('inf'))
            if scheduler and 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logger.info(f'Resumed from epoch {start_epoch}')
        else:
            logger.warning(f'No checkpoint found at {args.resume}')
    
    # ==================== 训练循环 ====================
    logger.info('=' * 80)
    logger.info('Start training...')
    logger.info('=' * 80)
    
    for epoch in range(start_epoch, args.epochs + 1):
        # 训练一个epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args, logger
        )
        
        # 记录日志
        log_msg = f'Epoch {epoch}/{args.epochs} - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%'
        logger.info(log_msg)
        
        # 更新学习率
        if scheduler:
            if args.scheduler == 'plateau':
                scheduler.step(train_loss)
            else:
                scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f'Learning rate: {current_lr:.6f}')
        
        # 保存latest模型 (每个epoch都更新)
        latest_path = os.path.join(output_dir, 'latest.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'loss': train_loss,
            'acc': train_acc,
            'best_loss': best_loss,
        }, latest_path)
        
        # 保存best模型
        if train_loss < best_loss:
            best_loss = train_loss
            best_path = os.path.join(output_dir, 'best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'loss': best_loss,
                'acc': train_acc,
            }, best_path)
            logger.info(f'Best model updated! Loss: {best_loss:.4f}, Acc: {train_acc:.2f}%')
        
        # 定期保存检查点
        if epoch % args.save_freq == 0:
            checkpoint_path = os.path.join(output_dir, f'epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'loss': train_loss,
                'acc': train_acc,
                'best_loss': best_loss,
            }, checkpoint_path)
            logger.info(f'Checkpoint saved: epoch_{epoch}.pth')
        
        logger.info('-' * 80)
    
    # 训练完成
    logger.info('=' * 80)
    logger.info('Training completed!')
    logger.info(f'Best loss: {best_loss:.4f}')
    logger.info(f'All results saved to: {output_dir}')
    logger.info('=' * 80)


# ==================== 参数解析 ====================
def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch Training Script')
    
    # 数据集相关
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                        choices=['CIFAR10', 'CIFAR100', 'MNIST', 'FashionMNIST', 
                                'SVHN', 'ImageNet', 'ImageFolder'],
                        help='数据集名称')
    parser.add_argument('--data-path', type=str, default='./data', help='数据集路径')
    parser.add_argument('--download', action='store_true', default=True, help='是否自动下载数据集')
    parser.add_argument('--batch-size', type=int, default=128, help='批次大小')
    parser.add_argument('--num-workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--drop-last', action='store_true', help='是否丢弃最后不完整的batch')
    
    # 数据增强相关
    parser.add_argument('--augmentation', action='store_true', help='是否使用数据增强')
    parser.add_argument('--mean', type=float, nargs='+', default=[0.5, 0.5, 0.5],
                        help='归一化均值')
    parser.add_argument('--std', type=float, nargs='+', default=[0.5, 0.5, 0.5],
                        help='归一化标准差')
    
    # 模型相关
    parser.add_argument('--model-path', type=str, required=True,
                        help='模型文件路径 (例如: models/resnet.py)')
    parser.add_argument('--model-name', type=str, required=True,
                        help='模型类名或函数名 (例如: ResNet18)')
    parser.add_argument('--model-kwargs', type=str, default='',
                        help='模型初始化参数 (字典格式字符串, 例如: "{\'num_classes\': 10}")')
    
    # 训练相关
    parser.add_argument('--epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.1, help='初始学习率')
    parser.add_argument('--min-lr', type=float, default=0.0, help='最小学习率(用于cosine)')
    parser.add_argument('--optimizer', type=str, default='sgd',
                        choices=['adam', 'sgd', 'adamw'], help='优化器类型')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD动量')
    parser.add_argument('--beta1', type=float, default=0.9, help='Adam beta1')
    parser.add_argument('--beta2', type=float, default=0.999, help='Adam beta2')
    parser.add_argument('--weight-decay', type=float, default=5e-4, help='权重衰减')
    parser.add_argument('--nesterov', action='store_true', help='是否使用Nesterov动量')
    parser.add_argument('--grad-clip', type=float, default=0.0, help='梯度裁剪(0表示不裁剪)')
    
    # 损失函数
    parser.add_argument('--loss', type=str, default='ce',
                        choices=['ce', 'mse', 'bce'], help='损失函数类型')
    parser.add_argument('--label-smoothing', type=float, default=0.0,
                        help='标签平滑系数(仅用于CrossEntropy)')
    
    # 学习率调度
    parser.add_argument('--scheduler', type=str, default='multistep',
                        choices=['step', 'multistep', 'cosine', 'plateau', 'none'],
                        help='学习率调度器')
    parser.add_argument('--step-size', type=int, default=30, help='StepLR的步长')
    parser.add_argument('--milestones', type=str, default='60,120,160',
                        help='MultiStepLR的里程碑(逗号分隔)')
    parser.add_argument('--gamma', type=float, default=0.2, help='学习率衰减因子')
    parser.add_argument('--patience', type=int, default=10,
                        help='ReduceLROnPlateau的耐心值')
    
    # 日志和保存
    parser.add_argument('--output-dir', type=str, default='./output', help='输出目录')
    parser.add_argument('--save-freq', type=int, default=50, help='保存检查点的频率(epoch)')
    parser.add_argument('--log-interval', type=int, default=10, help='日志打印间隔(batch)')
    parser.add_argument('--resume', type=str, default='', help='恢复训练的检查点路径')
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda', help='训练设备')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--verbose', action='store_true', help='是否打印详细信息')
    
    return parser.parse_args()


# ==================== 入口 ====================
if __name__ == '__main__':
    args = parse_args()
    main(args)