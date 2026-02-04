"""
训练脚本
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from dataset import TripletDataset, get_train_transform
from model import SilkPrintingEncoder
from loss import TripletLoss, TripletLossCosine


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Training")
    for anchor, positive, negative in pbar:
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)
        
        # 前向传播
        anchor_feat = model(anchor)
        positive_feat = model(positive)
        negative_feat = model(negative)
        
        # 计算损失
        loss = criterion(anchor_feat, positive_feat, negative_feat)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    return total_loss / len(dataloader)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> float:
    """验证"""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for anchor, positive, negative in dataloader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)
            
            anchor_feat = model(anchor)
            positive_feat = model(positive)
            negative_feat = model(negative)
            
            loss = criterion(anchor_feat, positive_feat, negative_feat)
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser(description="训练丝印特征提取模型")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="配置文件路径")
    parser.add_argument("--data_dir", type=str, default="data/train", help="训练数据目录")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="模型保存目录")
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 数据集
    train_transform = get_train_transform(config)
    train_dataset = TripletDataset(
        data_dir=args.data_dir,
        transform=train_transform,
        samples_per_class=config["train"].get("samples_per_class", 4),
    )
    
    if len(train_dataset) == 0:
        print("错误: 训练数据为空，请检查数据目录")
        return
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"]["num_workers"],
        pin_memory=True,
    )
    
    # 模型
    model_cfg = config["model"]
    model = SilkPrintingEncoder(
        backbone=model_cfg["backbone"],
        feature_dim=model_cfg["feature_dim"],
        projection_dim=model_cfg["projection_dim"],
        use_projection=model_cfg["use_projection"],
        freeze_backbone=model_cfg["freeze_backbone"],
        local_weights_path=model_cfg.get("local_weights_path"),
    ).to(device)
    
    # 损失函数（使用余弦相似度版本，因为特征已归一化）
    criterion = TripletLossCosine(margin=config["train"]["margin"])
    
    # 优化器（只优化投影头）
    if model_cfg["freeze_backbone"]:
        params = model.projection.parameters()
    else:
        params = model.parameters()
    
    optimizer = torch.optim.AdamW(
        params,
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["train"]["num_epochs"],
    )
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 训练循环
    best_loss = float("inf")
    
    for epoch in range(config["train"]["num_epochs"]):
        print(f"\nEpoch {epoch + 1}/{config['train']['num_epochs']}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # 保存最佳模型
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_loss,
                    "config": config,
                },
                os.path.join(args.output_dir, "best_model.pth"),
            )
            print(f"保存最佳模型 (loss={best_loss:.4f})")
        
        # 定期保存
        if (epoch + 1) % 10 == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": train_loss,
                    "config": config,
                },
                os.path.join(args.output_dir, f"checkpoint_epoch{epoch + 1}.pth"),
            )
    
    print("\n训练完成!")


if __name__ == "__main__":
    main()
