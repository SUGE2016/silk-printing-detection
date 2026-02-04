"""
数据加载与增强
"""

import os
import random
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image


class TripletDataset(Dataset):
    """
    Triplet数据集：返回(anchor, positive, negative)三元组
    用于训练特征提取网络
    """
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[A.Compose] = None,
        samples_per_class: int = 4,
    ):
        """
        Args:
            data_dir: 数据目录，按类别(型号)分子目录存放图片
            transform: 数据增强
            samples_per_class: 每个类别采样数量
        """
        self.data_dir = data_dir
        self.transform = transform
        self.samples_per_class = samples_per_class
        
        # 扫描数据目录，构建类别->图片列表映射
        self.class_to_images: Dict[str, List[str]] = {}
        self.classes: List[str] = []
        
        self._scan_data_dir()
        
    def _scan_data_dir(self):
        """扫描数据目录"""
        if not os.path.exists(self.data_dir):
            return
            
        for class_name in os.listdir(self.data_dir):
            class_path = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_path):
                continue
                
            images = []
            for fname in os.listdir(class_path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    images.append(os.path.join(class_path, fname))
            
            if len(images) >= 2:  # 至少2张图才能构成正样本对
                self.class_to_images[class_name] = images
                self.classes.append(class_name)
        
        print(f"加载了 {len(self.classes)} 个类别")
    
    def __len__(self) -> int:
        return len(self.classes) * self.samples_per_class
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 选择anchor类别
        class_idx = idx // self.samples_per_class
        anchor_class = self.classes[class_idx]
        
        # 从anchor类别中随机选择anchor和positive
        anchor_images = self.class_to_images[anchor_class]
        anchor_path, positive_path = random.sample(anchor_images, 2)
        
        # 随机选择一个不同的类别作为negative
        negative_class = random.choice([c for c in self.classes if c != anchor_class])
        negative_path = random.choice(self.class_to_images[negative_class])
        
        # 加载图片
        anchor = self._load_image(anchor_path)
        positive = self._load_image(positive_path)
        negative = self._load_image(negative_path)
        
        # 应用增强
        if self.transform:
            anchor = self.transform(image=anchor)["image"]
            positive = self.transform(image=positive)["image"]
            negative = self.transform(image=negative)["image"]
        
        return anchor, positive, negative
    
    def _load_image(self, path: str) -> np.ndarray:
        """加载图片为RGB格式"""
        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image


def get_train_transform(config: dict) -> A.Compose:
    """
    获取训练数据增强pipeline
    模拟低质量图像：降分辨率、亮度变化、噪声、模糊
    """
    aug_cfg = config.get("augmentation", {})
    img_size = config.get("inference", {}).get("image_size", 224)
    
    return A.Compose([
        # 调整大小
        A.Resize(img_size, img_size),
        
        # 模拟低分辨率（先缩小再放大）
        A.OneOf([
            A.Downscale(
                scale_min=aug_cfg.get("downscale_range", [0.25, 0.5])[0],
                scale_max=aug_cfg.get("downscale_range", [0.25, 0.5])[1],
                interpolation=cv2.INTER_LINEAR,
            ),
        ], p=aug_cfg.get("downscale_prob", 0.5)),
        
        # 亮度和对比度变化
        A.RandomBrightnessContrast(
            brightness_limit=(
                aug_cfg.get("brightness_range", [0.5, 1.5])[0] - 1,
                aug_cfg.get("brightness_range", [0.5, 1.5])[1] - 1
            ),
            contrast_limit=(
                aug_cfg.get("contrast_range", [0.5, 1.5])[0] - 1,
                aug_cfg.get("contrast_range", [0.5, 1.5])[1] - 1
            ),
            p=0.8,
        ),
        
        # 高斯噪声
        A.GaussNoise(
            var_limit=aug_cfg.get("noise_var_limit", [10, 50]),
            p=aug_cfg.get("noise_prob", 0.3),
        ),
        
        # 模糊
        A.OneOf([
            A.GaussianBlur(blur_limit=aug_cfg.get("blur_limit", [3, 7])),
            A.MotionBlur(blur_limit=aug_cfg.get("blur_limit", [3, 7])),
        ], p=aug_cfg.get("blur_prob", 0.3)),
        
        # 几何变换
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=5, p=0.5),
        
        # 归一化和转tensor
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_inference_transform(config: dict) -> A.Compose:
    """
    获取推理时的数据预处理pipeline
    """
    img_size = config.get("inference", {}).get("image_size", 224)
    preprocess = config.get("inference", {}).get("preprocess", {})
    
    transforms = [
        A.Resize(img_size, img_size),
    ]
    
    # 转灰度再转回RGB（消除颜色差异）
    if preprocess.get("to_grayscale", False):
        transforms.append(A.ToGray(p=1.0))
    
    # 对比度自适应增强（CLAHE）
    if preprocess.get("clahe", False):
        transforms.append(
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0)
        )
    
    # 归一化
    transforms.extend([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    
    return A.Compose(transforms)
