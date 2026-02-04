"""
DINOv2特征提取模型（离线版本）
"""

import os
import sys
from typing import Optional

import torch
import torch.nn as nn

# 添加本地dinov2代码路径（指向内层dinov2目录）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DINOV2_LOCAL_PATH = os.path.join(_PROJECT_ROOT, "dinov2")
if os.path.exists(DINOV2_LOCAL_PATH) and DINOV2_LOCAL_PATH not in sys.path:
    sys.path.insert(0, DINOV2_LOCAL_PATH)


def _load_dinov2_model(model_name: str):
    """从本地代码加载DINOv2模型结构"""
    from dinov2.models import vision_transformer as vits
    
    model_configs = {
        "dinov2_vits14": {"arch": "vit_small", "patch_size": 14},
        "dinov2_vitb14": {"arch": "vit_base", "patch_size": 14},
        "dinov2_vitl14": {"arch": "vit_large", "patch_size": 14},
        "dinov2_vitg14": {"arch": "vit_giant2", "patch_size": 14, "ffn_layer": "swiglufused"},
    }
    
    if model_name not in model_configs:
        raise ValueError(f"未知模型: {model_name}，支持: {list(model_configs.keys())}")
    
    cfg = model_configs[model_name]
    model = vits.__dict__[cfg["arch"]](
        patch_size=cfg["patch_size"],
        img_size=518,
        init_values=1.0,
        block_chunks=0,
        ffn_layer=cfg.get("ffn_layer", "mlp"),
    )
    return model


class SilkPrintingEncoder(nn.Module):
    """
    基于DINOv2的丝印特征提取器（完全离线）
    """
    
    def __init__(
        self,
        backbone: str = "dinov2_vits14",
        feature_dim: int = 384,
        projection_dim: int = 256,
        use_projection: bool = True,
        freeze_backbone: bool = True,
        local_weights_path: Optional[str] = None,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
        self.use_projection = use_projection
        
        # 从本地加载DINOv2模型结构
        self.backbone = _load_dinov2_model(backbone)
        
        # 加载权重
        if local_weights_path and os.path.exists(local_weights_path):
            state_dict = torch.load(local_weights_path, map_location="cpu")
            self.backbone.load_state_dict(state_dict)
            print(f"从本地加载权重: {local_weights_path}")
        else:
            print("警告: 未指定本地权重路径，模型未加载预训练权重")
        
        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # 投影头（可选）
        if use_projection:
            self.projection = nn.Sequential(
                nn.Linear(feature_dim, projection_dim),
                nn.ReLU(inplace=True),
                nn.Linear(projection_dim, projection_dim),
            )
        else:
            self.projection = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取特征向量
        
        Args:
            x: 输入图像 [B, 3, H, W]
            
        Returns:
            特征向量 [B, projection_dim] 或 [B, feature_dim]
        """
        # DINOv2特征提取
        features = self.backbone(x)
        
        # 投影
        features = self.projection(features)
        
        # L2归一化
        features = nn.functional.normalize(features, p=2, dim=1)
        
        return features
    
    def get_output_dim(self) -> int:
        """返回输出特征维度"""
        return self.projection_dim if self.use_projection else self.feature_dim


def load_model(config: dict, device: str = "cuda") -> SilkPrintingEncoder:
    """
    根据配置加载模型
    
    Args:
        config: 配置字典
        device: 设备
        
    Returns:
        模型实例
    """
    model_cfg = config.get("model", {})
    
    model = SilkPrintingEncoder(
        backbone=model_cfg.get("backbone", "dinov2_vits14"),
        feature_dim=model_cfg.get("feature_dim", 384),
        projection_dim=model_cfg.get("projection_dim", 256),
        use_projection=model_cfg.get("use_projection", True),
        freeze_backbone=model_cfg.get("freeze_backbone", True),
        local_weights_path=model_cfg.get("local_weights_path"),
    )
    
    return model.to(device)
