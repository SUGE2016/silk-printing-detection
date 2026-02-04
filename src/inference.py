"""
推理接口
"""

import os
from typing import Optional, Union

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from dataset import get_inference_transform
from feature_db import FeatureDatabase
from model import SilkPrintingEncoder


class SilkPrintingDetector:
    """
    丝印检测器
    提供注册、检测、检索等接口
    """
    
    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
    ):
        """
        初始化检测器
        
        Args:
            config_path: 配置文件路径
            checkpoint_path: 模型checkpoint路径，None则使用预训练权重
            device: 设备
        """
        # 加载配置
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # 加载模型
        self._load_model(checkpoint_path)
        
        # 加载特征库
        db_path = self.config["feature_db"]["path"]
        self.feature_db = FeatureDatabase(db_path)
        
        # 预处理
        self.transform = get_inference_transform(self.config)
        
        print(f"检测器初始化完成，设备: {self.device}")
        print(f"特征库: {self.feature_db.stats()}")
    
    def _load_model(self, checkpoint_path: Optional[str]):
        """加载模型"""
        model_cfg = self.config["model"]
        
        self.model = SilkPrintingEncoder(
            backbone=model_cfg["backbone"],
            feature_dim=model_cfg["feature_dim"],
            projection_dim=model_cfg["projection_dim"],
            use_projection=model_cfg["use_projection"],
            freeze_backbone=True,  # 推理时总是冻结
            local_weights_path=model_cfg.get("local_weights_path"),
        ).to(self.device)
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"加载checkpoint: {checkpoint_path}")
        else:
            print("使用预训练权重（未加载微调checkpoint）")
        
        self.model.eval()
    
    def _preprocess(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """预处理图像"""
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image)
        
        transformed = self.transform(image=image)
        tensor = transformed["image"].unsqueeze(0).to(self.device)
        
        return tensor
    
    def extract_feature(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        提取图像特征
        
        Args:
            image: 图像路径、numpy数组或PIL Image
            
        Returns:
            特征向量 (D,)
        """
        tensor = self._preprocess(image)
        
        with torch.no_grad():
            feature = self.model(tensor)
        
        return feature.cpu().numpy().squeeze()
    
    def register(
        self,
        image: Union[str, np.ndarray, Image.Image],
        model_id: str,
        variant_id: str,
        image_path: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> bool:
        """
        注册新元件/变体
        
        Args:
            image: 标准件图像
            model_id: 型号ID
            variant_id: 变体ID
            image_path: 图片存储路径（用于记录）
            metadata: 其他元数据
            
        Returns:
            是否成功
        """
        feature = self.extract_feature(image)
        
        return self.feature_db.register(
            model_id=model_id,
            variant_id=variant_id,
            feature=feature,
            image_path=image_path,
            metadata=metadata,
        )
    
    def detect(
        self,
        image: Union[str, np.ndarray, Image.Image],
        expected_model_id: str,
        threshold: Optional[float] = None,
    ) -> dict:
        """
        检测丝印是否匹配预期型号
        
        Args:
            image: 待检测图像
            expected_model_id: 预期型号ID
            threshold: 相似度阈值，None则使用配置值
            
        Returns:
            {
                "match": bool,
                "similarity": float,
                "matched_variant": str or None,
            }
        """
        if threshold is None:
            threshold = self.config["inference"]["threshold"]
        
        feature = self.extract_feature(image)
        
        return self.feature_db.match(feature, expected_model_id, threshold)
    
    def search(
        self,
        image: Union[str, np.ndarray, Image.Image],
        top_k: Optional[int] = None,
    ) -> list:
        """
        在全库中检索最相似的元件
        
        Args:
            image: 待检索图像
            top_k: 返回数量，None则使用配置值
            
        Returns:
            [(model_id, variant_id, similarity), ...]
        """
        if top_k is None:
            top_k = self.config["inference"]["top_k"]
        
        feature = self.extract_feature(image)
        
        return self.feature_db.search(feature, top_k=top_k)
    
    def batch_register(self, data_dir: str) -> int:
        """
        批量注册标准件
        目录结构: data_dir/型号ID/变体ID.jpg
        
        Args:
            data_dir: 标准件目录
            
        Returns:
            注册数量
        """
        count = 0
        
        for model_id in os.listdir(data_dir):
            model_path = os.path.join(data_dir, model_id)
            if not os.path.isdir(model_path):
                continue
            
            for fname in os.listdir(model_path):
                if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    continue
                
                image_path = os.path.join(model_path, fname)
                variant_id = os.path.splitext(fname)[0]
                
                success = self.register(
                    image=image_path,
                    model_id=model_id,
                    variant_id=variant_id,
                    image_path=image_path,
                )
                
                if success:
                    count += 1
        
        print(f"批量注册完成: {count} 个变体")
        return count


def main():
    """示例用法"""
    import argparse
    
    parser = argparse.ArgumentParser(description="丝印检测推理")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--action", type=str, choices=["register", "detect", "search"], required=True)
    parser.add_argument("--image", type=str, required=True, help="图像路径")
    parser.add_argument("--model_id", type=str, help="型号ID（register/detect时需要）")
    parser.add_argument("--variant_id", type=str, help="变体ID（register时需要）")
    args = parser.parse_args()
    
    # 初始化检测器
    detector = SilkPrintingDetector(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
    )
    
    if args.action == "register":
        if not args.model_id or not args.variant_id:
            print("错误: register需要指定--model_id和--variant_id")
            return
        
        success = detector.register(
            image=args.image,
            model_id=args.model_id,
            variant_id=args.variant_id,
            image_path=args.image,
        )
        print(f"注册{'成功' if success else '失败'}")
        
    elif args.action == "detect":
        if not args.model_id:
            print("错误: detect需要指定--model_id")
            return
        
        result = detector.detect(args.image, args.model_id)
        print(f"检测结果: {result}")
        
    elif args.action == "search":
        results = detector.search(args.image)
        print("检索结果:")
        for model_id, variant_id, sim in results:
            print(f"  {model_id}/{variant_id}: {sim:.4f}")


if __name__ == "__main__":
    main()
