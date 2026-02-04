"""
特征库管理
支持元件注册、检索、更新
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


class FeatureDatabase:
    """
    特征库管理类
    支持按型号分组存储变体，支持动态注册和检索
    """
    
    def __init__(self, db_path: str = "feature_db/features.json"):
        self.db_path = db_path
        self.data: Dict[str, dict] = {}  # model_id -> {"variants": [...]}
        
        # 加载已有数据
        self._load()
    
    def _load(self):
        """从文件加载特征库"""
        if os.path.exists(self.db_path):
            with open(self.db_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            print(f"加载特征库: {len(self.data)} 个型号")
    
    def _save(self):
        """保存特征库到文件"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
    
    def register(
        self,
        model_id: str,
        variant_id: str,
        feature: np.ndarray,
        image_path: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> bool:
        """
        注册新元件/变体
        
        Args:
            model_id: 型号ID
            variant_id: 变体ID（如厂家_批次）
            feature: 特征向量
            image_path: 标准件图片路径
            metadata: 其他元数据
            
        Returns:
            是否成功
        """
        if model_id not in self.data:
            self.data[model_id] = {"variants": []}
        
        # 检查是否已存在相同variant_id
        for v in self.data[model_id]["variants"]:
            if v["variant_id"] == variant_id:
                # 更新已有变体
                v["feature"] = feature.tolist()
                v["image_path"] = image_path
                v["update_time"] = datetime.now().isoformat()
                if metadata:
                    v["metadata"] = metadata
                self._save()
                return True
        
        # 添加新变体
        variant = {
            "variant_id": variant_id,
            "feature": feature.tolist(),
            "image_path": image_path,
            "create_time": datetime.now().isoformat(),
            "metadata": metadata or {},
        }
        self.data[model_id]["variants"].append(variant)
        self._save()
        
        print(f"注册成功: {model_id}/{variant_id}")
        return True
    
    def get_variants(self, model_id: str) -> List[dict]:
        """
        获取指定型号的所有变体
        
        Args:
            model_id: 型号ID
            
        Returns:
            变体列表
        """
        if model_id not in self.data:
            return []
        return self.data[model_id]["variants"]
    
    def search(
        self,
        query_feature: np.ndarray,
        top_k: int = 5,
        model_id: Optional[str] = None,
    ) -> List[Tuple[str, str, float]]:
        """
        检索最相似的元件
        
        Args:
            query_feature: 查询特征向量
            top_k: 返回数量
            model_id: 如果指定，只在该型号的变体中检索
            
        Returns:
            [(model_id, variant_id, similarity), ...]
        """
        results = []
        
        # 归一化查询向量
        query_feature = query_feature / (np.linalg.norm(query_feature) + 1e-8)
        
        # 遍历特征库
        if model_id:
            search_models = {model_id: self.data.get(model_id, {})}
        else:
            search_models = self.data
        
        for mid, model_data in search_models.items():
            for variant in model_data.get("variants", []):
                db_feature = np.array(variant["feature"])
                db_feature = db_feature / (np.linalg.norm(db_feature) + 1e-8)
                
                # 余弦相似度
                similarity = float(np.dot(query_feature, db_feature))
                
                results.append((mid, variant["variant_id"], similarity))
        
        # 按相似度降序排序
        results.sort(key=lambda x: x[2], reverse=True)
        
        return results[:top_k]
    
    def match(
        self,
        query_feature: np.ndarray,
        expected_model_id: str,
        threshold: float = 0.85,
    ) -> dict:
        """
        判断是否匹配预期型号
        
        Args:
            query_feature: 查询特征向量
            expected_model_id: 预期型号ID
            threshold: 相似度阈值
            
        Returns:
            {
                "match": bool,
                "similarity": float,
                "matched_variant": str or None,
            }
        """
        variants = self.get_variants(expected_model_id)
        
        if not variants:
            return {
                "match": False,
                "similarity": 0.0,
                "matched_variant": None,
                "error": f"型号 {expected_model_id} 未注册",
            }
        
        # 在该型号的变体中检索
        results = self.search(query_feature, top_k=1, model_id=expected_model_id)
        
        if not results:
            return {
                "match": False,
                "similarity": 0.0,
                "matched_variant": None,
            }
        
        _, variant_id, similarity = results[0]
        
        return {
            "match": similarity >= threshold,
            "similarity": similarity,
            "matched_variant": variant_id,
        }
    
    def delete_model(self, model_id: str) -> bool:
        """删除整个型号"""
        if model_id in self.data:
            del self.data[model_id]
            self._save()
            return True
        return False
    
    def delete_variant(self, model_id: str, variant_id: str) -> bool:
        """删除指定变体"""
        if model_id not in self.data:
            return False
        
        variants = self.data[model_id]["variants"]
        for i, v in enumerate(variants):
            if v["variant_id"] == variant_id:
                variants.pop(i)
                self._save()
                return True
        return False
    
    def list_models(self) -> List[str]:
        """列出所有型号"""
        return list(self.data.keys())
    
    def stats(self) -> dict:
        """统计信息"""
        total_variants = sum(
            len(m.get("variants", [])) for m in self.data.values()
        )
        return {
            "num_models": len(self.data),
            "num_variants": total_variants,
        }
