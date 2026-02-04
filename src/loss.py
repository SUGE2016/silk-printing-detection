"""
损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Triplet Loss
    L = max(d(a,p) - d(a,n) + margin, 0)
    """
    
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            anchor: anchor特征 [B, D]
            positive: positive特征 [B, D]
            negative: negative特征 [B, D]
            
        Returns:
            triplet loss
        """
        # 计算距离（使用欧氏距离）
        dist_pos = F.pairwise_distance(anchor, positive, p=2)
        dist_neg = F.pairwise_distance(anchor, negative, p=2)
        
        # Triplet loss
        loss = F.relu(dist_pos - dist_neg + self.margin)
        
        return loss.mean()


class TripletLossCosine(nn.Module):
    """
    基于余弦相似度的Triplet Loss
    L = max(sim(a,n) - sim(a,p) + margin, 0)
    """
    
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            anchor: anchor特征 [B, D]，需要L2归一化
            positive: positive特征 [B, D]，需要L2归一化
            negative: negative特征 [B, D]，需要L2归一化
            
        Returns:
            triplet loss
        """
        # 计算余弦相似度
        sim_pos = F.cosine_similarity(anchor, positive)
        sim_neg = F.cosine_similarity(anchor, negative)
        
        # Loss: 希望sim_pos > sim_neg + margin
        loss = F.relu(sim_neg - sim_pos + self.margin)
        
        return loss.mean()


class OnlineTripletLoss(nn.Module):
    """
    Online Triplet Mining Loss
    在batch内自动挖掘hard triplets
    """
    
    def __init__(self, margin: float = 0.3, hard_mining: bool = True):
        super().__init__()
        self.margin = margin
        self.hard_mining = hard_mining
    
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: 特征 [B, D]
            labels: 标签 [B]
            
        Returns:
            triplet loss
        """
        # 计算距离矩阵
        dist_matrix = torch.cdist(embeddings, embeddings, p=2)
        
        batch_size = embeddings.size(0)
        loss = torch.tensor(0.0, device=embeddings.device)
        num_triplets = 0
        
        for i in range(batch_size):
            # 找positive（同类别）
            pos_mask = labels == labels[i]
            pos_mask[i] = False  # 排除自己
            
            # 找negative（不同类别）
            neg_mask = labels != labels[i]
            
            if not pos_mask.any() or not neg_mask.any():
                continue
            
            if self.hard_mining:
                # Hard mining: 选择最远的positive和最近的negative
                pos_dists = dist_matrix[i][pos_mask]
                neg_dists = dist_matrix[i][neg_mask]
                
                hardest_pos = pos_dists.max()
                hardest_neg = neg_dists.min()
                
                triplet_loss = F.relu(hardest_pos - hardest_neg + self.margin)
            else:
                # 随机选择
                pos_idx = pos_mask.nonzero(as_tuple=True)[0]
                neg_idx = neg_mask.nonzero(as_tuple=True)[0]
                
                pos_dist = dist_matrix[i][pos_idx[torch.randint(len(pos_idx), (1,))]]
                neg_dist = dist_matrix[i][neg_idx[torch.randint(len(neg_idx), (1,))]]
                
                triplet_loss = F.relu(pos_dist - neg_dist + self.margin)
            
            loss += triplet_loss
            num_triplets += 1
        
        return loss / max(num_triplets, 1)
