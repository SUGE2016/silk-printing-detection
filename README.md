# 芯片丝印检测系统

基于 DINOv2 的芯片丝印检测系统，支持元件动态注册和同型号多厂家变体。

## 功能特点

- **实时检测**：GPU推理 <50ms
- **动态扩展**：新元件注册秒级生效，无需重新训练
- **多变体支持**：同型号不同厂家丝印差异自动适配
- **低质量图像鲁棒**：数据增强模拟低分辨率、暗光等场景

## 安装

```bash
pip install -r requirements.txt
```

## 目录结构

```
silk-printing-detection/
├── data/
│   ├── standard/              # 标准件图片（按型号分目录）
│   │   ├── 型号A/
│   │   │   ├── 厂家1.jpg
│   │   │   └── 厂家2.jpg
│   │   └── 型号B/
│   └── train/                 # 训练数据（可选）
├── src/
│   ├── model.py               # DINOv2特征提取网络
│   ├── dataset.py             # 数据加载与增强
│   ├── loss.py                # Triplet Loss
│   ├── train.py               # 训练脚本
│   ├── feature_db.py          # 特征库管理
│   └── inference.py           # 推理接口
├── configs/
│   └── config.yaml            # 配置文件
├── feature_db/                # 特征库存储
└── checkpoints/               # 模型checkpoint
```

## 使用方法

### 1. 注册标准件

```python
from src.inference import SilkPrintingDetector

detector = SilkPrintingDetector()

# 单个注册
detector.register(
    image="path/to/standard.jpg",
    model_id="型号A",
    variant_id="厂家1",
)

# 批量注册
detector.batch_register("data/standard")
```

### 2. 检测

```python
# 检测是否匹配预期型号
result = detector.detect(
    image="path/to/test.jpg",
    expected_model_id="型号A",
)
print(result)
# {"match": True, "similarity": 0.92, "matched_variant": "厂家1"}
```

### 3. 检索

```python
# 在全库中检索最相似的元件
results = detector.search("path/to/test.jpg", top_k=5)
for model_id, variant_id, sim in results:
    print(f"{model_id}/{variant_id}: {sim:.4f}")
```

### 4. 命令行

```bash
# 注册
python src/inference.py --action register --image test.jpg --model_id 型号A --variant_id 厂家1

# 检测
python src/inference.py --action detect --image test.jpg --model_id 型号A

# 检索
python src/inference.py --action search --image test.jpg
```

## 训练（可选）

如果预训练特征效果不够好，可以在自己的数据上微调投影头：

```bash
python src/train.py --config configs/config.yaml --data_dir data/train
```

训练数据目录结构：
```
data/train/
├── 型号A/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── 型号B/
│   └── ...
```

## 配置说明

见 `configs/config.yaml`：

- `model.backbone`: 骨干网络（默认 dinov2_vits14）
- `inference.threshold`: 相似度阈值（默认 0.85）
- `augmentation.*`: 数据增强参数
