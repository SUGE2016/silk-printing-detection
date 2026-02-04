"""
图像归一化工具
用于预处理丝印图像，消除光照差异
"""

import argparse
import os
import cv2
import numpy as np


def normalize_adaptive_threshold(image: np.ndarray) -> np.ndarray:
    """自适应阈值二值化"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2
    )
    return binary


def normalize_otsu(image: np.ndarray) -> np.ndarray:
    """Otsu自动阈值二值化"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def normalize_canny(image: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Canny边缘检测"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # 先做高斯模糊
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, low, high)
    return edges


def normalize_clahe(image: np.ndarray, clip_limit: float = 4.0) -> np.ndarray:
    """CLAHE对比度增强"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced


def normalize_histogram_eq(image: np.ndarray) -> np.ndarray:
    """直方图均衡化"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    equalized = cv2.equalizeHist(gray)
    return equalized


def normalize_morphology(image: np.ndarray) -> np.ndarray:
    """形态学处理（先二值化再去噪）"""
    binary = normalize_adaptive_threshold(image)
    
    # 开运算去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # 闭运算填充
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def normalize_combined(image: np.ndarray) -> np.ndarray:
    """组合方法：CLAHE + 自适应二值化"""
    # 先CLAHE增强
    enhanced = normalize_clahe(image)
    # 再二值化
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2
    )
    return binary


METHODS = {
    "adaptive": normalize_adaptive_threshold,
    "otsu": normalize_otsu,
    "canny": normalize_canny,
    "clahe": normalize_clahe,
    "histeq": normalize_histogram_eq,
    "morphology": normalize_morphology,
    "combined": normalize_combined,
}


def process_image(input_path: str, output_path: str, method: str):
    """处理单张图像"""
    image = cv2.imread(input_path)
    if image is None:
        print(f"错误: 无法读取图像 {input_path}")
        return
    
    if method not in METHODS:
        print(f"错误: 未知方法 {method}，支持: {list(METHODS.keys())}")
        return
    
    result = METHODS[method](image)
    cv2.imwrite(output_path, result)
    print(f"保存: {output_path}")


def process_all_methods(input_path: str, output_dir: str):
    """用所有方法处理，方便对比"""
    image = cv2.imread(input_path)
    if image is None:
        print(f"错误: 无法读取图像 {input_path}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(input_path))[0]
    
    for method_name, method_func in METHODS.items():
        result = method_func(image)
        output_path = os.path.join(output_dir, f"{basename}_{method_name}.png")
        cv2.imwrite(output_path, result)
        print(f"[{method_name}] -> {output_path}")
    
    print(f"\n所有方法的结果已保存到: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="图像归一化工具")
    parser.add_argument("input", help="输入图像路径")
    parser.add_argument("-o", "--output", help="输出图像路径（不指定则自动生成）")
    parser.add_argument(
        "-m", "--method",
        choices=list(METHODS.keys()) + ["all"],
        default="all",
        help="归一化方法（默认all，输出所有方法的结果）"
    )
    args = parser.parse_args()
    
    if args.method == "all":
        output_dir = args.output or "output_normalized"
        process_all_methods(args.input, output_dir)
    else:
        if args.output:
            output_path = args.output
        else:
            base, ext = os.path.splitext(args.input)
            output_path = f"{base}_{args.method}.png"
        process_image(args.input, output_path, args.method)


if __name__ == "__main__":
    main()
