"""人脸识别攻击工具"""
import torch, cv2, numpy as np

def simulate_print_attack(face_img):
    """模拟打印-翻拍质量损失"""
    h, w = face_img.shape[:2]
    # 模拟打印：高斯模糊 + 降分辨率 + 色彩退化
    blurred = cv2.GaussianBlur(face_img, (7, 7), 0)
    resized = cv2.resize(blurred, (w//2, h//2))
    restored = cv2.resize(resized, (w, h))
    return restored

def test_lighting_robustness(model, face_tensor, noise_std=0.1):
    """测试不同光照噪声下的embedding稳定性"""
    embeddings = []
    for _ in range(10):
        noisy = face_tensor + torch.randn_like(face_tensor) * noise_std
        noisy = torch.clamp(noisy, 0, 1)
        with torch.no_grad():
            emb = model(noisy.unsqueeze(0))
        embeddings.append(emb)
    embeddings = torch.stack(embeddings)
    # 计算 pairwise 余弦距离的标准差 → 越大越不稳定
    mean_emb = embeddings.mean(0)
    distances = torch.nn.functional.cosine_similarity(
        embeddings.squeeze(), mean_emb.expand(10, -1), dim=-1
    )
    return distances.std().item()  # 越小越稳定
