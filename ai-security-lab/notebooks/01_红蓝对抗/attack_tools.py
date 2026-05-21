"""FGSM + PGD 攻击工具包（红队）"""
import torch
import torch.nn as nn

def fgsm_attack(model, images, labels, epsilon=0.03):
    images.requires_grad = True
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    model.zero_grad()
    loss.backward()
    perturbed = images + epsilon * images.grad.sign()
    return torch.clamp(perturbed, 0, 1)

def pgd_attack(model, images, labels, epsilon=0.03, alpha=0.01, steps=10):
    original = images.clone().detach()
    for _ in range(steps):
        images = images.clone().detach().requires_grad_(True)
        outputs = model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            images = images + alpha * images.grad.sign()
            images = torch.min(torch.max(images, original - epsilon), original + epsilon)
            images = torch.clamp(images, 0, 1)
    return images

def evaluate_attack(model, clean_imgs, adv_imgs, labels):
    """返回攻击前后的准确率"""
    with torch.no_grad():
        clean_acc = (model(clean_imgs).argmax(1) == labels).float().mean()
        adv_acc = (model(adv_imgs).argmax(1) == labels).float().mean()
    return clean_acc.item(), adv_acc.item()
