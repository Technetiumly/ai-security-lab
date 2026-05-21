"""对抗训练防御工具包（蓝队）"""
import torch
import torch.nn as nn
from attack_tools import fgsm_attack

def adversarial_train_step(model, images, labels, optimizer, epsilon=0.03, mix_ratio=0.5):
    batch_size = images.size(0)
    n_adv = int(batch_size * mix_ratio)
    adv_images = fgsm_attack(model, images[:n_adv], labels[:n_adv], epsilon)
    mixed_imgs = torch.cat([images[n_adv:], adv_images], dim=0)
    mixed_lbls = torch.cat([labels[n_adv:], labels[:n_adv]], dim=0)
    optimizer.zero_grad()
    loss = nn.CrossEntropyLoss()(model(mixed_imgs), mixed_lbls)
    loss.backward()
    optimizer.step()
    return loss.item()
