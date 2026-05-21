"""差分隐私 SGD —— 不同 ε 对精度的影响"""
import torch
from torch import nn

def dp_sgd_step(model, data, target, epsilon=1.0, lr=0.01, clip=1.0):
    model.zero_grad()
    loss = nn.CrossEntropyLoss()(model(data), target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    sensitivity = 2 * clip
    scale = sensitivity / epsilon
    for p in model.parameters():
        noise = torch.distributions.Laplace(0, scale).sample(p.grad.shape)
        p.grad += noise
        p.data -= lr * p.grad
    return loss.item()
