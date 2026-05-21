"""联邦学习 vs 集中训练"""
import torch, copy
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def make_client_data(n_samples=200, seed=0):
    torch.manual_seed(seed)
    X = torch.randn(n_samples, 10)
    y = (X.sum(dim=1) > 0).long()
    return TensorDataset(X, y)

def centralized_train(datasets, epochs=10):
    all_data = torch.utils.data.ConcatDataset(datasets)
    loader = DataLoader(all_data, batch_size=32, shuffle=True)
    model = nn.Linear(10, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(epochs):
        for X, y in loader:
            opt.zero_grad()
            nn.CrossEntropyLoss()(model(X), y).backward()
            opt.step()
    return model

def federated_train(datasets, rounds=10, local_epochs=5):
    global_model = nn.Linear(10, 2)
    for _ in range(rounds):
        client_states = []
        for ds in datasets:
            local = copy.deepcopy(global_model)
            loader = DataLoader(ds, batch_size=32, shuffle=True)
            opt = torch.optim.SGD(local.parameters(), lr=0.01)
            for __ in range(local_epochs):
                for X, y in loader:
                    opt.zero_grad()
                    nn.CrossEntropyLoss()(local(X), y).backward()
                    opt.step()
            client_states.append(local.state_dict())
        # FedAvg
        avg_state = {k: torch.stack([s[k] for s in client_states]).mean(0)
                     for k in client_states[0]}
        global_model.load_state_dict(avg_state)
    return global_model
