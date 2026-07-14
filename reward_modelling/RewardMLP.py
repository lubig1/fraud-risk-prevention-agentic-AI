import torch
import torch.nn as nn


class RewardMLP(nn.Module):
    def __init__(self):
        super(RewardMLP, self).__init__()
        self.fc1 = nn.Linear(768*2, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 1)

    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x