import torch
from torch import nn
from torch.nn import functional as F

class MLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(140,512),nn.ReLU(),nn.Dropout(.1),nn.Linear(512,512),nn.ReLU(),nn.Dropout(.1),nn.Linear(512,512),nn.ReLU(),nn.Dropout(.1),nn.Linear(512,1))
    def forward(self,x):return self.net(F.one_hot(x,20).float().flatten(1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Sequential(nn.Conv1d(20,128,3,padding=1),nn.ReLU(),nn.Conv1d(128,128,3,padding=1),nn.ReLU())
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*7,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,1))
    def forward(self,x):return self.head(self.conv(F.one_hot(x,20).float().transpose(1,2)))
