# import torch
# from torch import nn

# class SimpleModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.w = nn.Parameter(torch.tensor(2.0))

#     def forward(self, x):
#         return self.w * x


# model = SimpleModel()

# # TODO 1: Create an SGD optimizer using model.parameters()
# optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

# x = torch.tensor(3.0)
# target = torch.tensor(12.0)

# for step in range(10):
#     # TODO 2: Clear gradients
#     model.zero_grad()

#     # TODO 3: Get prediction using model(x)
#     prediction = model(x)

#     # TODO 4: Calculate squared loss
#     loss = (prediction - target) ** 2

#     # TODO 5: Backpropagate
#     loss.backward()

#     # TODO 6: Update parameters
#     optimizer.step()

#     print(f"Step {step}: weight={model.w.item():.4f}")


import torch
from torch import nn


class ModelA(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        return self.w * x


class ModelB(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.tensor(2.0, requires_grad=True)

    def forward(self, x):
        return self.w * x


a = ModelA()
b = ModelB()

print("Model A parameters:", list(a.named_parameters()))
print("Model B parameters:", list(b.named_parameters()))

print("Model A state:", a.state_dict())
print("Model B state:", b.state_dict())

# Check gradient computation
loss_a = (a(torch.tensor(3.0)) - 12) ** 2
loss_b = (b(torch.tensor(3.0)) - 12) ** 2

loss_a.backward()
loss_b.backward()

print("Model A gradient:", a.w.grad)
print("Model B gradient:", b.w.grad)
