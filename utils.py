import matplotlib.pyplot as plt
import torch

def plot_gates(model):
    gates_all = []
    for module in model.modules():
        if hasattr(module, "gate_scores"):
            gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy()
            gates_all.extend(gates.flatten())
    plt.hist(gates_all, bins=50)
    plt.title("Gate Distribution")
    plt.savefig("gate_distribution.png")
    plt.show()
