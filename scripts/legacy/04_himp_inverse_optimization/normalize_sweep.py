import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
de_res["pi_score"] = np.abs(de_res["logFC"]) * -np.log10(de_res["adj.P.Val"] + 1e-300)
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))
pi_map = dict(zip(de_res["ID"], de_res["pi_score"]))

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))

Y_obs = np.zeros(len(nodes))
for i, n in enumerate(nodes):
    if n in logfc_map: Y_obs[i] = logfc_map[n]
active_idx = np.where(Y_obs != 0)[0]
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])
sorted_active_idx = active_idx[np.argsort(pi_target)[::-1]]

df = pd.read_csv("data/scratch/target_sweep_results.csv")

base_losses = []
explained_vars = []

for T, loss in zip(df["T"], df["Loss"]):
    targets = sorted_active_idx[:T]
    y_true = Y_obs[targets]
    base_loss = np.sum(np.log(np.cosh(y_true)))
    base_losses.append(base_loss)
    # Pseudo R^2: 1 - (Loss / Base_Loss)
    explained_var = max(0, 1.0 - (loss / base_loss))
    explained_vars.append(explained_var)

df["Base_Loss"] = base_losses
df["Explained_Variance"] = explained_vars
df.to_csv("data/scratch/target_sweep_normalized.csv", index=False)

plt.style.use("dark_background")
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

ax1.plot(df["T"], df["Explained_Variance"] * 100, marker='o', color='#00ffcc', linewidth=3)
ax1.set_ylabel("% Variance Explained", fontsize=12, fontweight='bold', color='#00ffcc')
ax1.grid(True, alpha=0.2)
ax1.set_title("Robustness Sweep: % Variance Explained vs Included DE Targets", fontsize=16, fontweight='bold')

ax2.plot(df["T"], df["Complexity"], marker='s', color='#ff3333', linewidth=3, linestyle='--')
ax2.set_ylabel("Complexity (Upstream Targets)", fontsize=12, fontweight='bold', color='#ff3333')
ax2.grid(True, alpha=0.2)

ax3.plot(df["T"], df["P_Value"], marker='^', color='white', linewidth=3)
ax3.axhline(0.05, color='yellow', linestyle=':', label='p=0.05 threshold')
ax3.set_yscale('log')
ax3.set_ylabel("Permutation P-Value", fontsize=12, fontweight='bold', color='white')
ax3.set_xlabel("Number of Included DE Targets (T)", fontsize=14, fontweight='bold')
ax3.legend(loc='upper left')
ax3.grid(True, alpha=0.2)

sweet_spot = df["T"][np.argmax(df["Explained_Variance"])]
for ax in [ax1, ax2, ax3]:
    ax.axvline(10, color='gray', linestyle='--', alpha=0.5, label='Original Selection (T=10)')

fig.tight_layout()
fig.savefig("figures/scratch/target_sweep_normalized.png", dpi=300, bbox_inches="tight")
print(df[["T", "Loss", "Base_Loss", "Explained_Variance"]])
