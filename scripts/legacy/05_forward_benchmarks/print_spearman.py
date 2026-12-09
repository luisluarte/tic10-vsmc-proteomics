import pandas as pd
from scipy.stats import spearmanr
df = pd.read_csv("data/scratch/joint_hbo_predictions.csv")
print("Global:", spearmanr(df["Observed"], df["Predicted"])[0])
ext = df[df["Observed"].abs() >= 1.0]
print("Extreme:", spearmanr(ext["Observed"], ext["Predicted"])[0])
