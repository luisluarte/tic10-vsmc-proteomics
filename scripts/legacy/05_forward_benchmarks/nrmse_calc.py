
import pandas as pd
import numpy as np

df = pd.read_csv('data/DE_analysis.csv')
y = df['logFC'].values
y = y[y != 0]

y_range = y.max() - y.min()
y_var = np.var(y, ddof=1)
rmse = 0.4104

print(f'Range: {y_range:.4f}')
print(f'Variance: {y_var:.4f}')
print(f'NRMSE: {rmse / y_range:.4f}')
print(f'R2: {1 - (rmse**2 / y_var):.4f}')

