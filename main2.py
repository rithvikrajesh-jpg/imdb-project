import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Try to load a local IMDB CSV if present, otherwise fall back to seaborn's penguins
csv_path = 'IMDB Dataset.csv'
if os.path.exists(csv_path):
	print(f"Loading local CSV: {csv_path}")
	df = pd.read_csv(csv_path)
	source = 'local_csv'
else:
	print("Local CSV not found; loading seaborn 'penguins' dataset for demo")
	df = sns.load_dataset('penguins')
	source = 'seaborn_penguins'

print('Source:', source)
print('Columns:', list(df.columns))

# Basic views
print(df.head(10))
print('Shape:', df.shape)
print(df.tail())

# Summary checks
print('Nulls per column:\n', df.isnull().sum())
print('Data types:\n', df.dtypes)

# Info (prints to stdout)
df.info()

# Basic descriptive stats
print('Describe (numeric):\n', df.describe())
print('Describe (all):\n', df.describe(include='all'))

# Correlation matrix (numeric only)
corr = df.corr(numeric_only=True)
print('Correlation matrix:\n', corr)

# Plotting: histograms and boxplots for numeric columns if present
num_df = df.select_dtypes(include=[np.number])
if not num_df.empty:
	num_df.hist(figsize=(12, 8))
	plt.tight_layout()
	plt.show()

	try:
		num_df.plot(kind='box', subplots=True, layout=(max(1, (num_df.shape[1]+1)//2), 2), sharex=False, sharey=False, figsize=(10, 6))
		plt.tight_layout()
		plt.show()
	except Exception:
		pass
else:
	print('No numeric columns to plot.')

# Safe categorical summaries: only print/value-count and plot if those columns exist
for col in ('sex', 'island', 'species'):
	if col in df.columns:
		print(f"Value counts for {col}:\n", df[col].value_counts())

if 'sex' in df.columns:
	sns.countplot(data=df, x='sex')
	plt.show()