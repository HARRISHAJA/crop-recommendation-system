import pandas as pd

# Load dataset
df = pd.read_csv("Crop_recommendation.csv")

# Show first 5 rows
print(df.head())

# Check column info
print(df.info())

# Check unique crops
print(df['label'].unique())
