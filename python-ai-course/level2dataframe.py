import pandas as pd
import numpy as np

# Step 1: Load the Excel file
df = pd.read_excel("student_performance.xlsx")

# Step 2: Fill missing marks with the **average of each subject**
for subject in ["Math", "Science", "English"]:
    mean_value = df[subject].mean()           # Compute mean ignoring NaN
    df[subject].fillna(mean_value, inplace=True)  # Replace NaN with mean

# Step 3: Ensure all marks are integers
df[["Math", "Science", "English"]] = df[["Math", "Science", "English"]].astype(int)

# Step 4: Check for duplicate Student_IDs
duplicates = df["Student_ID"].duplicated().sum()
print(f"Number of duplicate Student_IDs: {duplicates}")

# Step 5 (optional but useful): Verify cleaning
print("\nAfter cleaning:")
print(df.head())
print(df[["Math", "Science", "English"]].isna().sum())  # Should all be 0
