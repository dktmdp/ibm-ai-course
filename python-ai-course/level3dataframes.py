import pandas as pd
import numpy as np

# Step 1: Load the cleaned Excel file
df = pd.read_excel("student_performance.xlsx")

# Step 2: Create a Total Marks column (sum of Math, Science, English)
df["Total_Marks"] = df[["Math", "Science", "English"]].sum(axis=1)

# Step 3: Create an Average Marks column
df["Average_Marks"] = df["Total_Marks"] / 3

# Step 4: Find the top 5 students by Average Marks
top5 = df.sort_values(by="Average_Marks", ascending=False).head(5)
print("Top 5 Students:")
print(top5[["Student_ID", "Name", "Average_Marks"]])
print("\n")

# Step 5: Calculate average score per Grade
avg_per_grade = df.groupby("Grade")[["Math", "Science", "English", "Average_Marks"]].mean()
print("Average marks per Grade:")
print(avg_per_grade)
print("\n")

# Step 6: Calculate subject-wise correlation
correlation = df[["Math", "Science", "English"]].corr()
print("Correlation between subjects:")
print(correlation)
print("\n")

# Step 7: Normalize scores (0–1) using NumPy
for subject in ["Math", "Science", "English"]:
    df[subject + "_norm"] = (df[subject] - df[subject].min()) / (df[subject].max() - df[subject].min())

print("First 5 rows with normalized scores:")
print(df.head())

df["Performance"] = np.where(df["Total_Marks"] > 350, "Top Performer",np.where(df["Total_Marks"] >= 300, "Average", "Below Average"))

print(df.head())
