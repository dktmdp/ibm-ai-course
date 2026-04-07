import pandas as pd

df = pd.read_excel('student_performance.xlsx')

print(df.head())

print("Shape of DataFrame:", df.shape)  # (rows, columns)
print("Column names:", df.columns.tolist())
print("Data types:")
print(df.dtypes)
print("\n")

print("Missing values in each subject:")
print(df[["Math", "Science", "English"]].isna().sum())
print("\n")

print(df.describe())

