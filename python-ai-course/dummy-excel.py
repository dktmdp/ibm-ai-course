import pandas as pd
import numpy as np

np.random.seed(42)

data = {
    "Student_ID": range(1, 51),
    "Name": [f"Student_{i}" for i in range(1, 51)],
    "Grade": np.random.choice([9, 10, 11, 12], 50),
    "Math": np.random.choice([np.nan, *range(40, 101)], 50),
    "Science": np.random.choice([np.nan, *range(35, 101)], 50),
    "English": np.random.choice([np.nan, *range(45, 101)], 50),
    "Attendance": np.random.randint(60, 100, 50),
    "Gender": np.random.choice(["M", "F"], 50),
    "City": np.random.choice(["Delhi", "Mumbai", "Chennai", "Kolkata"], 50)
}

df = pd.DataFrame(data)
df.to_excel("student_performance.xlsx", index=False)
