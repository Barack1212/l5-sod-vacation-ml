import pandas as pd

df = pd.read_csv("../data/students.csv")

print("Shape:", df.shape)
print(df.head())
print()
df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())

for col in ["support_level", "result"]:
    df[col] = df[col].str.strip()
    df[col] = df[col].replace("", pd.NA)

before = len(df)
df = df.drop_duplicates().copy()
print("\nDuplicates removed:", before - len(df))

num_cols = [
    "attendance_rate",
    "study_hours_per_week",
    "previous_score",
    "assignments_completed",
]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

missing = df.isnull().sum().sum()
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in ["support_level", "result"]:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Missing values filled:", missing)

before = len(df)
df = df[
    df["attendance_rate"].between(0, 100)
    & df["study_hours_per_week"].between(0, 168)
    & df["previous_score"].between(0, 100)
    & df["assignments_completed"].between(0, 10)
    & (df["assignments_completed"] % 1 == 0)
    & df["support_level"].isin(["low", "medium", "high"])
    & df["result"].isin(["Pass", "Fail"])
].copy()

df["assignments_completed"] = df["assignments_completed"].astype(int)
print("Bad rows removed:", before - len(df))

# convert text categories to numbers
print("\nsupport_level before:", df["support_level"].value_counts().to_dict())
print("result before:", df["result"].value_counts().to_dict())

df["support_level"] = df["support_level"].map({"low": 0, "medium": 1, "high": 2}).astype(int)
df["result"] = df["result"].map({"Fail": 0, "Pass": 1}).astype(int)

print("support_level after:", df["support_level"].value_counts().sort_index().to_dict())
print("result after:", df["result"].value_counts().sort_index().to_dict())

df = df.reset_index(drop=True)

print("\nFinal check:")
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print("\nTypes:")
print(df.dtypes)
print("\nFirst rows:")
print(df.head())
print("\nSummary:")
print(df.describe())
