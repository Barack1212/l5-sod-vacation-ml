import pandas as pd
import matplotlib.pyplot as plt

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

counts = df["result"].value_counts().sort_index()
plt.bar(["Fail", "Pass"], [counts[0], counts[1]], color=["indianred", "seagreen"])
plt.title("Pass vs Fail")
plt.xlabel("Result")
plt.ylabel("Students")
plt.tight_layout()
plt.savefig("../screenshots/pass_fail.png")
plt.close()

plt.hist(df["attendance_rate"], bins=10, edgecolor="black")
plt.title("Attendance Rate")
plt.xlabel("Attendance (%)")
plt.ylabel("Students")
plt.tight_layout()
plt.savefig("../screenshots/attendance_hist.png")
plt.close()

att_group = pd.cut(
    df["attendance_rate"],
    bins=[0, 60, 75, 90, 101],
    right=False,
    labels=["<60", "60-74", "75-89", "90+"],
)
grouped = pd.crosstab(att_group, df["result"])
grouped.columns = ["Fail", "Pass"]
grouped.plot(kind="bar", color=["indianred", "seagreen"])
plt.title("Attendance vs Result")
plt.xlabel("Attendance (%)")
plt.ylabel("Students")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../screenshots/attendance_vs_result.png")
plt.close()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

# separate features from the target column
X = df.drop(columns=["result"])
y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n--- Model Development ---")
print("Model: LogisticRegression (with StandardScaler)")
print("Split: 80/20, test_size=0.2, random_state=42")
print("Parameters: max_iter=1000, random_state=42")
print("Train rows:", len(X_train), "Test rows:", len(X_test))

# scale first because attendance is 0-100 and assignments are 0-10
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("\nPredictions:", predictions.tolist())
print("Actual:     ", y_test.tolist())
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))
