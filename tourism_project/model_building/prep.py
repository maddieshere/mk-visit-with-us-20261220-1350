import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")
df.drop(columns=["CustomerID", "Unnamed: 0"], errors="ignore", inplace=True)

# -----------------------------------------
# Categorical Feature Cleaning
# -----------------------------------------

# Standardize MaritalStatus
df["MaritalStatus"] = df["MaritalStatus"].str.strip()

df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"})

# Standardize Gender
df["Gender"] = df["Gender"].str.strip()

df["Gender"] = df["Gender"].replace(
    {"Fe Male": "Female"})

# Standardize Occupation
df["Occupation"] = df["Occupation"].replace(
    {"Free Lancer": "Freelancer"})

# Verify categorical values after cleaning
print("Marital Status Distribution:")
print(df["MaritalStatus"].value_counts())

print("\nGender Distribution:")
print(df["Gender"].value_counts())

print("\nOccupation Distribution:")
print(df["Occupation"].value_counts())

# -----------------------------------------
# Train-Test Split
# -----------------------------------------

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the imbalanced product taken ratio across splits
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Data prepared: train/test splits written.")
print(f"Train: {X_train.shape[0]} rows, {X_train.shape[1]} columns")
print(f"Test: {X_test.shape[0]} rows, {X_test.shape[1]} columns")
