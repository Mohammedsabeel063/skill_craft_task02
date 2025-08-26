import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set Seaborn style
sns.set(style="whitegrid")

# Load CSV files
train_df = pd.read_csv("titanic/train.csv")
test_df = pd.read_csv("titanic/test.csv")
gender_df = pd.read_csv("titanic/gender_submission.csv")

# Show dataset info
print("Train Data Info:")
print(train_df.info())
print("\nMissing Values:\n", train_df.isnull().sum())

# Fill missing Age with median
train_df['Age'].fillna(train_df['Age'].median(), inplace=True)

# Fill missing Embarked with mode
train_df['Embarked'].fillna(train_df['Embarked'].mode()[0], inplace=True)

# Drop Cabin (too many missing values)
train_df.drop(columns='Cabin', inplace=True)

# Convert categorical columns
train_df['Sex'] = train_df['Sex'].map({'male': 0, 'female': 1})
train_df['Embarked'] = train_df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# ----------------------------
# EDA Visualizations and Save
# ----------------------------

# 1. Survival by Gender
plt.figure(figsize=(10, 5))
sns.countplot(data=train_df, x='Survived', hue='Sex')
plt.title("Survival Count by Gender")
plt.savefig("survival_by_gender.png")  # Save image
plt.show()

# 2. Age Distribution
plt.figure(figsize=(10, 5))
sns.histplot(train_df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")  # Save image
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(train_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.savefig("correlation_heatmap.png")  # Save image
plt.show()

# Save cleaned data to new CSV
train_df.to_csv("titanic/train_cleaned.csv", index=False)

print("\n✅ Titanic data cleaned, visualized, and saved successfully.")
