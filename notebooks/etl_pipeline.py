import pandas as pd

# 1. Setup Directories (Using the folders you already created)
raw_path = 'data/raw/train.csv'
gold_path = 'data/gold/clean_data.csv'

# 2. Load and Inspect
print("--- LOADING DATA ---")
try:
    df = pd.read_csv(raw_path)
except FileNotFoundError:
    print(f"Error: Could not find {raw_path}. Make sure you are running this from the root project folder!")
    exit()

print(f"Initial Shape: {df.shape}\n")
print("First 5 Rows:\n", df.head(), "\n")

print("--- DATASET INFO ---")
df.info()
print("\nMissing Values:\n", df.isnull().sum(), "\n")
print("Duplicate Rows:", df.duplicated().sum(), "\n")

# 3. Data Cleaning (ETL)
print("--- CLEANING DATA ---")
# Remove duplicates
df.drop_duplicates(inplace=True)

# Handle missing numerical values using the median
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Handle missing categorical values using the mode
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Fix incorrect data types
df['Age'] = df['Age'].astype(int)
df['Fare'] = df['Fare'].round(2)

# 4. Save to your manual Gold Folder
df.to_csv(gold_path, index=False)
print(f"Final Cleaned Dataset Shape: {df.shape}")
print(f"Saved successfully to: {gold_path}")