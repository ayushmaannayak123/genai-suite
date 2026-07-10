import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# 1. Load the raw data (Assuming train.csv is in data/raw/)
data_path = "../data/raw/train.csv"

if not os.path.exists(data_path):
    print(f"ERROR: Cannot find {data_path}. Make sure train.csv is downloaded and placed correctly!")
    exit()

df = pd.read_csv(data_path)

# 2. Select features
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
X = df[features].copy()
y = df['Survived']

# 3. Quick Data Cleaning
X['Age'] = X['Age'].fillna(X['Age'].median())
X['Fare'] = X['Fare'].fillna(X['Fare'].median())
X['Embarked'] = X['Embarked'].fillna('S')

# 4. Convert text to numbers
X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})
X['Embarked'] = X['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})

# 5. Train the model
print("Training the Random Forest model...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X, y)

# 6. Save it
joblib.dump(model, 'random_forest_model.pkl')
print("Success! Model saved. Your API is ready.")