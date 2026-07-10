import sqlite3
import pandas as pd
import os

# 1. Setup paths (Running from the root project folder)
gold_path = 'data/gold/clean_data.csv'
db_path = 'data/gold/titanic.db'

# Load the cleaned data
try:
    df = pd.read_csv(gold_path)
except FileNotFoundError:
    print(f"Error: Could not find {gold_path}. Did you run the ETL script first?")
    exit()

# Connect to SQLite Database (this creates the file if it doesn't exist)
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

print("--- BUILDING NORMALIZED SCHEMA ---")

# 2. CREATE TABLE STATEMENTS WITH CONSTRAINTS
# Table 1: Core Passenger Info
cursor.execute('''
CREATE TABLE IF NOT EXISTS Passengers (
    PassengerId INTEGER PRIMARY KEY,
    Pclass INTEGER,
    Name TEXT,
    Sex INTEGER,
    Age INTEGER,
    CHECK (Age >= 0),
    CHECK (Sex IN (0, 1))
)
''')

# Table 2: Journey Details
cursor.execute('''
CREATE TABLE IF NOT EXISTS Journey (
    PassengerId INTEGER PRIMARY KEY,
    Fare REAL,
    Embarked INTEGER,
    FOREIGN KEY(PassengerId) REFERENCES Passengers(PassengerId),
    CHECK (Fare >= 0),
    CHECK (Embarked IN (0, 1, 2))
)
''')

# Table 3: Family Details
cursor.execute('''
CREATE TABLE IF NOT EXISTS Family (
    PassengerId INTEGER PRIMARY KEY,
    SibSp INTEGER DEFAULT 0,
    Parch INTEGER DEFAULT 0,
    FOREIGN KEY(PassengerId) REFERENCES Passengers(PassengerId)
)
''')

# Table 4: Survival Target
cursor.execute('''
CREATE TABLE IF NOT EXISTS Survival_Status (
    PassengerId INTEGER PRIMARY KEY,
    Survived INTEGER NOT NULL,
    FOREIGN KEY(PassengerId) REFERENCES Passengers(PassengerId),
    CHECK (Survived IN (0, 1))
)
''')

# 3. INSERT DATA INTO NORMALIZED TABLES
print("--- INSERTING DATA ---")
df[['PassengerId', 'Pclass', 'Sex', 'Age']].to_sql('Passengers', conn, if_exists='replace', index=False)
df[['PassengerId', 'Fare', 'Embarked']].to_sql('Journey', conn, if_exists='replace', index=False)
df[['PassengerId', 'SibSp', 'Parch']].to_sql('Family', conn, if_exists='replace', index=False)
df[['PassengerId', 'Survived']].to_sql('Survival_Status', conn, if_exists='replace', index=False)

conn.commit()
conn.close()

print(f"Success! Database normalized and saved to: {db_path}")