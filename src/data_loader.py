import pandas as pd

# Load the dataset
df = pd.read_csv("data/college_faq.csv")

# Display first 5 records
print(df.head())

# Display dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Check duplicate records
print("Duplicate records:", df.duplicated().sum())