

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error


df = pd.read_csv("data_cleaned.csv")


print("First 5 rows of the dataset:")
print(df.head())


print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())


plt.figure(figsize=(10,6))
sns.histplot(df.select_dtypes(include='number').melt(value_name="Value")["Value"], bins=30, kde=True)
plt.title("Overall Numerical Data Distribution")
plt.xlabel("Values")
plt.ylabel("Frequency")
plt.show()


if 'State' in df.columns or 'state' in df.columns:
    state_col = 'State' if 'State' in df.columns else 'state'
    
    plt.figure(figsize=(10,6))
    state_counts = df[state_col].value_counts().head(10)
    sns.barplot(x=state_counts.values, y=state_counts.index, palette="viridis")
    plt.title("Top 10 States by Record Count")
    plt.xlabel("Number of Records")
    plt.ylabel("State")
    plt.show()
    
    print("\nTop 10 States contributing most records:")
    print(state_counts)
else:
    print("\nNo 'State' column found in dataset.")


numeric_cols = df.select_dtypes(include='number').columns

if len(numeric_cols) >= 2:
    X = df[[numeric_cols[0]]] 
    y = df[numeric_cols[1]]   
    
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
   
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    
    y_pred = model.predict(X_test)
    
    
    print("\nLinear Regression Results:")
    print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
    print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.4f}")
    
   
    plt.figure(figsize=(8,6))
    sns.scatterplot(x=X_test.squeeze(), y=y_test, color='blue', label='Actual')
    sns.lineplot(x=X_test.squeeze(), y=y_pred, color='red', label='Predicted')
    plt.title(f"Linear Regression: {numeric_cols[0]} vs {numeric_cols[1]}")
    plt.xlabel(numeric_cols[0])
    plt.ylabel(numeric_cols[1])
    plt.legend()
    plt.show()
else:
    print