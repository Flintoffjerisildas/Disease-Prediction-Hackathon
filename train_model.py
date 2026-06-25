import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

def main():
    print("--- Phase 1: Model Training Started ---")
    
    # 1. Load the dataset (assumes heart.csv is in the same directory)
    print("Loading dataset from 'heart.csv'...")
    try:
        data = pd.read_csv('heart.csv')
        print(f"Dataset successfully loaded! Shape: {data.shape}")
    except FileNotFoundError:
        print("Error: 'heart.csv' not found. Please ensure it is in the root directory.")
        return

    # 2. Separate features (X) and target label (y)
    # The last column 'target' is what we want to predict (1 = heart disease, 0 = healthy)
    X = data.drop(columns=['target'])
    y = data['target']

    # 3. Split the data into 80% training and 20% testing sets
    # random_state is set to 42 for reproducible results
    print("Splitting dataset into train (80%) and test (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Train a basic Logistic Regression model
    # We increase max_iter to 1000 to ensure the optimizer converges fully
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 5. Evaluate the model and print the accuracy score
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Training Complete!")
    print(f"Test Set Accuracy: {accuracy * 100:.2f}%")

    # 6. Save the trained model to a file called 'heart_model.pkl'
    model_filename = 'heart_model.pkl'
    print(f"Saving model to '{model_filename}'...")
    joblib.dump(model, model_filename)
    print("Model saved successfully! Ready for deployment in the Streamlit web app.\n")

if __name__ == '__main__':
    main()
