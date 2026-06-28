import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

def load_and_preprocess_data():
    # Load data
    data = pd.read_csv("heart.csv")
    
    # Remove duplicates
    data = data.drop_duplicates()
    
    # Separate features and target
    X = data.drop('target', axis=1)
    y = data['target']
    
    return X, y

    def train_and_save_model():
     X, y = load_and_preprocess_data()
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    
    # Save model
    joblib.dump(model, 'model_joblib_heart')
    print("Model trained and saved successfully!")

if __name__ == "__main__":
    train_and_save_model()