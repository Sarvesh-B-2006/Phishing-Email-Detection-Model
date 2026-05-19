import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
import matplotlib.pyplot as plt
import seaborn as sns

class TextStatsExtractor(BaseEstimator, TransformerMixin):
    """Extracts custom numerical features from text data."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X is expected to be a pandas Series or list of strings
        features = []
        for text in X:
            if not isinstance(text, str):
                text = ""
            # Feature 1: Length of email
            length = len(text)
            # Feature 2: Number of URLs (basic regex)
            url_count = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text))
            # Feature 3: Number of exclamation marks
            exclam_count = text.count('!')
            # Feature 4: Contains 'urgent' or 'account'
            urgent_flag = 1 if re.search(r'\b(urgent|account|password|bank|update)\b', text.lower()) else 0
            
            features.append([length, url_count, exclam_count, urgent_flag])
            
        return np.array(features)

def main():
    print("Loading dataset from GitHub...")
    url = "https://raw.githubusercontent.com/uzmabb182/Data_622/refs/heads/main/final_project_data_622/Phishing_Email.csv"
    try:
        df = pd.read_csv(url)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("Dataset loaded successfully.")
    print(f"Shape: {df.shape}")
    
    # Preprocessing
    print("Preprocessing data...")
    # The columns are ['Unnamed: 0', 'Email Text', 'Email Type']
    df = df.dropna(subset=['Email Text', 'Email Type'])
    
    X = df['Email Text']
    # Map 'Safe Email' to 0 and 'Phishing Email' to 1
    y = df['Email Type'].map({'Safe Email': 0, 'Phishing Email': 1})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Engineering
    print("Building feature extraction pipeline...")
    pipeline = Pipeline([
        ('features', FeatureUnion([
            ('text_stats', TextStatsExtractor()),
            ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000))
        ])),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    # Model Training
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # Evaluation
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n--- Results ---")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))
    
    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Safe', 'Phishing'], yticklabels=['Safe', 'Phishing'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title(f'Confusion Matrix (Accuracy: {acc:.2f})')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix plot saved as 'confusion_matrix.png'.")

if __name__ == "__main__":
    main()
