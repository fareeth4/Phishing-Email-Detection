
import pandas as pd
import re
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


# Extract email text and useful features
def extract_features(email):
    url_count = len(re.findall(r'https?://\S+|www\.\S+', email))

    suspicious_words = [
        "urgent", "verify", "password", "claim",
        "free", "suspended", "reward", "click"
    ]

    keyword_count = sum(
        1 for word in suspicious_words if word in email.lower()
    )

    return (
        email
        + " URL_COUNT_" + str(url_count)
        + " KEYWORD_COUNT_" + str(keyword_count)
    )


# Main function
def main():
    print("=" * 40)
    print("       PHISHING EMAIL DETECTOR")
    print("=" * 40)

    # Load dataset
    data = pd.read_csv("data/emails.csv")

    data["email"] = data["email"].fillna("")
    data["label"] = data["label"].str.strip()

    # Extract features
    data["features"] = data["email"].apply(extract_features)

    X = data["features"]
    y = data["label"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Convert text into numerical values
    vectorizer = TfidfVectorizer()

    X_train_vector = vectorizer.fit_transform(X_train)
    X_test_vector = vectorizer.transform(X_test)

    # Train model
    model = LogisticRegression()
    model.fit(X_train_vector, y_train)

    # Test model
    predictions = model.predict(X_test_vector)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel Training Completed!")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Create confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["Phishing", "Safe"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Phishing", "Safe"]
    )

    display.plot(cmap="Blues")
    plt.title("Phishing Email Confusion Matrix")
    plt.tight_layout()

    # Save confusion matrix
    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/confusion_matrix.png")

    print("\nConfusion matrix saved in reports folder.")

    # Show graph without blocking terminal input
    plt.show(block=False)

    # Predict a new email
    print("\n" + "=" * 40)
    print("ENTER YOUR EMAIL TO CHECK")
    print("=" * 40)

    email = input("Email: ").strip()

    if not email:
        print("Please enter an email.")
        return

    email_features = extract_features(email)
    email_vector = vectorizer.transform([email_features])

    result = model.predict(email_vector)[0]

    print("\nEmail Prediction:", result)

    if result == "Phishing":
        print("Warning: This email may be suspicious.")
    else:
        print("This email is classified as Safe by the model.")

    print("\nConfusion matrix saved in reports folder.")

    # Keep graph visible until user closes it
    input("\nPress Enter to finish the program...")
    plt.close("all")


if __name__ == "__main__":
    main()
