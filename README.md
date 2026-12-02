# Phishing Email Detection Model

## Project Description
A Python-based machine learning project that classifies email messages as Phishing or Safe using Scikit-learn.

## Features
- Trains a machine learning model using labelled email data.
- Analyzes email text and suspicious keywords.
- Detects URLs in email content.
- Classifies emails as Phishing or Safe.
- Displays model accuracy.
- Generates a confusion matrix.

## Technologies Used
- Python 3
- Pandas
- Scikit-learn
- Matplotlib

## How to Run
Install the required libraries:

```bash
python3 -m pip install -r requirements.txt
```

Run the project:

```bash
python3 main.py
```

## Project Structure

```text
Phishing-Email-Detection/
├── main.py
├── README.md
├── requirements.txt
├── data/
│   └── emails.csv
└── reports/
    └── confusion_matrix.png
```

## Expected Outcome
The model predicts whether an entered email is Phishing or Safe and displays evaluation results.

## Note
This is an educational demonstration using a small synthetic dataset. It should