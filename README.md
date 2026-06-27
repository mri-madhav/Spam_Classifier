# Spam Mail Classifier

A Python machine learning project that classifies email messages as spam or not spam.

## Tech Stack

- Python
- pandas
- scikit-learn
- CountVectorizer
- Multinomial Naive Bayes
- Joblib
- Streamlit

## Dataset

The dataset is stored in `emails.csv` and contains two columns:

- `text`: email message
- `spam`: target label, where `1` means spam and `0` means not spam

## Project Files

- `train_model.py`: trains and evaluates the classifier
- `predict.py`: predicts the category of a new email message
- `app.py`: web interface for real-time prediction with basic phishing-risk checks
- `spam_classifier_model.pkl`: saved trained model
- `model_metrics.txt`: model evaluation results
- `requirements.txt`: required Python packages

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py
```

Test a new email:

```bash
python predict.py
```

Run the web app:

```bash
streamlit run app.py
```

## Result

The model was trained on 5,728 labeled emails and achieved 99.13% accuracy on the test set.
