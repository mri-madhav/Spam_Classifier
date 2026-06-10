<<<<<<< HEAD
# Spam Mail Classifier

This project uses a **Multinomial Naive Bayes** model to classify emails as spam or not spam.

## Files

- `emails.csv` - dataset with email text and labels
- `train_model.py` - trains and saves the Naive Bayes model
- `predict.py` - predicts whether a new email is spam
- `spam_classifier_model.pkl` - saved trained model, created after training
- `model_metrics.txt` - accuracy, classification report, and confusion matrix
- `requirements.txt` - Python packages needed for the project

## Dataset Format

The dataset has two columns:

```csv
text,spam
```

- `text` contains the email message
- `spam` contains the label
- `1` means spam
- `0` means not spam

## Model Used

The project uses this machine learning pipeline:

```text
Email text -> Count vectorizer -> Multinomial Naive Bayes -> Prediction
```

The count vectorizer converts email text into numeric word-frequency features. Multinomial Naive Bayes then learns patterns that separate spam from not spam.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py
```

Predict a new email:

```bash
python predict.py
```

Example spam message:

```text
Congratulations, you won a free prize. Click now to claim your reward.
```

Example not spam message:

```text
Hi, can we meet tomorrow to discuss the project?
```

## Output

After training, the program creates:

- `spam_classifier_model.pkl`
- `model_metrics.txt`

Open `model_metrics.txt` to see the model accuracy and evaluation report.
=======
# Spam_Classifier
>>>>>>> 29e6c76086b9fc9207f9fff020fcffab70254ad7
