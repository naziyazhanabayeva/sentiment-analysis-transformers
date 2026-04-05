# Sentiment Analysis
Fine-tuned a pretrained DistilBERT model on the IMDB movie review dataset for binary sentiment classification.

Used Hugging Face Datasets and Transformers to load data, tokenize text, train the model, evaluate accuracy, and make custom predictions.

~0.87–0.89 accuracy on a held-out test subset.

## Run

```bash
pip install -r requirements.txt
python train_sentiment.py