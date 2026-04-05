from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
import evaluate
from transformers import TrainingArguments
from transformers import Trainer
import torch

dataset = load_dataset("imdb")
print(dataset)

# one sample
print(dataset["train"][0])
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased") # pretrained model


def tokenize_function(examples): # convert text into tokens
    return tokenizer(examples["text"], truncation=True)


tokenized_dataset = dataset.map(tokenize_function, batched=True)

# load metric
accuracy = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1) # pick the most likely class
    return accuracy.compute(predictions=predictions, references=labels)

# i use asubset for faster training
train_dataset = tokenized_dataset["train"].shuffle(seed=42).select(range(2000))
eval_dataset = tokenized_dataset["test"].shuffle(seed=42).select(range(500))

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=1, # since small dataset, 1 is enough
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()
eval_results = trainer.evaluate()

print("\nEvaluation results:")
print(f"Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"Loss: {eval_results['eval_loss']:.4f}")

# move best model to cpu for prediction
device = torch.device("cpu")
trainer.model.to(device)

# my test sentence
text = "I believe this is a great movie!"
# tokenize input
inputs = tokenizer(
    text, 
    return_tensors="pt",
    truncation=True
)
inputs = {k: v.to(device) for k, v in inputs.items()}
outputs = trainer.model(**inputs)
predicted_label = outputs.logits.argmax(dim=-1).item()
label_names = {0: "Negative", 1: "Positive"} # should predict 1

print("Text:", text)
print("Predicted sentiment:", label_names[predicted_label])