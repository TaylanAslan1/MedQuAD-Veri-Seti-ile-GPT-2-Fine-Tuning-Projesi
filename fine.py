from datasets import load_dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
import os

# 1. MedQuAD veri setini indir
dataset = load_dataset("medquad")

# 2. Soru-cevapları "Soru: ... Cevap: ..." formatında hazırlayan fonksiyon
def prepare_text(example):
    return "Soru: " + example["question"] + " Cevap: " + example["answer"]

# 3. Eğitim ve doğrulama verilerini metin listesi olarak al
train_texts = [prepare_text(x) for x in dataset['train']]
valid_texts = [prepare_text(x) for x in dataset['validation']]

# 4. Metin dosyalarını kaydet
os.makedirs("data", exist_ok=True)

with open("data/train.txt", "w", encoding="utf-8") as f:
    for line in train_texts:
        f.write(line + "\n")

with open("data/valid.txt", "w", encoding="utf-8") as f:
    for line in valid_texts:
        f.write(line + "\n")

print(f"Train samples: {len(train_texts)}, Validation samples: {len(valid_texts)}")

# 5. Hugging Face datasets ile bu metin dosyalarını tekrar yükle
from datasets import load_dataset
dataset = load_dataset('text', data_files={'train': 'data/train.txt', 'validation': 'data/valid.txt'})

# 6. Tokenizer ve model yükle
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

# GPT-2'nin pad tokenı yok, eos tokenı pad olarak ayarla
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id

# 7. Veriyi tokenize et
def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# 8. Data collator (language modeling için)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 9. Eğitim ayarları
training_args = TrainingArguments(
    output_dir="./gpt2-medquad-finetuned",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=2,
    save_steps=500,
    logging_dir="./logs",
    logging_steps=100,
    load_best_model_at_end=True,
)

# 10. Trainer oluştur
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
)

# 11. Eğitimi başlat
trainer.train()

# 12. Modeli ve tokenizer'ı kaydet
trainer.save_model("./gpt2-medquad-finetuned")
tokenizer.save_pretrained("./gpt2-medquad-finetuned")

print("Fine-tuning tamamlandı ve model kaydedildi.")
