import json
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification, get_scheduler
from PIL import Image
import os
import random
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix
from collections import Counter
from imblearn.over_sampling import RandomOverSampler

# Cargar el JSON
with open("dataset_entrenamiento.json", "r", encoding="utf-8") as f:
    datos_entrenamiento = json.load(f)

# Verificar balance de clases
conteo_etiquetas = Counter([ejemplo["label"] for ejemplo in datos_entrenamiento])
print(f"📊 Distribución de clases antes del balanceo: {conteo_etiquetas}")

# Aplicar Oversampling si hay desbalance
ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(
    [[ejemplo] for ejemplo in datos_entrenamiento],
    [ejemplo["label"] for ejemplo in datos_entrenamiento]
)
datos_entrenamiento = [x[0] for x in X_resampled]

# Revisar el nuevo balance de clases
conteo_etiquetas = Counter([ejemplo["label"] for ejemplo in datos_entrenamiento])
print(f"📊 Distribución de clases después del balanceo: {conteo_etiquetas}")

# Definir mapeo de etiquetas
label_mapping = {"ACTANAC": 0, "AVPRIVACIDAD": 1, "CONBECARIO": 2, "CONPLANTA": 3}

# Cargar modelo y procesador
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
modelo = LayoutLMv3ForSequenceClassification.from_pretrained("microsoft/layoutlmv3-base", num_labels=len(label_mapping))

# Clase Dataset
class DocumentDataset(Dataset):
    def __init__(self, datos):
        self.datos = datos
        self.processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
    
    def __len__(self):
        return len(self.datos)

    def __getitem__(self, idx):
        ejemplo = self.datos[idx]
        image = Image.open(ejemplo["imagen"]).convert("RGB")
        encoding = self.processor(image, ejemplo["texto"], return_tensors="pt", padding="max_length", truncation=True)
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "bbox": encoding["bbox"].squeeze(0),
            "pixel_values": encoding["pixel_values"].squeeze(0),
            "label": torch.tensor(ejemplo["label"], dtype=torch.long)
        }

# Función collate
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    input_ids = pad_sequence([ejemplo["input_ids"] for ejemplo in batch], batch_first=True, padding_value=0)
    bbox = pad_sequence([ejemplo["bbox"] for ejemplo in batch], batch_first=True, padding_value=0)
    pixel_values = torch.stack([ejemplo["pixel_values"] for ejemplo in batch])
    labels = torch.tensor([ejemplo["label"] for ejemplo in batch], dtype=torch.long)
    return {"input_ids": input_ids, "bbox": bbox, "pixel_values": pixel_values, "label": labels}

# División de datos
train_data, test_data = train_test_split(datos_entrenamiento, test_size=0.2, random_state=42)

dataset_train = DocumentDataset(train_data)
dataset_test = DocumentDataset(test_data)

train_dataloader = DataLoader(dataset_train, batch_size=4, shuffle=True, collate_fn=collate_fn)
test_dataloader = DataLoader(dataset_test, batch_size=4, shuffle=False, collate_fn=collate_fn)

# Configurar modelo y entrenamiento
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo.to(device)
optimizer = torch.optim.AdamW(modelo.parameters(), lr=5e-5)
num_epochs = 7
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)
loss_fn = torch.nn.CrossEntropyLoss()

# Entrenamiento con early stopping
best_loss = float("inf")
for epoch in range(num_epochs):
    modelo.train()
    epoch_loss = 0
    for batch in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        optimizer.zero_grad()
        input_ids, bbox, pixel_values, labels = batch["input_ids"].to(device), batch["bbox"].to(device), batch["pixel_values"].to(device), batch["label"].to(device)
        outputs = modelo(input_ids=input_ids, bbox=bbox, pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(train_dataloader)
    print(f"🔹 Pérdida de la epoch {epoch+1}: {avg_loss:.4f}")
    if avg_loss < best_loss:
        best_loss = avg_loss
        modelo.save_pretrained("mejor_modelo")
        print("✅ Guardando mejor modelo...")

# Evaluación
eval_preds, eval_labels = [], []
modelo.eval()
with torch.no_grad():
    for batch in test_dataloader:
        input_ids, bbox, pixel_values, labels = batch["input_ids"].to(device), batch["bbox"].to(device), batch["pixel_values"].to(device), batch["label"].to(device)
        logits = modelo(input_ids=input_ids, bbox=bbox, pixel_values=pixel_values).logits
        eval_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
        eval_labels.extend(labels.cpu().numpy())

accuracy = accuracy_score(eval_labels, eval_preds)
print(f"🔹 Exactitud en prueba: {accuracy * 100:.2f}%")

# Matriz de confusión
cm = confusion_matrix(eval_labels, eval_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_mapping.keys(), yticklabels=label_mapping.keys())
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de Confusión")
plt.show()
