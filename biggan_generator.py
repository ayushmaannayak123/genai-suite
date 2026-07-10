import nltk
import os
import torch
from torchvision.utils import save_image
from pytorch_pretrained_biggan import BigGAN, one_hot_from_names, truncated_noise_sample
import pandas as pd
import shutil

# --- NLTK FIX: Download WordNet locally ---
nltk_data_dir = os.path.join(os.getcwd(), 'data', 'nltk_data')
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.insert(0, nltk_data_dir)
nltk.download('wordnet', download_dir=nltk_data_dir, quiet=True)

# 1. Setup Directories
output_dir = 'data/synthetic/images'
os.makedirs(output_dir, exist_ok=True)
metadata_path = 'data/synthetic/synthetic_dataset_metadata.csv'

# 2. Load Model
print("Loading BigGAN weights...")
model = BigGAN.from_pretrained('biggan-deep-256')
model.eval()

# 3. Generate
target_classes = ['tabby', 'golden retriever']
metadata_records = []

print("Generating images...")
with torch.no_grad():
    for class_name in target_classes:
        class_vector = one_hot_from_names([class_name], batch_size=1)
        noise_vector = truncated_noise_sample(truncation=0.4, batch_size=1)
        
        output = model(torch.tensor(noise_vector), torch.tensor(class_vector), 0.4)
        output = (output + 1) / 2.0
        
        filename = f"{class_name.replace(' ', '_')}.png"
        save_image(output[0], os.path.join(output_dir, filename))
        metadata_records.append({'filename': filename, 'class': class_name})

pd.DataFrame(metadata_records).to_csv(metadata_path, index=False)
print("Success! Check the 'data/synthetic' folder.")