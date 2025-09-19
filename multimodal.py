# Multimodal Meme Classification for Harmful Content Detection
# Liza Ghosh, Sakthi Sathya Pasupathy, Shivam Choudhary

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import requests
from io import BytesIO
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.optim import AdamW 
from transformers import (
    BertTokenizer, BertModel,
    RobertaTokenizer, RobertaModel,
    ViTFeatureExtractor, ViTModel,
    get_linear_schedule_with_warmup 
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.metrics import roc_curve, auc

os.environ['KAGGLE_CONFIG_DIR']= os.path.join(os.getcwd(), '.kaggle')
import kagglehub

# Directory to save plots and results
plots_dir= os.path.join(os.getcwd(), "plots") 
if not os.path.exists(plots_dir):
    os.makedirs(plots_dir)
    print(f"Created directory for plots: {plots_dir}")


# Checking GPU availability
device= torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Dataset path
path= os.path.join(os.getcwd(), "data")
print(f"Using dataset from: {path}")

# Load the dataset
def load_dataset():
    """Load and prepare the Facebook Hateful Memes dataset."""
    available_files= os.listdir(path)
    print(f"Available files in dataset: {available_files}")
    
    train_path= os.path.join(path, "train.jsonl")
    dev_path= os.path.join(path, "dev.jsonl")
    test_path= os.path.join(path, "test.jsonl")
    
    # Initialize dataframes
    train_df= None
    dev_df= None
    test_df= None
    
    # Load available files
    if os.path.exists(train_path):
        train_df= pd.read_json(train_path, lines=True)
        print(f"Loaded training set: {len(train_df)} samples")
    else:
        print("Warning: train.jsonl not found")
    
    if os.path.exists(dev_path):
        dev_df= pd.read_json(dev_path, lines=True)
        print(f"Loaded development set: {len(dev_df)} samples")
    else:
        print("Warning: dev.jsonl not found")
    
    if os.path.exists(test_path):
        test_df= pd.read_json(test_path, lines=True)
        print(f"Loaded test set: {len(test_df)} samples")
    else:
        print("Warning: test.jsonl not found")
    
    # Handle the case where some files are missing
    if train_df is None and dev_df is None:
        raise ValueError("Neither train.jsonl nor dev.jsonl found. Cannot proceed.")
    
    # Combine datasets for training
    if train_df is not None and dev_df is not None:
        # Use both train and dev for training
        combined_df= pd.concat([train_df, dev_df])
    elif train_df is not None:
        # Only train.jsonl is available
        combined_df= train_df
    else:
        # Only dev.jsonl is available
        # In this case, we'll split dev into train and test
        combined_df= dev_df
    
    print(f"Combined dataset size: {len(combined_df)}")

    # Final split: 80% train, 20% test from combined_df
    combined_train_df, test_df= train_test_split(
        combined_df,
        test_size=0.2,
        random_state=42,
        stratify=combined_df['label'] if 'label' in combined_df.columns else None
    )

    print(f"Final training set: {len(combined_train_df)} samples")
    print(f"Final test set: {len(test_df)} samples")
   
    # Path to the images
    image_dir= os.path.join(path, "img")
    combined_train_df['img_path']= combined_train_df['img'].apply(
        lambda x: os.path.join(image_dir, os.path.basename(x))
    )
    test_df['img_path']= test_df['img'].apply(
        lambda x: os.path.join(image_dir, os.path.basename(x))
    )
    
    return combined_train_df, test_df




# Dataset class
class MemeDataset(Dataset):
    def __init__(self, dataframe, tokenizer, feature_extractor, max_len=128):
        self.dataframe= dataframe
        self.tokenizer= tokenizer
        self.feature_extractor= feature_extractor
        self.max_len= max_len
        self.image_transform= transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        row= self.dataframe.iloc[idx]
        text= row['text']
        img_path= row['img_path']
        label= row['label'] if 'label' in row else -1  # -1 for test set where labels is not available
        
        # Process text
        encoding= self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=True,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        # Process image
        image= Image.open(img_path).convert('RGB')
        
        if self.feature_extractor:
            # ViT feature extractor
            image_features= self.feature_extractor(images=image, return_tensors="pt")
            image_features= {k: v.squeeze(0) for k, v in image_features.items()}
        else:
            # ResNet transform
            image_features= self.image_transform(image)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding['token_type_ids'].flatten(),
            'image': image_features,
            'label': torch.tensor(label, dtype=torch.long)
        }



# Defining the models

# 1. Early Fusion Model (ResNet-50 + BERT)
class EarlyFusionModel(nn.Module):
    def __init__(self, num_classes=2):
        super(EarlyFusionModel, self).__init__()
        # Text encoder (BERT)
        self.bert= BertModel.from_pretrained('bert-base-uncased')
        self.bert_dropout= nn.Dropout(0.1)
        
        # Image encoder (ResNet-50)
        self.resnet= models.resnet50(pretrained=True)
        
        self.resnet= nn.Sequential(*list(self.resnet.children())[:-1])
        
        # Text feature dimension from BERT
        self.text_feature_dim= 768
        # Image feature dimension from ResNet
        self.img_feature_dim= 2048
        
        # Joint transformer for cross-modal fusion
        self.fusion_dim= 512
        
        # Projecting text and image features to the same space
        self.text_projection= nn.Linear(self.text_feature_dim, self.fusion_dim)
        self.img_projection= nn.Linear(self.img_feature_dim, self.fusion_dim)
        
        # Joint fusion transformer
        self.transformer_layer= nn.TransformerEncoderLayer(
            d_model=self.fusion_dim, 
            nhead=8, 
            dim_feedforward=2048,
            dropout=0.1
        )
        self.transformer= nn.TransformerEncoder(self.transformer_layer, num_layers=2)
        
        # Classification head
        self.classifier= nn.Sequential(
            nn.Linear(self.fusion_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, input_ids, attention_mask, token_type_ids, image):
        # Process text with BERT
        text_output= self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        text_features= text_output.pooler_output  
        text_features= self.bert_dropout(text_features)
        
        # Process image with ResNet
        batch_size= image.size(0)
        img_features= self.resnet(image).view(batch_size, -1)  
        
        # Projecting to the same dimension
        text_projected= self.text_projection(text_features)  
        img_projected= self.img_projection(img_features)  
        
        # Stack for transformer input 
        fusion_input= torch.stack([text_projected, img_projected], dim=0)
        
        # Apply transformer
        fusion_output= self.transformer(fusion_input)  
        
        # Reshape and concatenate for classification
        fusion_output= fusion_output.permute(1, 0, 2) 
        fusion_output= fusion_output.reshape(batch_size, -1) 
        
        # Classification
        logits= self.classifier(fusion_output)
        
        return logits

# 2. Late Fusion Model (ViT + RoBERTa)
class LateFusionModel(nn.Module):
    def __init__(self, num_classes=2):
        super(LateFusionModel, self).__init__()
        # Text encoder (RoBERTa)
        self.roberta= RobertaModel.from_pretrained('roberta-base')
        self.text_classifier= nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
        # Image encoder (ViT)
        self.vit= ViTModel.from_pretrained('google/vit-base-patch16-224')
        self.img_classifier= nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
        # Meta-classifier for fusion
        self.meta_classifier= nn.Linear(num_classes * 2, num_classes)
    
    def forward(self, input_ids, attention_mask, token_type_ids, image):
        # Process text with RoBERTa
        text_output= self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features= text_output.pooler_output
        text_logits= self.text_classifier(text_features)
        
        # Process image with ViT
        img_output= self.vit(**image)
        img_features= img_output.pooler_output
        img_logits= self.img_classifier(img_features)
        
        combined_logits= torch.cat([text_logits, img_logits], dim=1)
        final_logits= self.meta_classifier(combined_logits)
        
        return final_logits, text_logits, img_logits

# 3. Cross-Modal Attention Model
class CrossModalAttentionModel(nn.Module):
    def __init__(self, num_classes=2):
        super(CrossModalAttentionModel, self).__init__()
        # Text encoder
        self.bert= BertModel.from_pretrained('bert-base-uncased')
        
        # Image encoder
        self.vit= ViTModel.from_pretrained('google/vit-base-patch16-224')
        
        self.text_dim= 768
        self.img_dim= 768
        self.fusion_dim= 512
        
        # Projection layers
        self.text_projection= nn.Linear(self.text_dim, self.fusion_dim)
        self.img_projection= nn.Linear(self.img_dim, self.fusion_dim)
        
        # Cross-attention layers
        self.text_guided_attention= nn.MultiheadAttention(self.fusion_dim, num_heads=8, dropout=0.1)
        self.img_guided_attention= nn.MultiheadAttention(self.fusion_dim, num_heads=8, dropout=0.1)
        
        # Layer Normalization 
        self.layer_norm1= nn.LayerNorm(self.fusion_dim)
        self.layer_norm2= nn.LayerNorm(self.fusion_dim)
        self.layer_norm3= nn.LayerNorm(self.fusion_dim)
        self.layer_norm4= nn.LayerNorm(self.fusion_dim)
        
        self.ffn= nn.Sequential(
            nn.Linear(self.fusion_dim, self.fusion_dim * 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.fusion_dim * 4, self.fusion_dim)
        )
        
        # Classification head
        self.classifier= nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.fusion_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, input_ids, attention_mask, token_type_ids, image):
        # Process text with BERT
        text_output= self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True
        )
        text_features= text_output.last_hidden_state  
        
        # Process image with ViT
        img_output= self.vit(**image, output_hidden_states=True)
        img_features= img_output.last_hidden_state 
        
        # Projecting features to common space
        text_proj= self.text_projection(text_features) 
        img_proj= self.img_projection(img_features) 
        
        # Prepare for attention (seq_len, batch_size, fusion_dim)
        text_proj= text_proj.permute(1, 0, 2)
        img_proj= img_proj.permute(1, 0, 2)
        
        # Text-guided visual attention
        img_attended, _= self.text_guided_attention(
            query=text_proj,
            key=img_proj,
            value=img_proj
        )
        img_attended= self.layer_norm1(img_attended + text_proj) 
        img_attended= self.layer_norm2(self.ffn(img_attended) + img_attended) 
        
        # Vision-guided textual attention
        text_attended, _= self.img_guided_attention(
            query=img_proj,
            key=text_proj,
            value=text_proj
        )
        text_attended= self.layer_norm3(text_attended + img_proj) 
        text_attended= self.layer_norm4(self.ffn(text_attended) + text_attended) 
        
        # Pool attention outputs
        img_pooled= img_attended.mean(dim=0)  
        text_pooled= text_attended.mean(dim=0) 
        
        # Concatenating pooled features
        fused_features= torch.cat([img_pooled, text_pooled], dim=1)  
        
        # Classification
        logits= self.classifier(fused_features)
        
        return logits

# 4. Dynamic Fusion Model
class DynamicFusionModel(nn.Module):
    def __init__(self, num_classes=2):
        super(DynamicFusionModel, self).__init__()
        # Text encoder
        self.bert= BertModel.from_pretrained('bert-base-uncased')

        # Image encoder
        self.resnet= models.resnet50(pretrained=True)
        self.resnet= nn.Sequential(*list(self.resnet.children())[:-1])
        
        # Feature dimensions
        self.text_dim= 768
        self.img_dim= 2048
        self.fusion_dim= 512
        
        # Projection layers
        self.text_projection= nn.Linear(self.text_dim, self.fusion_dim)
        self.img_projection= nn.Linear(self.img_dim, self.fusion_dim)
        
        # Dynamic fusion weight generator
        self.fusion_weight_generator= nn.Sequential(
            nn.Linear(self.fusion_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
            nn.Softmax(dim=1)
        )
        
        # Classification head
        self.classifier= nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, input_ids, attention_mask, token_type_ids, image):
        # Process text with BERT
        text_output= self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        text_features= text_output.pooler_output 
        
        # Process image with ResNet
        batch_size= image.size(0)
        img_features= self.resnet(image).view(batch_size, -1) 
        
        # Projecting to the same dimension
        text_proj= self.text_projection(text_features) 
        img_proj= self.img_projection(img_features) 
        
        # Concatenating for fusion weight generation
        concat_features= torch.cat([text_proj, img_proj], dim=1)  
        fusion_weights= self.fusion_weight_generator(concat_features)  
        
        # Dynamic weights
        text_weight= fusion_weights[:, 0].unsqueeze(1) 
        img_weight= fusion_weights[:, 1].unsqueeze(1) 
        
        weighted_text= text_proj * text_weight 
        weighted_img= img_proj * img_weight 
        
        # Sum weighted features
        fused_features= weighted_text + weighted_img 
        
        # Classification
        logits= self.classifier(fused_features)
        
        return logits, fusion_weights






# Training 
def train_model(model, train_loader, val_loader, optimizer, scheduler, num_epochs=5, model_name='model'):
    
    best_val_acc= 0.0
    history= {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
    
    criterion= nn.CrossEntropyLoss()
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        model.train()
        running_loss= 0.0
        correct= 0
        total= 0
        
        for batch in train_loader:
            input_ids= batch['input_ids'].to(device)
            attention_mask= batch['attention_mask'].to(device)
            token_type_ids= batch['token_type_ids'].to(device)
            image= batch['image'].to(device) if isinstance(batch['image'], torch.Tensor) else {k: v.to(device) for k, v in batch['image'].items()}
            labels= batch['label'].to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            if isinstance(model, LateFusionModel):
                outputs, _, _= model(input_ids, attention_mask, token_type_ids, image)
            elif isinstance(model, DynamicFusionModel):
                outputs, _= model(input_ids, attention_mask, token_type_ids, image)
            else:
                outputs= model(input_ids, attention_mask, token_type_ids, image)
            
            loss= criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Statistics
            running_loss += loss.item() * input_ids.size(0)
            _, predicted= torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted== labels).sum().item()
        
        epoch_loss= running_loss / total
        epoch_acc= correct / total
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)
        
        print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        
        # Validation phase
        model.eval()
        val_running_loss= 0.0
        val_correct= 0
        val_total= 0
        all_labels= []
        all_preds= []
        all_probs= []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids= batch['input_ids'].to(device)
                attention_mask= batch['attention_mask'].to(device)
                token_type_ids= batch['token_type_ids'].to(device)
                image= batch['image'].to(device) if isinstance(batch['image'], torch.Tensor) else {k: v.to(device) for k, v in batch['image'].items()}
                labels= batch['label'].to(device)
                
                # Forward pass
                if isinstance(model, LateFusionModel):
                    outputs, _, _= model(input_ids, attention_mask, token_type_ids, image)
                elif isinstance(model, DynamicFusionModel):
                    outputs, _= model(input_ids, attention_mask, token_type_ids, image)
                else:
                    outputs= model(input_ids, attention_mask, token_type_ids, image)
                
                loss= criterion(outputs, labels)
                
                # Statistics
                val_running_loss += loss.item() * input_ids.size(0)
                _, predicted= torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted== labels).sum().item()
                
                # Metrics
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                probs= F.softmax(outputs, dim=1)[:, 1].cpu().numpy() 
                all_probs.extend(probs)
        
        val_epoch_loss= val_running_loss / val_total
        val_epoch_acc= val_correct / val_total
        val_epoch_auc= roc_auc_score(all_labels, all_probs)
        
        history['val_loss'].append(val_epoch_loss)
        history['val_acc'].append(val_epoch_acc)
        history['val_auc'].append(val_epoch_auc)
        
        print(f'Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f} AUC: {val_epoch_auc:.4f}')
        
        # Save best model
        if val_epoch_acc > best_val_acc:
            best_val_acc= val_epoch_acc
            torch.save(model.state_dict(), f"{model_name}_best.pth")
            print(f"Saved best model with val accuracy: {best_val_acc:.4f}")
    
    # Save final model
    torch.save(model.state_dict(), f"{model_name}_final.pth")
    return history

# Evaluation function
def evaluate_model(model, test_loader, model_name='model'):
    """Evaluate the model on the test set."""
    model.eval()
    all_labels= []
    all_preds= []
    all_probs= []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids= batch['input_ids'].to(device)
            attention_mask= batch['attention_mask'].to(device)
            token_type_ids= batch['token_type_ids'].to(device)
            image= batch['image'].to(device) if isinstance(batch['image'], torch.Tensor) else {k: v.to(device) for k, v in batch['image'].items()}
            labels= batch['label'].to(device)
            
            # Forward pass
            if isinstance(model, LateFusionModel):
                outputs, text_outputs, img_outputs= model(input_ids, attention_mask, token_type_ids, image)
            elif isinstance(model, DynamicFusionModel):
                outputs, fusion_weights= model(input_ids, attention_mask, token_type_ids, image)
            else:
                outputs= model(input_ids, attention_mask, token_type_ids, image)
            
            _, predicted= torch.max(outputs, 1)
            
            # Metrics
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            probs= F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
    
    # Calculate metrics
    accuracy= accuracy_score(all_labels, all_preds)
    precision= precision_score(all_labels, all_preds)
    recall= recall_score(all_labels, all_preds)
    f1= f1_score(all_labels, all_preds)
    auc= roc_auc_score(all_labels, all_probs)
    conf_matrix= confusion_matrix(all_labels, all_preds)
    
    print(f"Model: {model_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC: {auc:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Hateful', 'Hateful'], 
                yticklabels=['Not Hateful', 'Hateful'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f'{model_name.replace(" ", "_").lower()}_confusion_matrix.png'))
    plt.close()

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'conf_matrix': conf_matrix
    }

# Main
def main():
    # Load and prepare data
    train_df, test_df= load_dataset()
    
    # Split training data into train and validation
    train_df, val_df= train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['label'])
    
    # Print dataset statistics
    print(f"Training set size: {len(train_df)}")
    print(f"Validation set size: {len(val_df)}")
    print(f"Test set size: {len(test_df)}")
    
    # Class distribution
    print("Training class distribution:")
    print(train_df['label'].value_counts())
    
    # Checking for existing model files
    model_files= [
        'early_fusion_best.pth', 
        'late_fusion_best.pth', 
        'cross_modal_best.pth', 
        'dynamic_fusion_best.pth'
    ]
    
    models_exist= all(os.path.exists(model_file) for model_file in model_files)
    
    # Asking user whether to retrain models or use existing ones
    if models_exist:
        user_input= input("Found existing model files. Do you want to retrain models? (yes/no): ")
        retrain_models= user_input.lower() in ['yes', 'y']
    else:
        print("No existing model files found. Will train models.")
        retrain_models= True
    
    # Initializing tokenizers and feature extractors
    bert_tokenizer= BertTokenizer.from_pretrained('bert-base-uncased')
    roberta_tokenizer= RobertaTokenizer.from_pretrained('roberta-base')
    vit_feature_extractor= ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224')
    
    # Creating datasets
    # For Early Fusion Model
    early_fusion_train_dataset= MemeDataset(train_df, bert_tokenizer, None)
    early_fusion_val_dataset= MemeDataset(val_df, bert_tokenizer, None)
    early_fusion_test_dataset= MemeDataset(test_df, bert_tokenizer, None)
    
    # For Late Fusion Model
    late_fusion_train_dataset= MemeDataset(train_df, roberta_tokenizer, vit_feature_extractor)
    late_fusion_val_dataset= MemeDataset(val_df, roberta_tokenizer, vit_feature_extractor)
    late_fusion_test_dataset= MemeDataset(test_df, roberta_tokenizer, vit_feature_extractor)
    
    # For Cross-Modal Attention Model
    cross_modal_train_dataset= MemeDataset(train_df, bert_tokenizer, vit_feature_extractor)
    cross_modal_val_dataset= MemeDataset(val_df, bert_tokenizer, vit_feature_extractor)
    cross_modal_test_dataset= MemeDataset(test_df, bert_tokenizer, vit_feature_extractor)
    
    # For Dynamic Fusion Model
    dynamic_fusion_train_dataset= MemeDataset(train_df, bert_tokenizer, None)
    dynamic_fusion_val_dataset= MemeDataset(val_df, bert_tokenizer, None)
    dynamic_fusion_test_dataset= MemeDataset(test_df, bert_tokenizer, None)
    
    # Creating data loaders
    batch_size= 16
    
    # Early Fusion
    early_fusion_train_loader= DataLoader(
        early_fusion_train_dataset, 
        batch_size=batch_size, 
        shuffle=True
    )
    early_fusion_val_loader= DataLoader(
        early_fusion_val_dataset, 
        batch_size=batch_size
    )
    early_fusion_test_loader= DataLoader(
        early_fusion_test_dataset, 
        batch_size=batch_size
    )
    
    # Late Fusion
    late_fusion_train_loader= DataLoader(
        late_fusion_train_dataset, 
        batch_size=batch_size, 
        shuffle=True
    )
    late_fusion_val_loader= DataLoader(
        late_fusion_val_dataset, 
        batch_size=batch_size
    )
    late_fusion_test_loader= DataLoader(
        late_fusion_test_dataset, 
        batch_size=batch_size
    )
    
    # Cross-Modal Attention
    cross_modal_train_loader= DataLoader(
        cross_modal_train_dataset, 
        batch_size=batch_size, 
        shuffle=True
    )
    cross_modal_val_loader= DataLoader(
        cross_modal_val_dataset, 
        batch_size=batch_size
    )
    cross_modal_test_loader= DataLoader(
        cross_modal_test_dataset, 
        batch_size=batch_size
    )
    
    # Dynamic Fusion
    dynamic_fusion_train_loader= DataLoader(
        dynamic_fusion_train_dataset, 
        batch_size=batch_size, 
        shuffle=True
    )
    dynamic_fusion_val_loader= DataLoader(
        dynamic_fusion_val_dataset, 
        batch_size=batch_size
    )
    dynamic_fusion_test_loader= DataLoader(
        dynamic_fusion_test_dataset, 
        batch_size=batch_size
    )
    
    # Initializing models
    print("Initializing models...")
    
    # Early Fusion Model
    early_fusion_model= EarlyFusionModel().to(device)
    
    # Late Fusion Model
    late_fusion_model= LateFusionModel().to(device)
    
    # Cross-Modal Attention Model
    cross_modal_model= CrossModalAttentionModel().to(device)
    
    # Dynamic Fusion Model
    dynamic_fusion_model= DynamicFusionModel().to(device)
    
    # Training parameters
    num_epochs= 5
    warmup_steps= 0
    
    early_fusion_history= None
    late_fusion_history= None
    cross_modal_history= None
    dynamic_fusion_history= None
    
    if retrain_models:
        # Training Early Fusion Model
        print("\n==== Training Early Fusion Model====")
        early_fusion_optimizer= AdamW(early_fusion_model.parameters(), lr=2e-5)
        early_fusion_total_steps= len(early_fusion_train_loader) * num_epochs
        early_fusion_scheduler= get_linear_schedule_with_warmup(
            early_fusion_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=early_fusion_total_steps
        )
        
        early_fusion_history= train_model(
            early_fusion_model,
            early_fusion_train_loader,
            early_fusion_val_loader,
            early_fusion_optimizer,
            early_fusion_scheduler,
            num_epochs=num_epochs,
            model_name='early_fusion'
        )
        
        # Training Late Fusion Model
        print("\n==== Training Late Fusion Model====")
        late_fusion_optimizer= AdamW(late_fusion_model.parameters(), lr=2e-5)
        late_fusion_total_steps= len(late_fusion_train_loader) * num_epochs
        late_fusion_scheduler= get_linear_schedule_with_warmup(
            late_fusion_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=late_fusion_total_steps
        )
        
        late_fusion_history= train_model(
            late_fusion_model,
            late_fusion_train_loader,
            late_fusion_val_loader,
            late_fusion_optimizer,
            late_fusion_scheduler,
            num_epochs=num_epochs,
            model_name='late_fusion'
        )
        
        # Training Cross-Modal Attention Model
        print("\n==== Training Cross-Modal Attention Model====")
        cross_modal_optimizer= AdamW(cross_modal_model.parameters(), lr=2e-5)
        cross_modal_total_steps= len(cross_modal_train_loader) * num_epochs
        cross_modal_scheduler= get_linear_schedule_with_warmup(
            cross_modal_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=cross_modal_total_steps
        )
        
        cross_modal_history= train_model(
            cross_modal_model,
            cross_modal_train_loader,
            cross_modal_val_loader,
            cross_modal_optimizer,
            cross_modal_scheduler,
            num_epochs=num_epochs,
            model_name='cross_modal'
        )
        
        # Training Dynamic Fusion Model
        print("\n==== Training Dynamic Fusion Model====")
        dynamic_fusion_optimizer= AdamW(dynamic_fusion_model.parameters(), lr=2e-5)
        dynamic_fusion_total_steps= len(dynamic_fusion_train_loader) * num_epochs
        dynamic_fusion_scheduler= get_linear_schedule_with_warmup(
            dynamic_fusion_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=dynamic_fusion_total_steps
        )
        
        dynamic_fusion_history= train_model(
            dynamic_fusion_model,
            dynamic_fusion_train_loader,
            dynamic_fusion_val_loader,
            dynamic_fusion_optimizer,
            dynamic_fusion_scheduler,
            num_epochs=num_epochs,
            model_name='dynamic_fusion'
        )
    else:
        print("\n==== Loading existing models====")
        # Loading existing models
        early_fusion_model.load_state_dict(torch.load('early_fusion_best.pth'))
        late_fusion_model.load_state_dict(torch.load('late_fusion_best.pth'))
        cross_modal_model.load_state_dict(torch.load('cross_modal_best.pth'))
        dynamic_fusion_model.load_state_dict(torch.load('dynamic_fusion_best.pth'))
    
    # Evaluating all models on test set
    print("\n==== Evaluating Models on Test Set====")
    
    # Load best models 
    if retrain_models:
        early_fusion_model.load_state_dict(torch.load('early_fusion_best.pth'))
        late_fusion_model.load_state_dict(torch.load('late_fusion_best.pth'))
        cross_modal_model.load_state_dict(torch.load('cross_modal_best.pth'))
        dynamic_fusion_model.load_state_dict(torch.load('dynamic_fusion_best.pth'))
    
    # Evaluate
    early_fusion_metrics= evaluate_model(early_fusion_model, early_fusion_test_loader, model_name='Early Fusion')
    late_fusion_metrics= evaluate_model(late_fusion_model, late_fusion_test_loader, model_name='Late Fusion')
    cross_modal_metrics= evaluate_model(cross_modal_model, cross_modal_test_loader, model_name='Cross-Modal Attention')
    dynamic_fusion_metrics= evaluate_model(dynamic_fusion_model, dynamic_fusion_test_loader, model_name='Dynamic Fusion')
    
    # Comparing models
    print("\n==== Model Comparison====")
    models= ['Early Fusion', 'Late Fusion', 'Cross-Modal Attention', 'Dynamic Fusion']
    metrics= [early_fusion_metrics, late_fusion_metrics, cross_modal_metrics, dynamic_fusion_metrics]
    
    comparison_df= pd.DataFrame({
        'Model': models,
        'Accuracy': [m['accuracy'] for m in metrics],
        'Precision': [m['precision'] for m in metrics],
        'Recall': [m['recall'] for m in metrics],
        'F1 Score': [m['f1'] for m in metrics],
        'ROC AUC': [m['auc'] for m in metrics]
    })
    
    print(comparison_df)
    
    # Save comparison results
    comparison_df.to_csv(os.path.join(plots_dir, 'model_comparison.csv'), index=False)
    
    # Plot training history if models were retrained
    if retrain_models and all(h is not None for h in [early_fusion_history, late_fusion_history, cross_modal_history, dynamic_fusion_history]):
        def plot_training_history(histories, models):
            plt.figure(figsize=(15, 10))
            
            # Plot training accuracy
            plt.subplot(2, 2, 1)
            for hist, model in zip(histories, models):
                plt.plot(hist['train_acc'], label=f'{model} Train')
            plt.title('Training Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            
            # Plot validation accuracy
            plt.subplot(2, 2, 2)
            for hist, model in zip(histories, models):
                plt.plot(hist['val_acc'], label=f'{model} Val')
            plt.title('Validation Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            
            # Plot training loss
            plt.subplot(2, 2, 3)
            for hist, model in zip(histories, models):
                plt.plot(hist['train_loss'], label=f'{model} Train')
            plt.title('Training Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            # Plot validation loss
            plt.subplot(2, 2, 4)
            for hist, model in zip(histories, models):
                plt.plot(hist['val_loss'], label=f'{model} Val')
            plt.title('Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, 'training_history.png'))
            plt.close()
        
        # Plot training history
        histories= [early_fusion_history, late_fusion_history, cross_modal_history, dynamic_fusion_history]
        plot_training_history(histories, models)
    
    # Plot ROC curves
    def plot_roc_curves(models_list, test_loaders, model_names):
        plt.figure(figsize=(10, 8))
        
        for model, loader, name in zip(models_list, test_loaders, model_names):
            model.eval()
            all_labels= []
            all_probs= []
            
            with torch.no_grad():
                for batch in loader:
                    input_ids= batch['input_ids'].to(device)
                    attention_mask= batch['attention_mask'].to(device)
                    token_type_ids= batch['token_type_ids'].to(device)
                    image= batch['image'].to(device) if isinstance(batch['image'], torch.Tensor) else {k: v.to(device) for k, v in batch['image'].items()}
                    labels= batch['label'].to(device)
                    
                    # Forward pass
                    if isinstance(model, LateFusionModel):
                        outputs, _, _= model(input_ids, attention_mask, token_type_ids, image)
                    elif isinstance(model, DynamicFusionModel):
                        outputs, _= model(input_ids, attention_mask, token_type_ids, image)
                    else:
                        outputs= model(input_ids, attention_mask, token_type_ids, image)
                    
                    # Probabilities
                    probs= F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                    
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs)
            
            # Calculate ROC curve
            fpr, tpr, _= roc_curve(all_labels, all_probs)
            roc_auc= auc(fpr, tpr)
            
            # Plot ROC curve
            plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC= {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, 'roc_curves.png'))
        plt.close()
    
    # Plot ROC curves
    models_list= [early_fusion_model, late_fusion_model, cross_modal_model, dynamic_fusion_model]
    test_loaders= [early_fusion_test_loader, late_fusion_test_loader, cross_modal_test_loader, dynamic_fusion_test_loader]
    
    plot_roc_curves(models_list, test_loaders, models)
    
    # Visualize attention weights in Dynamic Fusion Model
    def visualize_fusion_weights():
        dynamic_fusion_model.eval()
        
        # batch from test set
        batch= next(iter(dynamic_fusion_test_loader))
        input_ids= batch['input_ids'].to(device)
        attention_mask= batch['attention_mask'].to(device)
        token_type_ids= batch['token_type_ids'].to(device)
        image= batch['image'].to(device)
        labels= batch['label'].to(device)
        
        # Model predictions and weights
        with torch.no_grad():
            outputs, fusion_weights= dynamic_fusion_model(input_ids, attention_mask, token_type_ids, image)
            _, preds= torch.max(outputs, 1)
     
        fusion_weights= fusion_weights.cpu().numpy()
        preds= preds.cpu().numpy()
        labels= labels.cpu().numpy()
        
    
        texts= [bert_tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids.cpu().numpy()]
        
        # Plotting sample images with fusion weights
        plt.figure(figsize=(15, 10))
        num_samples= min(5, len(fusion_weights))
        
        for i in range(num_samples):
            plt.subplot(num_samples, 2, i*2+1)
            
            # Image
            img= batch['image'][i].cpu().numpy().transpose(1, 2, 0)
            img= img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img= np.clip(img, 0, 1)
            plt.imshow(img)
            plt.title(f"Text: {texts[i]}")
            plt.axis('off')
            
            # Displaying the fusion weights
            plt.subplot(num_samples, 2, i*2+2)
            labels_pie= ['Text Weight', 'Image Weight']
            plt.pie(fusion_weights[i], labels=labels_pie, autopct='%1.1f%%')
            plt.title(f"Prediction: {'Hateful' if preds[i]== 1 else 'Not Hateful'} (True: {'Hateful' if labels[i]== 1 else 'Not Hateful'})")
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'fusion_weights.png'))
        plt.close()
    
    # Visualize fusion weights
    visualize_fusion_weights()

    
    # Visualize examples with wrong predictions
    def visualize_wrong_predictions():
        # Using the best model for visualization
        best_model_index= comparison_df['F1 Score'].argmax()
        best_model= models_list[best_model_index]
        best_model_name= models[best_model_index]
        best_loader= test_loaders[best_model_index]
        
        best_model.eval()
        wrong_predictions= []
        
        with torch.no_grad():
            for batch in best_loader:
                input_ids= batch['input_ids'].to(device)
                attention_mask= batch['attention_mask'].to(device)
                token_type_ids= batch['token_type_ids'].to(device)
                image= batch['image'].to(device) if isinstance(batch['image'], torch.Tensor) else {k: v.to(device) for k, v in batch['image'].items()}
                labels= batch['label'].to(device)
                
                # Forward pass
                if isinstance(best_model, LateFusionModel):
                    outputs, _, _= best_model(input_ids, attention_mask, token_type_ids, image)
                elif isinstance(best_model, DynamicFusionModel):
                    outputs, _= best_model(input_ids, attention_mask, token_type_ids, image)
                else:
                    outputs= best_model(input_ids, attention_mask, token_type_ids, image)
                
                # Get predictions
                _, preds= torch.max(outputs, 1)
                
                # Find wrong predictions
                wrong_mask= preds != labels
                if wrong_mask.sum() > 0:
                    for i in range(len(wrong_mask)):
                        if wrong_mask[i]:
                            # For simplicity, just get the indices for now
                            wrong_predictions.append({
                                'input_ids': input_ids[i],
                                'image': batch['image'][i] if isinstance(batch['image'], torch.Tensor) else {k: v[i] for k, v in batch['image'].items()},
                                'true_label': labels[i].item(),
                                'pred_label': preds[i].item()
                            })
                            
                    # Limit to 10 examples
                    if len(wrong_predictions) >= 10:
                        break
        
        # Visualize wrong predictions
        plt.figure(figsize=(15, 20))
        
        for i, wrong in enumerate(wrong_predictions[:10]):
            plt.subplot(5, 2, i+1)
            
            # Displaying the image
            if isinstance(wrong['image'], torch.Tensor):
                img= wrong['image'].cpu().numpy().transpose(1, 2, 0)
                img= img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                img= np.clip(img, 0, 1)
                plt.imshow(img)
            
            # Decode text
            text= bert_tokenizer.decode(wrong['input_ids'], skip_special_tokens=True)
            
            # Add title
            plt.title(f"Text: {text}\nTrue: {'Hateful' if wrong['true_label']== 1 else 'Not Hateful'}, Pred: {'Hateful' if wrong['pred_label']== 1 else 'Not Hateful'}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.suptitle(f"Wrong Predictions by {best_model_name}", fontsize=16)
        plt.subplots_adjust(top=0.95)
        plt.savefig(os.path.join(plots_dir, 'wrong_predictions.png'))
        plt.close()
    
    # Visualize wrong predictions
    visualize_wrong_predictions()
    
    print("\n==== Project Complete====")
    print(f"Best performing model: {models[comparison_df['F1 Score'].argmax()]} with F1 Score of {comparison_df['F1 Score'].max():.4f}")
    print(f"All plots and results have been saved to: {plots_dir}")
    
    return comparison_df
    
if __name__== "__main__":
    main()