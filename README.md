# Multimodal Meme Classification

Detecting harmful or offensive content in memes using **multimodal deep learning**, combining textual and visual information.

---

## 🔍 Project Overview

Memes are a powerful medium for communication, often combining humor, satire, and social commentary. However, their **multimodal nature** challenges traditional NLP or computer vision models. Harmful memes can propagate hate speech and social polarization if not detected effectively.  

This project develops **deep learning models that fuse language and vision**, enabling automated and interpretable detection of harmful content in memes.

---

## 🎯 Problem Statement

Existing approaches often treat text and images separately, missing **cross-modal relationships** that give rise to harmful intent. This project focuses on:  
- Leveraging both textual and visual features to detect offensive content.  
- Exploring fusion strategies for multimodal learning.  
- Building interpretable models to understand which features contribute to classification.

---

## 📚 Dataset

**Facebook Hateful Memes Dataset** (Kaggle)  

- **Size:** 10,000 memes  
- **Data Split:** Training (5,760), Validation (1,440), Test (1,800)  
- **Annotations:** Binary label (Hateful: 1, Non-Hateful: 0)  
- **Features:** Meme image + Text caption  
- **Class Imbalance:** ~63% non-hateful, 37% hateful  

[Dataset Link](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset/)

---

## 🛠 Methodology

### 1. Text-Only Baselines
- **TF-IDF + Logistic Regression**: Convert captions to numerical features using TF-IDF and classify with logistic regression.  
- **BERT**: Transformer-based embeddings capture contextual information from text.  
- **Sentence-Transformer**: Generates meaningful sentence embeddings used for classification.  

### 2. Multimodal Models
Four fusion strategies combining **text and image features**:

| Fusion Type | Description |
|-------------|-------------|
| **Early Fusion** | ResNet-50 for images + BERT for text; fused early via transformer layers. |
| **Late Fusion** | Separate encoders (ViT for images, RoBERTa for text) + meta-classifier integration of logits. |
| **Cross-Modal Attention** | Bidirectional attention allowing text to attend to images and vice versa. |
| **Dynamic Fusion** | Adaptive weights assign importance to text vs. image per meme. |

### 3. Training & Evaluation
- Optimizer: **AdamW**, Learning Rate: 2e-5  
- Epochs: 5  
- Metrics: **Accuracy, Precision, Recall, F1 Score, ROC-AUC**  

---

## 📈 Results

| Model | Test Accuracy | F1 Score | ROC-AUC |
|-------|---------------|----------|---------|
| TF-IDF + Logistic Regression | 0.59 | 0.54 | - |
| BERT (Text-only) | 0.54 | 0.51 | - |
| Early Fusion | 0.7161 | 0.5856 | 0.7550 |
| Late Fusion | 0.7217 | 0.5989 | 0.7481 |
| Cross-Modal Attention | 0.7122 | 0.6362 | 0.7675 |
| Dynamic Fusion | 0.7156 | 0.5404 | 0.7451 |

**Insights:**  
- **Cross-Modal Attention** achieved the highest **F1-score** and ROC-AUC, effectively capturing subtle text-image interactions (e.g., sarcasm).  
- Text-only baselines (TF-IDF, BERT) underperformed compared to multimodal models, highlighting the importance of **fusion techniques**.

---

## 💡 Challenges
- Class imbalance (37% hateful memes).  
- Subtle multimodal cues (sarcasm, humor, cultural references).  
- Computational constraints for large datasets on GPU.  

**Solutions:** Weighted loss, attention mechanisms, optimized batch sizes.

---

## 🔧 Tools & Libraries
- **Deep Learning:** PyTorch, Transformers, Vision Transformers (ViT), ResNet-50, BERT, RoBERTa  
- **Data Processing:** NumPy, Pandas, OpenCV  
- **Evaluation:** scikit-learn, matplotlib, seaborn  

---

## 🚀 Future Work
- Improve generalization to new memes via **data augmentation**.  
- Experiment with larger multimodal transformer models (**ViLT, VisualBERT**).  
- Integrate explainable AI to **highlight text and image regions contributing to harmful classification**.

---


