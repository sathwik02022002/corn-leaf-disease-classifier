# Corn and Potato Leaf Disease Classification Using Transfer Learning

**Final Year B.Tech Project — SASTRA Deemed University (2023)**

End-to-end deep learning system for classifying corn and potato leaf diseases using CNN transfer learning. Five architectures were trained, benchmarked, and deployed as an interactive web application.

## Results

| Model | Validation Accuracy |
|---|---|
| DenseNet121 | **97.79%** |
| InceptionV3 | 97.18% |
| EfficientNetB0 | 97.10% |
| Proposed Multi-Input Model | 96.16% |
| ResNet152 | 95.31% |

**Best model: DenseNet121** — precision, recall, and F1 scores all at or above 0.97 across all 4 corn leaf disease classes.

## Disease Classes

**Corn Leaf (4 classes)**
- Blight (Northern Leaf Blight)
- Common Rust
- Gray Leaf Spot
- Healthy

**Potato Leaf (3 classes)**
- Early Blight
- Late Blight
- Healthy

## Dataset

- Corn leaf: 4,185 images across 4 classes (PlantVillage dataset)
- Potato leaf: 2,152 images across 3 classes (PlantVillage dataset)
- Class imbalance handled using **RandomOverSampler** (minority class upsampled to match majority)
- Data augmentation using **ImageDataGenerator**: horizontal flip, rotation, zoom, shear

## Architecture

All models use **transfer learning** with ImageNet pretrained weights (frozen convolutional base). A custom classifier head is added on top:

```
Pretrained Base (frozen) → Flatten / GlobalAveragePooling → Dense layers → Dropout(0.2) → Softmax(4)
```

The **Proposed Multi-Input Model** combines EfficientNetB0 and DenseNet121 in a dual-branch architecture whose outputs are concatenated before the final classifier.

## Tech Stack

- Python 3.9
- TensorFlow 2.x / Keras
- scikit-learn (train/test split, classification report)
- imbalanced-learn (RandomOverSampler)
- Django (corn leaf web app GUI)
- Streamlit (potato leaf web app GUI)
- Matplotlib / Seaborn (visualisation)

## Project Structure

```
corn-leaf-disease-classifier/
├── corn_leaf_classifier.ipynb   # Main training notebook
├── app/
│   ├── app.py                   # Django web app for corn leaf
│   └── streamlit_app.py         # Streamlit app for potato leaf
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/sathwik02022002/corn-leaf-disease-classifier
cd corn-leaf-disease-classifier
pip install -r requirements.txt
jupyter notebook corn_leaf_classifier.ipynb
```

## Web App

**Corn Leaf (Django)**
```bash
cd app
python manage.py runserver
```

**Potato Leaf (Streamlit)**
```bash
streamlit run app/streamlit_app.py
```

## Individual Contribution

This project was a team of 3. My specific contributions:
- Data collection and preprocessing (RandomOverSampler, ImageDataGenerator)
- Trained DenseNet121 and EfficientNetB0 for corn leaf classification
- Trained ResNet152 and InceptionV3 for potato leaf classification
- Model evaluation with classification reports, accuracy/loss plots

## Reference

Based on: *End-To-End Deep Learning Model for Corn Leaf Disease Classification* — Hassan Amin et al., IEEE Access 2022 (SCOPUS indexed, Impact Factor 3.476)
