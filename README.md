# Multimodal Emotion Recognition

A machine learning project that explores emotion recognition 
across three different modalities: **text, facial images, and 
speech audio**.

The system classifies inputs into three emotion categories:

- Happy
- Sad
- Angry

It combines Natural Language Processing, Computer Vision, and 
Audio Signal Processing through BERT, VGG19 transfer learning, 
and Chroma-CQT audio features.

## Project Overview

This project was developed for the Advanced Human–Computer 
Interaction course. It investigates how emotion-aware systems 
can interpret emotional cues from multiple types of human 
input.

The project contains three independent classification 
pipelines:

| Modality | Approach | Dataset |
|---|---|---|
| Text | Fine-tuned BERT | Hugging Face Emotion Dataset |
| Image | VGG19 Transfer Learning | FER2013 |
| Audio | CNN with Chroma-CQT Features | RAVDESS |

Each model was trained to recognize the same three emotion 
classes, allowing their results and limitations to be compared 
across modalities.

## Text Emotion Classification

The text classification pipeline uses the pretrained 
`bert-base-uncased` model and fine-tunes it for three-class 
emotion recognition.

### Processing Pipeline

1. Load and filter the emotion dataset.
2. Retain the happy, sad, and angry classes.
3. Encode class labels.
4. Split the dataset into training, validation, and test sets.
5. Tokenize sentences using the BERT tokenizer.
6. Fine-tune BERT using PyTorch.
7. Evaluate using accuracy, weighted F1-score, a classification 
report, and a confusion matrix.
8. Predict emotions from custom text input.

### Configuration

- Dataset samples: 12,187
- Training split: 70%
- Validation split: 15%
- Test split: 15%
- Batch size: 8
- Epochs: 3
- Optimizer: AdamW
- Learning rate: `2e-5`
- Maximum sequence length: 128

### Results

- Test accuracy: **98.36%**
- Weighted F1-score: **98.36%**

The BERT model achieved strong and consistent performance 
across all three emotion classes.

## Facial Emotion Classification

The image classification pipeline uses transfer learning with 
VGG19 pretrained on ImageNet.

The original FER2013 dataset contains grayscale 
facial-expression images across seven emotion classes. This 
project filters the dataset to use only angry, happy, and sad 
expressions.

### Processing Pipeline

1. Load FER2013 images from class directories.
2. Filter the dataset to the three target classes.
3. Resize images to `224 × 224`.
4. Preprocess images for VGG19.
5. use the pretrained VGG19 convolutional base.
6. Add custom classification layers.
7. Train and evaluate the model.
8. Generate classification metrics and a confusion matrix.
9. Predict the emotion shown in a new facial image.

### Configuration

- Target images: 16,040
- Training and validation split: 80% / 20%
- Batch size: 16
- Architecture: VGG19 transfer learning
- Pretrained weights: ImageNet
- Trainable model parameters: approximately 20 million

### Results

The image model achieved approximately **62–64% validation 
accuracy** in the documented experiment.

The model performed best on happy facial expressions but 
experienced difficulty distinguishing angry and sad expressions 
because of overlapping visual characteristics.

## Speech Emotion Classification

The audio classification pipeline processes speech recordings 
and extracts Chroma-CQT features before classification with a 
convolutional neural network.

### Processing Pipeline

1. Locate and load WAV audio recordings.
2. Filter recordings to happy, sad, and angry classes.
3. Load and normalize the audio signals.
4. Extract Chroma-CQT representations.
5. Convert extracted features into fixed-size chromograms.
6. Divide the data into training, validation, and test sets.
7. Train a CNN on the extracted audio features.
8. Evaluate using accuracy, a classification report, and a 
confusion matrix.
9. Predict emotions from new audio recordings.

### Configuration

- Dataset: RAVDESS
- Total dataset recordings: 1,440 WAV files
- Selected recordings: 576
- Selected classes: 192 samples per emotion
- Epochs: 30
- Batch size: 16
- Trainable parameters: 27,651

### Results

- Test accuracy: **50.82%**

The audio model demonstrated that Chroma-CQT features contain 
useful emotional information, although the model struggled to 
separate similar vocal patterns reliably.

## Repository Structure

```text
Multimodal-Emotion-Recognition/
├── multimodal_emotion_classification.ipynb
├── dataset_preparation.ipynb
├── Project_Report.pdf
├── requirements.txt
├── .gitignore
└── README.md
```

### File Descriptions

- `multimodal_emotion_classification.ipynb`  
  Contains the complete text, image, and audio 
emotion-classification workflows.

- `dataset_preparation.ipynb`  
  Downloads, filters, organizes, and prepares the datasets used 
by the models.

- `Project_Report.pdf`  
  Provides detailed explanations, experiments, evaluation 
results, visualizations, and limitations.

- `requirements.txt`  
  Lists the Python packages required to run the notebooks.

## Technologies Used

- Python
- Jupyter Notebook
- Google Colab
- PyTorch
- TensorFlow and Keras
- Hugging Face Transformers
- BERT
- VGG19
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Installation

Clone the repository:

```bash
git clone 
git@github.com:Ranwael/Multimodal-Emotion-Recognition.git
cd Multimodal-Emotion-Recognition
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks and update the dataset paths according to 
your environment.

## Dataset Setup

The raw datasets are not included in this repository because of 
their size.

The preparation notebook provides the required setup and 
filtering steps. The datasets used are:

- Hugging Face Emotion Dataset
- FER2013 Facial Expression Dataset
- RAVDESS Emotional Speech Dataset

After downloading them, organize the generated files under a 
local `datasets/` directory. This directory is excluded from 
Git tracking.

## Trained Models

Trained model files are not stored in the repository because of 
their size.

When the notebooks are executed, models may be saved inside:

```text
saved_models/
```

This directory is also excluded through `.gitignore`.

## Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification reports
- Confusion matrices
- Training and validation curves
- Predictions on custom samples

## Key Findings

The text-based BERT model produced the strongest results 
because it could interpret contextual meaning within complete 
sentences.

The image model achieved moderate performance and showed 
difficulty distinguishing visually similar emotional 
expressions.

The audio model demonstrated the challenges of recognizing 
emotions from speech using a relatively simple feature 
representation and CNN architecture.

These results highlight that model performance varies 
significantly depending on the modality, dataset quality, 
feature representation, and architecture.

## Limitations

- The datasets were filtered to only three emotion classes.
- The class distributions were not perfectly balanced.
- Facial expressions may share similar visual characteristics.
- Vocal emotion patterns may overlap across speakers and 
classes.
- Training deep-learning models requires considerable 
computational resources.
- The models were developed independently rather than combined 
through multimodal fusion.

## Future Improvements

- Combine the three classifiers through multimodal fusion.
- Evaluate more modern image architectures such as EfficientNet 
or Vision Transformers.
- Use advanced speech representations such as MFCC 
combinations, wav2vec 2.0, or spectrogram-based transfer 
learning.
- Apply data augmentation and class weighting.
- Support additional emotion categories.
- Deploy the models through an interactive web or mobile 
interface.
- Evaluate performance on real-world multimodal inputs.

## Academic Context

This project was developed as part of the **Advanced 
Human–Computer Interaction** course.

It demonstrates practical experience in:

- Natural Language Processing
- Computer Vision
- Audio Signal Processing
- Deep Learning
- Transfer Learning
- Dataset Preparation
- Model Evaluation
- Emotion-Aware Interaction

## License

This repository is intended for educational and portfolio 
purposes.
