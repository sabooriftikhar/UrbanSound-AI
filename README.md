# 🔊 UrbanSound AI

### Environmental Sound Classification using CNN, LSTM & CNN-LSTM

UrbanSound AI is a deep learning project that classifies environmental sounds into 10 categories using three different neural network architectures.

The project uses the **UrbanSound8K dataset** to train, evaluate, and compare CNN, LSTM, and CNN-LSTM models.

## 🚀 Features

- Upload WAV audio files for sound classification.
- Predict environmental sounds using three trained models.
- Compare model predictions and confidence scores.
- Visualize class probability distributions.
- View model performance and accuracy comparison.
- Interactive Streamlit web application.

## 🧠 Deep Learning Models

| Model | Input Features | Architecture |
|---|---|---|
| CNN | Mel Spectrograms | Convolutional Neural Network |
| LSTM | MFCC | Long Short-Term Memory |
| CNN-LSTM | MFCC | CNN + LSTM |

## 📊 Dataset

**UrbanSound8K**

- 8,732 audio recordings
- 10 environmental sound classes
- 10 predefined folds

Dataset classes:

1. Air Conditioner
2. Car Horn
3. Children Playing
4. Dog Bark
5. Drilling
6. Engine Idling
7. Gun Shot
8. Jackhammer
9. Siren
10. Street Music

Dataset: [UrbanSound8K on Kaggle](https://www.kaggle.com/datasets/chrisfilo/urbansound8k)

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Streamlit
- Matplotlib

## 📁 Project Structure

```text
UrbanSound-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── urbansound_cnn.keras
│   ├── urbansound_lstm.keras
│   └── urbansound_cnn_lstm.keras
│
├── config/
│   └── preprocessing_config.json
│
└── results/
    └── model_comparison.csv
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/UrbanSound-AI.git
cd UrbanSound-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Model Evaluation

The project evaluates all three models using a held-out test set from Fold 10 of UrbanSound8K.

Performance metrics include:

- Test Accuracy
- Test Loss
- Classification Report
- Confusion Matrix

Actual evaluation results are documented in the model comparison file.

## 🌐 Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select the UrbanSound-AI repository.
5. Set the main file path to `app.py`.
6. Deploy the application.

## 🎯 Project Objective

The primary objective is to investigate and compare convolutional and recurrent deep learning architectures for environmental sound classification and provide an interactive application for real-world audio prediction demonstrations.

## 👨‍💻 Contributors

Developed as an academic deep learning project.

## 📄 License

This project is intended for educational and research purposes.
