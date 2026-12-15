import io
import json
import os

import librosa
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="UrbanSound AI",
    page_icon="🔊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CNN_PATH = os.path.join(BASE_DIR, "models", "urbansound_cnn.keras")
LSTM_PATH = os.path.join(BASE_DIR, "models", "urbansound_lstm.keras")
CNN_LSTM_PATH = os.path.join(BASE_DIR, "models", "urbansound_cnn_lstm.keras")

CONFIG_PATH = os.path.join(
    BASE_DIR, "config", "preprocessing_config.json"
)

RESULTS_PATH = os.path.join(
    BASE_DIR, "results", "model_comparison.csv"
)

# --------------------------------------------------
# LOAD CONFIGURATION AND MODELS
# --------------------------------------------------

@st.cache_data
def load_config():
    with open(CONFIG_PATH, "r") as file:
        return json.load(file)


@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(CNN_PATH)
    lstm = tf.keras.models.load_model(LSTM_PATH)
    cnn_lstm = tf.keras.models.load_model(CNN_LSTM_PATH)

    return cnn, lstm, cnn_lstm


# --------------------------------------------------
# AUDIO PREPROCESSING
# --------------------------------------------------

def preprocess_audio(audio_bytes, config):
    sample_rate = config["sample_rate"]
    duration = config["duration"]
    samples_per_track = config["samples_per_track"]

    audio, _ = librosa.load(
        io.BytesIO(audio_bytes),
        sr=sample_rate,
        duration=duration
    )

    if len(audio) < samples_per_track:
        audio = np.pad(
            audio,
            (0, samples_per_track - len(audio))
        )
    else:
        audio = audio[:samples_per_track]

    # Mel Spectrogram for CNN
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=config["n_mels"]
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    mel = mel_db[np.newaxis, ..., np.newaxis]

    mel_mean = config["mel_mean"]
    mel_std = config["mel_std"]

    mel = (mel - mel_mean) / (mel_std + 1e-8)

    # MFCC for LSTM and CNN-LSTM
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=config["n_mfcc"]
    )

    mfcc = mfcc.T[np.newaxis, ...]

    mfcc_mean = np.array(
        config["mfcc_mean"]
    ).reshape(1, 1, -1)

    mfcc_std = np.array(
        config["mfcc_std"]
    ).reshape(1, 1, -1)

    mfcc = (mfcc - mfcc_mean) / (mfcc_std + 1e-8)

    return mel.astype(np.float32), mfcc.astype(np.float32)


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

def get_prediction(model, features, class_names):
    probabilities = model.predict(features, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))

    return {
        "class": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": probabilities
    }


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

st.title("🔊 UrbanSound AI")
st.markdown(
    "### Environmental Sound Classification using Deep Learning"
)

st.write(
    "Upload an audio recording and compare predictions from "
    "CNN, LSTM, and CNN-LSTM models trained on UrbanSound8K."
)

st.divider()

# Check required files
required_files = [
    CNN_PATH,
    LSTM_PATH,
    CNN_LSTM_PATH,
    CONFIG_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error(
        "Some required model/configuration files are missing. "
        "Please check the repository folder structure."
    )
    st.code("\n".join(missing_files))
    st.stop()

# Load models
try:
    config = load_config()
    cnn_model, lstm_model, cnn_lstm_model = load_models()
except Exception as error:
    st.error(f"Could not load models: {error}")
    st.stop()

class_names = config["class_names"]

# Upload audio
uploaded_file = st.file_uploader(
    "Upload an audio file",
    type=["wav"],
    help="Upload a WAV audio recording for classification."
)

if uploaded_file is not None:

    st.audio(uploaded_file, format="audio/wav")

    if st.button("Analyze Audio", type="primary"):

        try:
            with st.spinner("Analyzing audio with all three models..."):

                mel_features, mfcc_features = preprocess_audio(
                    uploaded_file.getvalue(),
                    config
                )

                cnn_result = get_prediction(
                    cnn_model,
                    mel_features,
                    class_names
                )

                lstm_result = get_prediction(
                    lstm_model,
                    mfcc_features,
                    class_names
                )

                combined_result = get_prediction(
                    cnn_lstm_model,
                    mfcc_features,
                    class_names
                )

            st.success("Audio analysis completed!")

            # Prediction cards
            st.subheader("Model Predictions")

            col1, col2, col3 = st.columns(3)

            results = [
                ("CNN", cnn_result),
                ("LSTM", lstm_result),
                ("CNN-LSTM", combined_result)
            ]

            for col, (model_name, result) in zip(
                [col1, col2, col3], results
            ):
                with col:
                    st.metric(
                        label=f"{model_name} Prediction",
                        value=result["class"].replace("_", " ").title(),
                        delta=f"{result['confidence']:.2%} confidence"
                    )

            # Probability comparison
            st.divider()
            st.subheader("Class Probability Comparison")

            probability_df = pd.DataFrame({
                "Class": class_names,
                "CNN": cnn_result["probabilities"],
                "LSTM": lstm_result["probabilities"],
                "CNN-LSTM": combined_result["probabilities"]
            })

            probability_df = probability_df.set_index("Class")

            st.bar_chart(probability_df)

            # Prediction summary
            st.subheader("Prediction Summary")

            summary_df = pd.DataFrame({
                "Model": ["CNN", "LSTM", "CNN-LSTM"],
                "Predicted Class": [
                    cnn_result["class"],
                    lstm_result["class"],
                    combined_result["class"]
                ],
                "Confidence": [
                    cnn_result["confidence"],
                    lstm_result["confidence"],
                    combined_result["confidence"]
                ]
            })

            summary_df["Confidence"] = summary_df[
                "Confidence"
            ].map(lambda value: f"{value:.2%}")

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Confidence represents the model's predicted probability "
                "for its selected class. It is not a guarantee of correctness."
            )

        except Exception as error:
            st.error(f"Audio processing failed: {error}")

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.divider()
st.subheader("Model Performance")

if os.path.exists(RESULTS_PATH):

    comparison_df = pd.read_csv(RESULTS_PATH)

    st.dataframe(
        comparison_df.style.format({
            "Test Accuracy": "{:.2%}",
            "Test Loss": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    if "Test Accuracy" in comparison_df.columns:
        st.bar_chart(
            comparison_df.set_index("Model")["Test Accuracy"]
        )

else:
    st.warning("Model comparison results file not found.")

# --------------------------------------------------
# ABOUT
# --------------------------------------------------

st.divider()

with st.expander("About this project"):
    st.write("""
    UrbanSound AI is an environmental sound classification project
    built using the UrbanSound8K dataset.

    Three deep learning architectures are compared:

    - CNN: Learns patterns from Mel Spectrograms.
    - LSTM: Learns temporal patterns from MFCC sequences.
    - CNN-LSTM: Combines convolutional and recurrent layers.

    This application is an academic research and demonstration project.
    """)