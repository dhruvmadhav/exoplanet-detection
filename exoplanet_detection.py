"""
Exoplanet Detection via Transit Photometry & 1D Convolutional Neural Networks

Automated classification of candidate exoplanet host stars from NASA Kepler Space
Telescope stellar flux time-series data using frequency-domain signal processing,
SMOTE class balancing, and deep learning.
"""

import os
import urllib.request
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler, normalize
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Sequential

warnings.filterwarnings("ignore")

BASE_URL = (
    "https://storage.googleapis.com/inspirit-ai-data-bucket-1/Data/"
    "AI%20Scholars/Sessions%206%20-%2010%20(Projects)/Project%20-%20Planet%20Hunters"
)


# ---------------------------------------------------------------------------
# 1. Dataset Loading
# ---------------------------------------------------------------------------
def load_data():
    """Download NASA Kepler labelled time-series CSVs if missing and load DataFrames."""
    for filename in ["exoTrain.csv", "exoTest.csv"]:
        if not os.path.exists(filename):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(f"{BASE_URL}/{filename}", filename)
        else:
            print(f"{filename} already exists.")

    df_train = pd.read_csv("exoTrain.csv")
    df_train["LABEL"] = df_train["LABEL"] - 1

    df_test = pd.read_csv("exoTest.csv")
    df_test["LABEL"] = df_test["LABEL"] - 1

    print(f"Training set shape: {df_train.shape}")
    print(f"Test set shape:     {df_test.shape}")
    return df_train, df_test


# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis & Light-Curve Visualization
# ---------------------------------------------------------------------------
def plot_light_curves(dataset, title_prefix, num_samples=4):
    """Plot sample stellar flux light curves."""
    fig, axes = plt.subplots(1, num_samples, figsize=(16, 3.5))
    for i in range(num_samples):
        axes[i].plot(np.arange(dataset.shape[1]), dataset.iloc[i].values, linewidth=0.8)
        axes[i].set_title(f"{title_prefix} #{i + 1}")
        axes[i].set_xlabel("Time Step")
        axes[i].set_ylabel("Flux")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 3. Signal Preprocessing & SMOTE Class Balancing
# ---------------------------------------------------------------------------
def apply_fourier(train_df, test_df):
    return np.abs(np.fft.fft(train_df, axis=1)), np.abs(np.fft.fft(test_df, axis=1))


def apply_savgol(train_arr, test_arr):
    return savgol_filter(train_arr, 21, 4, deriv=0), savgol_filter(test_arr, 21, 4, deriv=0)


def apply_normalization(train_arr, test_arr):
    return normalize(train_arr), normalize(test_arr)


def apply_robust_scaler(train_arr, test_arr):
    scaler = RobustScaler()
    return scaler.fit_transform(train_arr), scaler.transform(test_arr)


def apply_smote(X, y):
    sm = SMOTE(random_state=42)
    return sm.fit_resample(X, y)


def preprocess_pipeline(X_train, y_train, X_test):
    """Run FFT, Savitzky-Golay smoothing, normalization, scaling, and SMOTE."""
    fourier_X_train, fourier_X_test = apply_fourier(X_train, X_test)
    savgol_X_train, savgol_X_test = apply_savgol(fourier_X_train, fourier_X_test)
    norm_X_train, norm_X_test = apply_normalization(savgol_X_train, savgol_X_test)
    robust_X_train, robust_X_test = apply_robust_scaler(norm_X_train, norm_X_test)
    smote_X_train, smote_y_train = apply_smote(robust_X_train, y_train)
    return smote_X_train, smote_y_train, robust_X_test


# ---------------------------------------------------------------------------
# 4. Evaluation Helpers
# ---------------------------------------------------------------------------
def plot_training_history(history, test_metrics, title_prefix="Model"):
    """Plot training and validation accuracy/loss curves."""
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"{title_prefix} Accuracy (Test Acc: {test_metrics[1]:.4f})")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{title_prefix} Loss (Test Loss: {test_metrics[0]:.4f})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()


def analyze_results(model, X_tr, y_tr, X_te, y_te, model_name="Model"):
    """Print classification metrics and display training/test confusion matrices."""
    if isinstance(model, tf.keras.Sequential):
        train_preds = (model.predict(X_tr, verbose=0) > 0.5).astype(int).ravel()
        test_preds = (model.predict(X_te, verbose=0) > 0.5).astype(int).ravel()
    else:
        train_preds = model.predict(X_tr)
        test_preds = model.predict(X_te)

    print(f"=== {model_name} ===")
    print(f"Test Accuracy:  {accuracy_score(y_te, test_preds):.4f}")
    print(f"Test Precision: {precision_score(y_te, test_preds, zero_division=0):.4f}")
    print(f"Test Recall:    {recall_score(y_te, test_preds, zero_division=0):.4f}")
    print(f"Test F1-Score:  {f1_score(y_te, test_preds, zero_division=0):.4f}\n")
    print(
        classification_report(
            y_te,
            test_preds,
            target_names=["Non-Exoplanet (0)", "Exoplanet (1)"],
            zero_division=0,
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(confusion_matrix(y_tr, train_preds), annot=True, cmap="Blues", fmt="g", ax=axes[0])
    axes[0].set_title(f"{model_name} - Training Confusion Matrix")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(confusion_matrix(y_te, test_preds), annot=True, cmap="Blues", fmt="g", ax=axes[1])
    axes[1].set_title(f"{model_name} - Test Confusion Matrix")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 5. Model Builders & Main Execution Pipeline
# ---------------------------------------------------------------------------
def build_dense_model(input_dim=3197):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(10, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_cnn_model(input_dim=3197):
    model = Sequential([
        Input(shape=(input_dim, 1)),
        Conv1D(filters=8, kernel_size=5, activation="relu", padding="same"),
        MaxPooling1D(pool_size=4, strides=4, padding="same"),
        Conv1D(filters=16, kernel_size=3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=4, strides=4, padding="same"),
        Flatten(),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def main():
    df_train, df_test = load_data()

    X_train = df_train.drop("LABEL", axis=1)
    y_train = df_train["LABEL"]
    X_test = df_test.drop("LABEL", axis=1)
    y_test = df_test["LABEL"]

    exo_data = X_train.loc[y_train == 1]
    non_exo_data = X_train.loc[y_train == 0]
    print(f"Training Exoplanet Stars:     {len(exo_data)} ({len(exo_data) / len(X_train):.2%})")
    print(f"Training Non-Exoplanet Stars: {len(non_exo_data)} ({len(non_exo_data) / len(X_train):.2%})")

    plot_light_curves(exo_data, "Exoplanet Star")
    plot_light_curves(non_exo_data, "Non-Exoplanet Star")

    # Preprocessing + SMOTE
    smote_X_train, smote_y_train, robust_X_test = preprocess_pipeline(X_train, y_train, X_test)
    print(f"Augmented training shape: {smote_X_train.shape}, Positive class count: {sum(smote_y_train)}")
    print(f"Processed test shape:     {robust_X_test.shape}, Positive class count: {sum(y_test)}")

    # Baseline 1: K-Nearest Neighbors
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)
    analyze_results(knn_model, X_train, y_train, X_test, y_test, "KNN Baseline (Raw Data)")

    # Baseline 2: Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    analyze_results(lr_model, X_train, y_train, X_test, y_test, "Logistic Regression Baseline (Raw Data)")

    # Dense Neural Network
    dense_model = build_dense_model(input_dim=X_train.shape[1])
    dense_history = dense_model.fit(
        smote_X_train,
        smote_y_train,
        batch_size=64,
        epochs=20,
        verbose=1,
        validation_data=(robust_X_test, y_test),
        shuffle=True,
    )
    dense_perf = dense_model.evaluate(robust_X_test, y_test, batch_size=64, verbose=0)
    plot_training_history(dense_history, dense_perf, "Dense Neural Network")
    analyze_results(dense_model, smote_X_train, smote_y_train, robust_X_test, y_test, "Dense Neural Network")

    # 1D Convolutional Neural Network
    cnn_smote_X_train = np.expand_dims(smote_X_train, axis=2)
    cnn_preprocess_X_test = np.expand_dims(robust_X_test, axis=2)

    cnn_model = build_cnn_model(input_dim=X_train.shape[1])
    cnn_history = cnn_model.fit(
        cnn_smote_X_train,
        smote_y_train,
        batch_size=64,
        epochs=20,
        verbose=1,
        validation_data=(cnn_preprocess_X_test, y_test),
        shuffle=True,
    )
    cnn_perf = cnn_model.evaluate(cnn_preprocess_X_test, y_test, batch_size=64, verbose=0)
    plot_training_history(cnn_history, cnn_perf, "1D CNN")
    analyze_results(cnn_model, cnn_smote_X_train, smote_y_train, cnn_preprocess_X_test, y_test, "1D CNN")


if __name__ == "__main__":
    main()
