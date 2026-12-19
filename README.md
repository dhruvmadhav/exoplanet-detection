# Exoplanet Detection via Transit Photometry & 1D CNNs

An end-to-end machine learning and signal processing pipeline that identifies candidate exoplanet host stars from NASA Kepler Space Telescope stellar brightness (flux) time-series data.

## Overview

Detecting exoplanets via **transit photometry** involves monitoring a star's light intensity (flux) over time for periodic dips caused by an orbiting planet passing in front of its host star. Because confirmed exoplanet host stars represent less than 1% of observed targets, standard classifiers struggle with extreme class imbalance and high-frequency stellar noise.

This project combines frequency-domain preprocessing, synthetic minority oversampling (SMOTE), and a 1D Convolutional Neural Network (CNN) to accurately distinguish exoplanet host stars from false-positive stellar signals.

## Dataset

* **Source:** NASA Kepler Space Telescope ([Kepler Labelled Time Series Data on Kaggle](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data))
* **Training Set (`exoTrain.csv`):** 5,087 stars (37 confirmed exoplanet host stars, 5,050 non-exoplanet stars)
* **Test Set (`exoTest.csv`):** 570 stars (5 confirmed exoplanet host stars, 565 non-exoplanet stars)
* **Features:** 3,197 sequential flux measurements per star (`FLUX.1` through `FLUX.3197`)

*(Note: Due to GitHub's 100 MB file limit, `exoplanet_detection.py` automatically downloads `exoTrain.csv` and `exoTest.csv` at runtime if they are not already present in the working directory.)*

## Signal Processing & ML Pipeline

1. **Fast Fourier Transform (FFT):** Transforms time-series light curves into the frequency domain to surface periodic orbital transit signals.
2. **Savitzky-Golay Filtering:** Applies polynomial smoothing (`window_length=21, polyorder=4`) to suppress high-frequency sensor noise while preserving transit dip shapes.
3. **Normalization & Robust Scaling:** Applies L2 normalization followed by `RobustScaler` to standardize flux magnitudes across stars with varying baseline luminosities.
4. **SMOTE Augmentation:** Balances the training set (`5,050` positive / `5,050` negative samples) using Synthetic Minority Oversampling Technique while keeping the test split strictly unaugmented to prevent data leakage.
5. **Model Architectures:**
   * **Baselines:** K-Nearest Neighbors (`n_neighbors=5`) and Logistic Regression (`max_iter=1000`)
   * **Dense Neural Network:** 2-layer Keras `Sequential` network (`Dense(10, relu)` $\rightarrow$ `Dense(1, sigmoid)`)
   * **1D Convolutional Neural Network (CNN):** Two `Conv1D` + `MaxPooling1D` blocks (`8` filters of kernel size `5`, followed by `16` filters of kernel size `3`) feeding into a sigmoid classification head.

## Results Summary

| Model | Data / Preprocessing | Accuracy | Key Takeaway |
| :--- | :--- | :---: | :--- |
| **K-Nearest Neighbors (KNN)** | Raw Imbalanced Data | 99.31% | High overall accuracy masked poor minority-class recall due to severe class imbalance. |
| **Logistic Regression** | Raw Imbalanced Data | 63.85% | Improved exoplanet sensitivity over KNN, but suffered from high false-positive rates on non-exoplanets. |
| **Dense Neural Network** | FFT + SavGol + Scaling + SMOTE | 99.12% | Strong classification performance after frequency-domain preprocessing and SMOTE balancing. |
| **1D CNN** | FFT + SavGol + Scaling + SMOTE | **99.18% – 99.82%** | Best overall performance; 1D convolutional filters capture translation-invariant transit features. |

## Repository Structure

```text
├── exoplanet_detection.py   # End-to-end script: data download, EDA, preprocessing, baselines, Dense NN, and 1D CNN
├── requirements.txt         # Python package dependencies
└── README.md                # Project documentation
```

## Quickstart

1. **Clone the repository and navigate into the directory:**

   ```bash
   git clone https://github.com/dhruvmadhav/exoplanet-detection.git
   cd exoplanet-detection
   ```
2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```
3. **Run the pipeline:**

   ```bash
   python exoplanet_detection.py
   ```

   Running the script will automatically download the Kepler dataset, plot sample light curves, run preprocessing + SMOTE, train and evaluate all four models, and display training curves and confusion matrices.

## Acknowledgments & Team Credits

Developed collaboratively during the **Inspirit AI Scholars** program by **Dhruv M, Henry D, Mia L, and Adyson I**.
