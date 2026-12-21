
# Cyber Attack Detection System

## Project Overview
Cyber Attack Detection System is a machine learning project designed to detect and classify network traffic into benign traffic and different types of cyber attacks.

The system uses a Random Forest Classifier and provides an interactive web interface built with Streamlit.

## Features
- Network traffic classification.
- Detection of multiple attack categories.
- Machine Learning using Random Forest.
- Interactive Streamlit dashboard.
- Model performance evaluation.
- CSV file upload and prediction.
- Pre-trained Model V3 included.

## Supported Classes
- BENIGN
- FTP-Patator
- SSH-Patator
- PortScan
- Web Attack - Brute Force
- Web Attack - XSS

## Project Structure

```text
Cyber_Attack_Detection/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
│
├── models/
│   └── cyber_attack_model_v3.pkl
│
├── dataset/              # Sent separately
│
├── independent_test/     # Sent separately
│
├── .streamlit/
│   └── config.toml
│
├── train_model.py
├── train_model_v2.py
├── train_model_v3.py
├── analyze_data.py
├── prepare_data.py
├── combine_data.py
├── test_model.py
└── test_independent.py
```

## Requirements
- Python 3.10 or compatible version.
- pip
- Required Python libraries listed in `requirements.txt`.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sama-momtaz/Cyber_Attack_Detection.git
```

### 2. Open the project folder

```bash
cd Cyber_Attack_Detection
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Dataset Setup

The original datasets are provided separately because of their large file sizes.

After downloading the dataset files, place the folders in the project root directory:

```text
Cyber_Attack_Detection/
├── dataset/
└── independent_test/
```

Keep the original folder names and CSV filenames unchanged.

The Streamlit application uses the pre-trained Model V3 and does not require the training datasets to start.

## Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## Machine Learning Model

The project uses a Random Forest Classifier.

The pre-trained model is stored at:

```text
models/cyber_attack_model_v3.pkl
```

The model can classify network traffic into the supported categories.

## Training

To train Model V3 from the provided datasets:

```bash
python train_model_v3.py
```

Training requires the dataset folders to be present.

## Notes
- Dataset files are distributed separately.
- The pre-trained V3 model is included in this repository.
- Do not rename the dataset folders or model file.
- The application requires the dependencies listed in `requirements.txt`.

## Author
Cyber Attack Detection Project
