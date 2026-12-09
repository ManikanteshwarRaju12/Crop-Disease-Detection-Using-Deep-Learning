<p align="center">
  <img src="https://github.com/user-attachments/assets/974f6ab4-7b29-42f9-ad66-bdac3ae92ef9" width="75" alt="Crop Recommendation System Icon"/>
</p>

<h1 align="center">🌿 CROP DISEASE DETECTION SYSTEM</h1>
<h4 align="center">MODEL BUILT USING PYTHON, TENSORFLOW, JUPYTER NOTEBOOK, FLASK, AND JAVASCRIPT</h4>

<p align="center">
  <img src="https://github.com/user-attachments/assets/daa8e441-f20d-40ad-a3d3-e8248ca5bd3e" height="38"/>&nbsp;&nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/d5c07e1b-c814-4be3-9e16-d389c6516796" height="43"/>&nbsp;&nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/0ccb0c4d-bdfc-4fe2-be8a-139695b79f08" height="43"/>&nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/116de819-50a4-41f7-8a2d-65d8aecc0042" height="33"/>&nbsp;&nbsp;&nbsp;
  <img src="https://github.com/user-attachments/assets/6bfaa1c7-d0cb-4d14-bbcf-ddef317693c9" height="43"/>
</p>

<h4 align="center">DEPLOYED ON RENDER VIA GITHUB</h4>

<p align="center">
  <img src="https://github.com/user-attachments/assets/fe117f9a-8bd3-4161-8af3-9b4104c1f74d" height="23"/>
</p>

---

A deep learning-powered web application for identifying crop diseases from leaf images using Convolutional Neural Networks (CNN). This system can detect 38 different crop diseases across multiple crop species with high accuracy.

#### ☁️ Live Application: [https://crop-disease-detection-cnn-model.onrender.com](https://crop-disease-detection-cnn-model.onrender.com)

> ⚠️ **Important:** Prediction failures may occur in the live deployment due to Render free-tier limitations.
  
> ✅ To ensure reliable performance, please run the application locally by following the setup instructions.

---

## 📑 Table of Contents

- [🎯 Overview](#-overview)
- [🧩 Model Architecture](#-model-architecture)
- [🔥 Training Performance](#-training-performance)
- [📜 Dataset](#-dataset)
- [✨ Features](#-features)
- [📌 Technology Stack Overview](#-technology-stack-overview)
- [📁 Project Structure](#-project-structure)
- [🔌 API Endpoint](#-api-endpoint)
- [⚙️ Installation & Setup](#️-installation--setup)
- [🧪 Model Training & Testing (Optional)](#-model-training--testing-optional)
- [📸 System Screenshots](#-system-screenshots)
- [👤 Created By](#-created-by)
- [📝 License](#-license)

---

## 🎯 Overview

This application leverages a custom-trained Convolutional Neural Network to identify crop diseases from uploaded leaf images. The system provides real-time predictions with confidence scores, helping farmers and agricultural professionals make informed decisions about crop health management.

### Key Highlights

- **38 Disease Categories**: Covers multiple crops including Apple, Corn, Grape, Tomato, Potato, and more
- **99.45% Validation Accuracy**: State-of-the-art performance on test dataset
- **Real-time Predictions**: Instant disease identification through web interface
- **User-friendly Interface**: Drag-and-drop image upload with intuitive results display
- **Confidence Threshold**: Smart filtering to ensure reliable predictions

---

## 🧩 Model Architecture
The system uses a custom Convolutional Neural Network (CNN) architecture with the following structure:

```
Input Layer: 128 × 128 × 3 RGB Images

Block 1: Feature Extraction (32 Filters)
├── Conv2D (3×3, ReLU) + Batch Normalization
├── Conv2D (3×3, ReLU) + Batch Normalization
├── MaxPooling (2×2)
└── Dropout (0.2)

Block 2: Texture Learning (64 Filters)
├── Conv2D (3×3, ReLU) + Batch Normalization
├── Conv2D (3×3, ReLU) + Batch Normalization
├── MaxPooling (2×2)
└── Dropout (0.3)

Block 3: Shape Recognition (128 Filters)
├── Conv2D (3×3, ReLU) + Batch Normalization
├── Conv2D (3×3, ReLU) + Batch Normalization
├── MaxPooling (2×2)
└── Dropout (0.4)

Block 4: Complex Pattern Learning (256 Filters)
├── Conv2D (3×3, ReLU) + Batch Normalization
├── Conv2D (3×3, ReLU) + Batch Normalization
├── MaxPooling (2×2)
└── Dropout (0.4)

Classification Head
├── GlobalAveragePooling2D
├── Dense (512, ReLU) + Batch Normalization + Dropout (0.5)
├── Dense (256, ReLU) + Dropout (0.5)
└── Dense (38, Softmax)
```

---

## 🔥 Training Performance
A summary of the CNN model’s overall training and validation performance:

### 📈 Model Learning Progress

| This visualization compares training and validation accuracy and loss across epochs, clearly illustrating stable learning behavior, strong convergence, and excellent generalization with minimal overfitting. |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <p align="center"><img src="https://github.com/user-attachments/assets/f568efdb-0012-4212-a234-01c07a80e8f2" width="900" alt="training_history"></p>                                                           |

### 🔍 Performance Metrics
Overall model training vs. validation performance:

| Metric       | Training   | Validation | Description                                                                   |
| ------------ | ---------- | ---------- | ----------------------------------------------------------------------------- |
| **Accuracy** | **99.82%** | **99.45%** | Indicates how accurately the model predicts the correct disease class.        |
| Loss         | 0.0048     | 0.0172     | Represents prediction error, lower values indicate better model performance.  |


### 📊 Confusion Matrix

| The confusion matrix illustrates the model’s classification performance across all disease categories, showing correctly predicted classes as well as misclassifications. |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <p align="center"><img src="https://github.com/user-attachments/assets/06f436ad-2c5a-44f2-89f4-12773f3513fa" width="700"></p>                                             |


### 🧪 Crop Image Testing Result

| The following example demonstrates a real test image prediction, showing the detected disease class along with confidence probability and Top-5 predictions. |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| <p align="center"><img src="https://github.com/user-attachments/assets/bf494622-a50d-4a1c-a964-6a000405b311" width="800"></p>                                |

---

## 📜 Dataset

- **Source**: [New Plant Diseases Dataset from Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

#### 🌱 This dataset contains 38 different plant disease categories:

| Crop / Category  | Disease Classes                                                                                                                                                                                                | No. of Classes |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| **Apple**        | Apple Scab, Black Rot, Cedar Apple Rust, Healthy                                                                                                                                                               | **4**          |
| **Corn / Maize** | Cercospora Leaf Spot (Gray Leaf Spot), Common Rust, Northern Leaf Blight, Healthy                                                                                                                              | **4**          |
| **Grape**        | Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis Leaf Spot), Healthy                                                                                                                                   | **4**          |
| **Tomato**       | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-Spotted Spider Mite), Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy                                   | **10**         |
| **Other Crops**  | Blueberry (Healthy), Cherry (Healthy), Orange (Healthy), Peach (Healthy), Pepper (Healthy), Potato (Early Blight, Late Blight), Raspberry (Healthy), Soybean (Healthy), Squash (Healthy), Strawberry (Healthy) | **16**         |

---

## ✨ Features

- **Drag-and-Drop Upload**: Easy image upload interface with preview
- **Multi-class Prediction**: Top 5 disease predictions with confidence scores
- **Visual Confidence Display**: Interactive progress bars showing prediction confidence
- **Fast Processing**: Optimized model inference for quick results
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Smart Validation**: Confidence threshold filtering (50%) to avoid false positives
- **Secure**: File size limits and type validation for security

---

## 📌 Technology Stack Overview
The following technologies are used in this project:

| Layer           | Technologies Used                       | Description                                                                              |
| --------------- | --------------------------------------- | ---------------------------------------------------------------------------------------- |
| **Development** | Visual Studio Code, Jupyter Notebook    | Used for model development, experimentation, debugging, and project setup.               |
| **Backend**     | Flask, TensorFlow, Keras, NumPy, Pillow | Handles deep learning model loading, preprocessing, prediction, and server-side logic.   |
| **Frontend**    | HTML5, CSS3, JavaScript (ES6+)          | Provides responsive user interface for image upload, interaction, and result display.    |
| **Deployment**  | Gunicorn, Render                        | Production deployment stack for hosting, serving the application, and managing requests. |

---

## 📁 Project Structure
The following structure is used in this project:

```
crop-disease-detection-cnn-model/
│
├── model/                                # Stores trained deep learning model
│   └── trained_final_best_model.keras
├── notebooks/                            # Jupyter notebooks for development and experimentation
│   ├── best_model.keras
│   ├── test_crop_disease_detection_cnn.ipynb
│   ├── train_crop_disease_detection_cnn.ipynb
│   └── training_history.json
├── static/                               # Static frontend assets (CSS, JS & images)
│   ├── css/
│   │   └── styles.css
│   ├── images/
│   └── js/
│       └── app.js
├── templates/                            # Main frontend user interface
│   └── index.html
├── uploads/   
├── venv/                                 # Virtual environment
├── .gitignore
├── app.py                                # Core Flask backend application
├── LICENSE
├── Procfile
├── README.md
└── requirements.txt                      # All python dependencies

```

---

## 🔌 API Endpoint
**POST** `/predict`: Accepts a crop leaf image, processes it through the CNN model, and returns disease prediction with confidence and Top-5 results.

### ✅ Request
Send an image file under the key `file`, **Example (cURL):**

```console
curl -X POST http://localhost:5000/predict \
  -F "file=@/path/to/leaf-image.jpg"
```

### ✅ Successful Response
Returns (High Confidence Prediction) `success = true` when the model is confident (≥ 50%):

```console
{
  "success": true,
  "prediction": "Tomato - Early blight",
  "confidence": 98.75,
  "top_predictions": [
    {
      "class": "Tomato___Early_blight",
      "class_formatted": "Tomato - Early blight",
      "confidence": 98.75
    },
    {
      "class": "Tomato___Late_blight",
      "class_formatted": "Tomato - Late blight",
      "confidence": 0.89
    },
    // Top 5 predictions included; truncated for brevity
  ]
}
```

### ✅ Low Confidence Response
If the model’s top prediction confidence is **below 50%**, the API returns:

```console
{
  "success": false,
  "error": "low_confidence",
  "message": "Unable to identify crop disease. Please upload a clear image of a crop leaf.",
  "confidence": 45.23,
  "suggestion": "Make sure the image contains a visible crop leaf"
}
```

---

## ⚙️ Installation & Setup
Follow these steps to run the project locally:

#### 1. ✅ Clone the Repository

```bash
git clone https://github.com/PAIshanMadusha/crop-disease-detection-cnn-model.git
```

#### 2. ✅ Navigate to the Project Directory

```bash
cd crop-disease-detection-cnn-model
```

#### 3. ✅ Create & Activate Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Linux / Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

#### 4. ✅ Install Dependencies

```bash
pip install -r requirements.txt
```

#### 5. ▶️ Run the Application

```bash
python app.py
```

The Flask server will start on `http://127.0.0.1:5000`.

#### 6. ✅ Open in Browser

```bash
http://127.0.0.1:5000
```

---

## 🧪 Model Training & Testing (Optional)
You can train and test the model using the Jupyter Notebooks:

#### 1. 📂 Open the Notebook Files

```bash
notebooks/train_crop_disease_detection_cnn.ipynb
notebooks/test_crop_disease_detection_cnn.ipynb
```

#### 2. ✅ Create & Activate Virtual Environment (if not already done)

```bash
python -m venv venv

# Activate
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows
```

#### 3. 🧰 Install Jupyter Notebook & Launch

```bash
pip install jupyter notebook
jupyter notebook
```

#### 4. ▶️ Run the Notebooks

Open `train_crop_disease_detection_cnn.ipynb` and `test_crop_disease_detection_cnn.ipynb` and execute cells step by step.


## 📸 System Screenshots:

---
<p align="center">
  <img src="https://github.com/user-attachments/assets/4cfd7ff0-e79d-4299-bdca-2acc886c6caa" alt="Screenshot 1" width="800">
  </br>
  <img src="https://github.com/user-attachments/assets/9cb7ba65-8707-4ea1-bb07-c70c462e348c" alt="Screenshot 2" width="800">
  </br>
  <img src="https://github.com/user-attachments/assets/55316b17-e15d-4b6f-a2a8-7c8abea13920" alt="Screenshot 3" width="800">
</p>

---

### 👤 Created By
**Ishan Madhusha**  
GitHub: [PAIshanMadusha](https://github.com/PAIshanMadusha)  

Feel free to explore my work and reach out if you'd like to collaborate! 🚀

---

## 📝 License
This project is licensed under the MIT License.  
See the [LICENSE](LICENSE) file for more details.
