# Import necessary libraries
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

# Initialize Flask app
app = Flask(__name__)

# Configure upload folder and allowed extensions
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads folder if it doesn't exist(for future use if needed to save files)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the pre-trained model
MODEL_PATH = 'model/trained_final_best_model.keras'
model = tf.keras.models.load_model(MODEL_PATH)

# Class names (38 crop disease categories)
CLASS_NAMES = [
    'Apple___Apple_scab', 
    'Apple___Black_rot', 
    'Apple___Cedar_apple_rust', 
    'Apple___healthy', 
    'Blueberry___healthy', 
    'Cherry_(including_sour)___Powdery_mildew', 
    'Cherry_(including_sour)___healthy', 
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
    'Corn_(maize)___Common_rust_', 
    'Corn_(maize)___Northern_Leaf_Blight', 
    'Corn_(maize)___healthy', 
    'Grape___Black_rot', 
    'Grape___Esca_(Black_Measles)', 
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
    'Grape___healthy', 
    'Orange___Haunglongbing_(Citrus_greening)', 
    'Peach___Bacterial_spot', 
    'Peach___healthy', 
    'Pepper,_bell___Bacterial_spot', 
    'Pepper,_bell___healthy', 
    'Potato___Early_blight', 
    'Potato___Late_blight', 
    'Potato___healthy', 
    'Raspberry___healthy', 
    'Soybean___healthy', 
    'Squash___Powdery_mildew', 
    'Strawberry___Leaf_scorch', 
    'Strawberry___healthy', 
    'Tomato___Bacterial_spot', 
    'Tomato___Early_blight', 
    'Tomato___Late_blight', 
    'Tomato___Leaf_Mold', 
    'Tomato___Septoria_leaf_spot', 
    'Tomato___Spider_mites Two-spotted_spider_mite', 
    'Tomato___Target_Spot', 
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 
    'Tomato___Tomato_mosaic_virus', 
    'Tomato___healthy'
]

# Image preprocessing function
def preprocess_image(image):
    # Resize to 128x128
    img = image.resize((128, 128))
    # Convert to array
    img_array = np.array(img)
    # Ensure RGB (in case of RGBA or grayscale)
    if img_array.shape[-1] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    elif len(img_array.shape) == 2:  # Grayscale
        img_array = np.stack([img_array] * 3, axis=-1)
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Format class name for better readability
def format_class_name(class_name):
    # Replace underscores and format
    parts = class_name.split('___')
    if len(parts) == 2:
        plant = parts[0].replace('_', ' ')
        disease = parts[1].replace('_', ' ')
        return f"{plant} - {disease}"
    return class_name.replace('_', ' ')

# Define home route
@app.route('/')
def index():
    return render_template('index.html')

# Define prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if image was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        # Get the uploaded file
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read and preprocess image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Preprocess for model
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        
        # Get top 5 predictions
        top_5_idx = np.argsort(predictions[0])[::-1][:5]
        
        # Prepare results for top 5 predictions
        results = []
        for idx in top_5_idx:
            results.append({
                'class': CLASS_NAMES[idx],
                'class_formatted': format_class_name(CLASS_NAMES[idx]),
                'confidence': float(predictions[0][idx] * 100)
            })
        
        # Check confidence threshold
        CONFIDENCE_THRESHOLD = 50.0
        
        # If confidence is below threshold, return error message
        if results[0]['confidence'] < CONFIDENCE_THRESHOLD:
            response = {
                'success': False,
                'error': 'low_confidence',
                'message': 'Unable to identify crop disease. Please upload a clear image of a crop leaf.',
                'confidence': results[0]['confidence'],
                'suggestion': 'Make sure the image contains a visible crop leaf'
            }
        else:
            # Return successful prediction
            response = {
                'success': True,
                'prediction': results[0]['class_formatted'],
                'confidence': results[0]['confidence'],
                'top_predictions': results
            }
        
        # Return JSON response
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Run the app
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
