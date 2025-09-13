from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import io
import os
app = Flask(__name__)
# Load the model (ensure the path is correct)
try:
    model = load_model(r'C:\Users\sange\OneDrive\Documents\pattasubalu\coconut-inspector\deva.h5')
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
# Initialize counters
counters = {
    'total': 0,
    'cracked': 0,
    'good': 0
}
# Class labels for binary classification
class_labels = ['not_cracked', 'cracked']  # 0: not_cracked, 1: cracked
@app.route('/')
def index():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
        
    try:
        # Read and preprocess the image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        
        # Resize image to match model input size
        img = img.resize((224, 224))
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        # Convert to array and preprocess
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0  # Normalize pixel values
        
        # Make prediction
        pred_prob = model.predict(img_array)[0][0]
        predicted_class = 'good' if pred_prob >= 0.5 else 'cracked'
        confidence = float(pred_prob) if predicted_class == 'good' else float(1 - pred_prob)
        
        # Update counters
        counters['total'] += 1
        if predicted_class == 'cracked':
            counters['cracked'] += 1
        else:
            counters['good'] += 1
            
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence,
            'counters': counters
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
@app.route('/counters', methods=['GET'])
def get_counters():
    return jsonify(counters)
@app.route('/reset', methods=['POST'])
def reset_counters():
    global counters
    counters = {
        'total': 0,
        'cracked': 0,
        'good': 0
    }
    return jsonify({'status': 'Counters reset successfully'})
# Fixed the main guard syntax
if __name__ == '__main__':
    app.run(debug=True) 