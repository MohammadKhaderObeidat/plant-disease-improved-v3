#!/usr/bin/env python3
"""
Plant Disease Detector - Flask Backend Server
Provides REST API for plant disease detection using trained EfficientNetB4 model
"""

import os
import io
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Disease class names (24 classes from training)
CLASS_NAMES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot',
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
    'Raspberry___healthy'
]

# Simplified disease names for display
DISPLAY_NAMES = {
    'Apple___Apple_scab': 'Apple Scab',
    'Apple___Black_rot': 'Apple Black Rot',
    'Apple___Cedar_apple_rust': 'Cedar Apple Rust',
    'Apple___healthy': 'Apple Healthy',
    'Blueberry___healthy': 'Blueberry Healthy',
    'Cherry_(including_sour)___Powdery_mildew': 'Cherry Powdery Mildew',
    'Cherry_(including_sour)___healthy': 'Cherry Healthy',
    'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot': 'Corn Leaf Spot',
    'Corn_(maize)___Common_rust_': 'Corn Common Rust',
    'Corn_(maize)___Northern_Leaf_Blight': 'Corn Northern Leaf Blight',
    'Corn_(maize)___healthy': 'Corn Healthy',
    'Grape___Black_rot': 'Grape Black Rot',
    'Grape___Esca_(Black_Measles)': 'Grape Esca',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Grape Leaf Blight',
    'Grape___healthy': 'Grape Healthy',
    'Orange___Haunglongbing_(Citrus_greening)': 'Orange Citrus Greening',
    'Peach___Bacterial_spot': 'Peach Bacterial Spot',
    'Peach___healthy': 'Peach Healthy',
    'Pepper,_bell___Bacterial_spot': 'Pepper Bacterial Spot',
    'Pepper,_bell___healthy': 'Pepper Healthy',
    'Potato___Early_blight': 'Potato Early Blight',
    'Potato___Late_blight': 'Potato Late Blight',
    'Potato___healthy': 'Potato Healthy',
    'Raspberry___healthy': 'Raspberry Healthy'
}

# Disease information database
DISEASE_INFO = {
    'Apple Scab': {
        'description': 'Apple scab is a fungal disease causing dark, scabby lesions on leaves and fruit.',
        'treatment': ['Apply fungicides in spring', 'Remove infected leaves', 'Improve air circulation']
    },
    'Apple Black Rot': {
        'description': 'Black rot causes dark, sunken lesions on fruit and cankers on branches.',
        'treatment': ['Prune infected branches', 'Apply copper fungicides', 'Remove fallen fruit']
    },
    'Cedar Apple Rust': {
        'description': 'Fungal disease causing yellow spots with red halos on apple leaves.',
        'treatment': ['Remove cedar trees if possible', 'Apply fungicides', 'Improve drainage']
    },
    'Apple Healthy': {
        'description': 'Your apple plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    },
    'Corn Leaf Spot': {
        'description': 'Fungal disease causing gray lesions with dark borders on corn leaves.',
        'treatment': ['Plant resistant varieties', 'Rotate crops', 'Remove crop residue']
    },
    'Corn Common Rust': {
        'description': 'Rust appears as reddish-brown pustules on leaves.',
        'treatment': ['Plant resistant varieties', 'Apply fungicides', 'Improve air circulation']
    },
    'Corn Northern Leaf Blight': {
        'description': 'Fungal disease causing long, narrow lesions on corn leaves.',
        'treatment': ['Plant resistant varieties', 'Apply fungicides', 'Remove infected residue']
    },
    'Corn Healthy': {
        'description': 'Your corn plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    },
    'Grape Black Rot': {
        'description': 'Black rot causes brown lesions on leaves and fruit rot.',
        'treatment': ['Remove infected fruit', 'Prune for air circulation', 'Apply fungicides']
    },
    'Grape Esca': {
        'description': 'Esca causes wood decay and leaf symptoms including dark spots.',
        'treatment': ['Prune infected wood', 'Improve drainage', 'Apply wound dressing']
    },
    'Grape Leaf Blight': {
        'description': 'Fungal disease causing brown lesions on grape leaves.',
        'treatment': ['Remove infected leaves', 'Apply fungicides', 'Improve air circulation']
    },
    'Grape Healthy': {
        'description': 'Your grape plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    },
    'Orange Citrus Greening': {
        'description': 'Serious bacterial disease causing yellow mottling and misshapen fruit.',
        'treatment': ['Remove infected trees', 'Control insect vectors', 'Use resistant rootstocks']
    },
    'Peach Bacterial Spot': {
        'description': 'Bacterial disease causing dark, water-soaked spots on leaves and fruit.',
        'treatment': ['Apply copper bactericides', 'Prune infected branches', 'Improve air circulation']
    },
    'Peach Healthy': {
        'description': 'Your peach plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    },
    'Pepper Bacterial Spot': {
        'description': 'Bacterial disease causing dark spots on pepper leaves and fruit.',
        'treatment': ['Apply copper fungicides', 'Use disease-resistant varieties', 'Improve drainage']
    },
    'Pepper Healthy': {
        'description': 'Your pepper plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    },
    'Potato Early Blight': {
        'description': 'Fungal disease causing brown lesions with concentric rings on lower leaves.',
        'treatment': ['Remove infected leaves', 'Apply fungicides', 'Improve air circulation']
    },
    'Potato Late Blight': {
        'description': 'Serious disease causing water-soaked lesions and rapid plant death.',
        'treatment': ['Apply fungicides preventively', 'Remove infected plants', 'Improve drainage']
    },
    'Potato Healthy': {
        'description': 'Your potato plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    },
    'Healthy': {
        'description': 'Your plant appears to be healthy.',
        'treatment': ['Maintain proper watering', 'Monitor regularly', 'Apply preventive fungicides']
    }
}

# Global model variable
model = None

def load_model():
    """Load the trained model"""
    global model
    try:
        # Try to load the best model from training
        model_path = '/home/ubuntu/improved_models/best_model_phase2.h5'
        if os.path.exists(model_path):
            logger.info(f"Loading model from {model_path}")
            model = tf.keras.models.load_model(model_path)
        else:
            # Fallback to other available models
            fallback_paths = [
                '/home/ubuntu/EfficientNetB4_model.h5',
                '/home/ubuntu/plant_disease_model.h5'
            ]
            for path in fallback_paths:
                if os.path.exists(path):
                    logger.info(f"Loading fallback model from {path}")
                    model = tf.keras.models.load_model(path)
                    break
        
        if model is None:
            logger.warning("No trained model found. Using mock predictions.")
            return False
        
        logger.info("Model loaded successfully")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def preprocess_image(img, target_size=(224, 224)):
    """Preprocess image for model prediction"""
    try:
        # Resize image
        img = img.resize(target_size)
        
        # Convert to array
        img_array = keras_image.img_to_array(img)
        
        # Normalize to [0, 1]
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        return None

def get_mock_predictions():
    """Return mock predictions for testing"""
    return {
        'predictions': [
            {'class': 'Healthy', 'confidence': 0.92},
            {'class': 'Apple Scab', 'confidence': 0.05},
            {'class': 'Powdery Mildew', 'confidence': 0.03}
        ]
    }

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

@app.route('/predict', methods=['POST'])
def predict():
    """Predict disease from uploaded image"""
    try:
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read image
        try:
            img = Image.open(io.BytesIO(file.read())).convert('RGB')
        except Exception as e:
            return jsonify({'error': f'Invalid image: {str(e)}'}), 400
        
        # Preprocess image
        img_array = preprocess_image(img)
        if img_array is None:
            return jsonify({'error': 'Error preprocessing image'}), 400
        
        # Make prediction
        if model is not None:
            try:
                predictions = model.predict(img_array, verbose=0)
                
                # Get top 3 predictions
                top_indices = np.argsort(predictions[0])[::-1][:3]
                top_predictions = []
                
                for idx in top_indices:
                    class_name = CLASS_NAMES[idx]
                    display_name = DISPLAY_NAMES.get(class_name, class_name)
                    confidence = float(predictions[0][idx])
                    
                    top_predictions.append({
                        'class': display_name,
                        'confidence': confidence,
                        'raw_class': class_name
                    })
                
                # Get disease info for top prediction
                top_class = top_predictions[0]['class']
                disease_info = DISEASE_INFO.get(top_class, DISEASE_INFO.get('Healthy', {}))
                
                return jsonify({
                    'success': True,
                    'predictions': top_predictions,
                    'disease_info': disease_info,
                    'model_used': 'trained'
                })
            except Exception as e:
                logger.error(f"Error during prediction: {str(e)}")
                return jsonify({'error': f'Prediction error: {str(e)}'}), 500
        else:
            # Return mock predictions
            mock = get_mock_predictions()
            top_class = mock['predictions'][0]['class']
            disease_info = DISEASE_INFO.get(top_class, {})
            
            return jsonify({
                'success': True,
                'predictions': mock['predictions'],
                'disease_info': disease_info,
                'model_used': 'mock'
            })
    
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/classes', methods=['GET'])
def get_classes():
    """Get list of disease classes"""
    return jsonify({
        'classes': list(DISPLAY_NAMES.values()),
        'total_classes': len(CLASS_NAMES)
    })

@app.route('/', methods=['GET'])
def index():
    """Root endpoint"""
    return jsonify({
        'name': 'Plant Disease Detector API',
        'version': '3.0',
        'endpoints': {
            '/health': 'Health check',
            '/predict': 'POST - Predict disease from image',
            '/classes': 'GET - List all disease classes'
        },
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    # Load model on startup
    logger.info("Starting Plant Disease Detector API Server...")
    load_model()
    
    # Run Flask app
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
