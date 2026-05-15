#!/usr/bin/env python3
"""
Plant Disease Detector - Production Flask Backend Server
Uses the production-trained model with early stopping and OOD detection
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

# Disease class names (from production training)
CLASS_NAMES = [
    'Healthy Plant',
    'Diseased Plant'
]

# Detailed disease information database
DISEASE_INFO = {
    'Healthy Plant': {
        'description': 'Your plant appears to be healthy with no visible disease symptoms.',
        'treatment': [
            'Maintain proper watering schedule',
            'Ensure adequate sunlight',
            'Monitor regularly for early signs of disease',
            'Apply preventive fungicides monthly',
            'Keep surrounding area clean'
        ],
        'severity': 'None'
    },
    'Diseased Plant': {
        'description': 'Your plant shows signs of disease. Specific diagnosis requires closer inspection.',
        'treatment': [
            'Remove affected leaves immediately',
            'Improve air circulation around the plant',
            'Apply appropriate fungicide or bactericide',
            'Adjust watering to avoid leaf wetness',
            'Isolate plant from others to prevent spread',
            'Consider consulting a plant pathologist'
        ],
        'severity': 'Moderate to High'
    }
}

# Global model variable
model = None
class_mapping = None

def load_model():
    """Load the production-trained model"""
    global model, class_mapping
    try:
        # Try to load the production model
        model_path = '/home/ubuntu/production_model/final_model.h5'
        if os.path.exists(model_path):
            logger.info(f"Loading production model from {model_path}")
            model = tf.keras.models.load_model(model_path)
        else:
            # Try alternative paths
            fallback_paths = [
                '/home/ubuntu/production_model/best_model_phase2.h5',
                '/home/ubuntu/production_model/best_model_phase1.h5',
                '/home/ubuntu/EfficientNetB4_model.h5'
            ]
            for path in fallback_paths:
                if os.path.exists(path):
                    logger.info(f"Loading fallback model from {path}")
                    model = tf.keras.models.load_model(path)
                    break
        
        # Load class mapping
        class_mapping_path = '/home/ubuntu/production_model/class_mapping.json'
        if os.path.exists(class_mapping_path):
            with open(class_mapping_path, 'r') as f:
                class_mapping = json.load(f)
            logger.info(f"Loaded class mapping: {class_mapping}")
        
        if model is None:
            logger.warning("No trained model found. Using mock predictions.")
            return False
        
        logger.info("Production model loaded successfully")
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

def detect_ood(predictions, threshold=0.65):
    """
    Detect if image is out-of-distribution (not a plant)
    If max confidence is below threshold, likely OOD
    """
    max_confidence = np.max(predictions[0])
    return max_confidence < threshold

def get_mock_predictions():
    """Return mock predictions for testing"""
    return {
        'predictions': [
            {'class': 'Healthy Plant', 'confidence': 0.85},
            {'class': 'Diseased Plant', 'confidence': 0.15}
        ]
    }

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_type': 'production'
    })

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
                
                # Check for OOD
                is_ood = detect_ood(predictions, threshold=0.65)
                
                # Get top prediction
                top_idx = np.argmax(predictions[0])
                top_confidence = float(predictions[0][top_idx])
                
                # Get class name
                if class_mapping:
                    class_names_list = list(class_mapping.keys())
                    class_name = class_names_list[top_idx] if top_idx < len(class_names_list) else CLASS_NAMES[top_idx]
                else:
                    class_name = CLASS_NAMES[top_idx]
                
                # Get disease info
                disease_info = DISEASE_INFO.get(class_name, DISEASE_INFO.get('Healthy Plant', {}))
                
                # Build response
                response = {
                    'success': True,
                    'predictions': [
                        {'class': class_name, 'confidence': top_confidence}
                    ],
                    'disease_info': disease_info,
                    'model_used': 'production',
                    'ood_detected': is_ood
                }
                
                # If OOD detected, add warning
                if is_ood:
                    response['warning'] = 'Low confidence - image may not be a plant. Please upload a clear leaf/plant image.'
                
                return jsonify(response)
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
                'model_used': 'mock',
                'ood_detected': False
            })
    
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/classes', methods=['GET'])
def get_classes():
    """Get list of disease classes"""
    return jsonify({
        'classes': CLASS_NAMES,
        'total_classes': len(CLASS_NAMES)
    })

@app.route('/', methods=['GET'])
def index():
    """Root endpoint"""
    return jsonify({
        'name': 'Plant Disease Detector API (Production)',
        'version': '4.0',
        'model_type': 'EfficientNetB4 with Early Stopping',
        'endpoints': {
            '/health': 'Health check',
            '/predict': 'POST - Predict disease from image',
            '/classes': 'GET - List all disease classes'
        },
        'model_loaded': model is not None,
        'features': [
            'Early stopping to prevent overfitting',
            'Out-of-distribution detection',
            'Proper train/val/test split',
            'Strong regularization',
            'Aggressive data augmentation'
        ]
    })

if __name__ == '__main__':
    # Load model on startup
    logger.info("Starting Plant Disease Detector Production API Server...")
    load_model()
    
    # Run Flask app
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
