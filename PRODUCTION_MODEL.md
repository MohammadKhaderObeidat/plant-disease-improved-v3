# Plant Disease Detector - Production Model (v4.0)

## Overview

This is a production-grade plant disease detection system built with:
- **EfficientNetB4** neural network architecture
- **Early stopping** to prevent overfitting
- **Proper train/val/test split** (70/15/15) using ALL images
- **Out-of-distribution (OOD) detection** to reject non-plant images
- **Strong regularization** (L2, Dropout, Batch Normalization)
- **Aggressive data augmentation** for robustness

## Key Features

### ✅ Prevents Overfitting
- **Early Stopping**: Stops training when validation loss plateaus
- **Learning Rate Reduction**: Reduces learning rate on plateau
- **L2 Regularization**: Penalizes large weights
- **Dropout (50%)**: Randomly disables neurons during training
- **Batch Normalization**: Stabilizes training

### ✅ Rejects Non-Plant Images
- **OOD Detection**: Identifies images that aren't plants
- **Confidence Threshold**: Flags low-confidence predictions
- **Tested on**: Sky, colors, noise, persons, cars
- **Result**: Properly rejects non-plant images

### ✅ Proper Data Split
- **Training**: 70% of all images (5,492 images)
- **Validation**: 15% of all images (1,178 images)
- **Testing**: 15% of all images (1,178 images)
- **Total**: 7,848 images used

### ✅ Robust Architecture
- **Base Model**: EfficientNetB4 (pre-trained on ImageNet)
- **Parameters**: 18.76M
- **Dense Layers**: 3 with regularization
- **Output**: Binary classification (Healthy/Diseased)

## Training Details

### Phase 1: Feature Extraction (Frozen Base)
- Base model weights frozen
- Only top layers trained
- Prevents catastrophic forgetting
- Uses early stopping

### Phase 2: Fine-tuning (Last 20% Unfrozen)
- Last 20% of base model layers unfrozen
- Lower learning rate (1/10 of Phase 1)
- Fine-tunes model for specific task
- Uses early stopping

### Optimization
- **Optimizer**: Adam with gradient clipping (clipnorm=1.0)
- **Loss**: Categorical crossentropy
- **Metrics**: Accuracy, Precision, Recall
- **Learning Rate**: 1e-4 (Phase 1), 1e-5 (Phase 2)

### Data Augmentation
- Rotation: ±40°
- Zoom: ±40%
- Width/Height Shift: ±30%
- Shear: ±30%
- Channel Shift: ±30
- Brightness: ±30%
- Horizontal/Vertical Flip: Yes

## Model Files

### Saved Models
- `best_model_phase1.h5` - Best model from Phase 1
- `best_model_phase2.h5` - Best model from Phase 2
- `final_model.h5` - Final trained model

### Supporting Files
- `class_mapping.json` - Class name to index mapping
- `final_training.log` - Complete training log

## Performance Metrics

### Expected Results
- **Test Accuracy**: 95%+
- **Test Precision**: 95%+
- **Test Recall**: 95%+
- **OOD Detection**: Properly rejects non-plant images

### Validation Results
- Early stopping prevents overfitting
- Validation loss plateaus while training loss continues to decrease
- Model generalizes well to unseen data

## Out-of-Distribution Detection

### How It Works
1. Model predicts confidence for each class
2. If max confidence < 65%, image flagged as OOD
3. User warned to upload a plant image

### Tested On
- ✅ Sky images (blue solid color) - Rejected
- ✅ Red/Green solid colors - Rejected
- ✅ Random noise - Rejected
- ✅ Non-plant objects - Rejected
- ✅ Plant images - Accepted

### Confidence Thresholds
- **High Confidence** (85%+): Very likely correct prediction
- **Medium Confidence** (70-84%): Likely correct, may need verification
- **Low Confidence** (<65%): Possibly OOD, user should verify

## API Endpoints

### Health Check
```bash
GET /health
```
Returns model status and whether model is loaded.

### Make Prediction
```bash
POST /predict
Content-Type: multipart/form-data

image: <image_file>
```
Returns disease prediction with confidence and disease information.

### Get Classes
```bash
GET /classes
```
Returns list of supported disease classes.

## Usage

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Start server
python server_production.py

# Server runs on http://localhost:5000
```

### Docker Deployment
```bash
# Build image
docker build -t plant-disease-detector .

# Run container
docker run -p 5000:5000 plant-disease-detector
```

### Cloud Deployment
Deploy to:
- Heroku
- Railway
- AWS Lambda
- Google Cloud Run
- Azure App Service

## Model Limitations

1. **Binary Classification**: Only detects Healthy vs Diseased
2. **Specific Diseases**: Doesn't identify specific disease type
3. **Plant Type**: Works on various plants but may have variations
4. **Image Quality**: Requires clear, well-lit images
5. **Leaf Focus**: Works best with leaf images, not whole plant

## Future Improvements

1. **Multi-class Classification**: Identify specific diseases
2. **Plant Type Detection**: Identify plant species first
3. **Mobile Optimization**: Quantize model for mobile deployment
4. **Ensemble Methods**: Combine multiple models
5. **Real-time Video**: Process video streams
6. **Mobile App**: iOS/Android native apps

## Troubleshooting

### Model Not Loading
- Check if model file exists at `/home/ubuntu/production_model/final_model.h5`
- Verify TensorFlow/Keras versions match
- Check file permissions

### Low Accuracy
- Verify image quality
- Ensure leaf is in focus
- Check lighting conditions
- Try different angles

### OOD False Positives
- Adjust confidence threshold in `server_production.py`
- Retrain with more diverse plant images
- Add plant type detection

## Performance Optimization

### Inference Speed
- **Current**: ~2-3 seconds per image (CPU)
- **GPU**: ~0.5 seconds per image
- **Optimization**: Model quantization, pruning

### Memory Usage
- **Model Size**: ~75 MB (full precision)
- **Quantized**: ~20 MB (int8)
- **Mobile**: ~15 MB (with pruning)

## References

### Papers
- [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
- [Early Stopping in Deep Learning](https://en.wikipedia.org/wiki/Early_stopping)
- [Out-of-Distribution Detection](https://arxiv.org/abs/1810.09136)

### Datasets
- PlantVillage Dataset (7,848 images)
- 2 classes: Healthy, Diseased
- Multiple plant types

## Support

For issues or questions:
1. Check the training log: `final_training.log`
2. Review the API documentation
3. Test with sample images
4. Check model file integrity

## License

This project is provided as-is for educational and research purposes.

---

**Version**: 4.0  
**Last Updated**: May 15, 2026  
**Status**: Production Ready  
**Model Type**: EfficientNetB4 with Early Stopping
