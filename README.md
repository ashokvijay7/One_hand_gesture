# ML-Based Sign Language Recognition System

This enhanced version allows you to train your own custom gesture recognition models using machine learning instead of rule-based detection.

## 🚀 **New ML Features**

### **1. Data Collection (`data_collector.py`)**
- **Interactive data collection interface**
- **Collect 100+ samples per gesture** for robust training
- **Real-time landmark extraction** using MediaPipe
- **Save datasets in JSON format** for training
- **Visual feedback** during collection process

### **2. Model Training (`model_trainer.py`)**
- **Neural network architecture** optimized for gesture recognition
- **Automatic data preprocessing** and train/test splitting
- **Training visualization** with accuracy/loss plots
- **Model evaluation** with confusion matrix and classification reports
- **Automatic model saving** with timestamps

### **3. ML-Based Recognition (`ml_gesture_recognizer.py`)**
- **Load trained models** dynamically
- **Real-time ML predictions** with confidence scores
- **Smooth recognition** to reduce flickering
- **Visual confidence indicators** and progress bars

## 📋 **Complete Workflow**

### **Step 1: Collect Training Data**
```bash
python data_collector.py
```
- Select gesture class from dropdown
- Position hand clearly in camera
- Click "Start Collection" 
- Hold gesture steady for 100 samples
- Repeat for all 10 gesture classes
- Save dataset when complete

### **Step 2: Train Your Model**
```bash
python model_trainer.py
```
- Automatically loads your collected dataset
- Trains neural network (typically 50-100 epochs)
- Shows training progress and validation metrics
- Saves trained model in `trained_models/` directory
- Generates performance plots and confusion matrix

### **Step 3: Test Your Model**
```bash
python ml_gesture_recognizer.py
```
- Click "Load Model" to select your trained model
- Real-time gesture recognition with ML predictions
- View confidence scores and gesture predictions
- Compare with rule-based system performance

## 🎯 **Training Tips for Best Results**

### **Data Collection Best Practices:**
- **Consistent lighting** - collect in similar conditions to usage
- **Multiple angles** - vary hand position slightly during collection
- **Clear gestures** - hold each gesture steady and distinct
- **Balanced dataset** - collect equal samples for each class
- **Quality over quantity** - ensure clean, accurate samples

### **Model Training Optimization:**
- **Minimum 50 samples per gesture** (100+ recommended)
- **Monitor validation accuracy** - should be >90% for good performance
- **Early stopping** prevents overfitting
- **Learning rate reduction** improves convergence

## 📊 **Model Architecture**

```
Dense Layer (128 neurons, ReLU) + Dropout(0.3)
Dense Layer (64 neurons, ReLU) + Dropout(0.3)  
Dense Layer (32 neurons, ReLU) + Dropout(0.2)
Output Layer (10 classes, Softmax)
```

- **Input**: 63 features (21 landmarks × 3 coordinates)
- **Output**: 10 gesture classes with confidence scores
- **Optimizer**: Adam with learning rate scheduling
- **Loss**: Categorical crossentropy

## 🔧 **Installation for ML Features**

```bash
pip install -r requirements_ml.txt
```

Additional dependencies:
- TensorFlow 2.13+
- Scikit-learn
- Matplotlib
- Seaborn

## 📈 **Performance Comparison**

| Method | Accuracy | Flexibility | Training Required |
|--------|----------|-------------|-------------------|
| Rule-based | ~80% | Low | No |
| ML-based | ~95%+ | High | Yes |

## 🗂️ **File Structure**

```
sign-language-recognition/
├── main.py                    # Original rule-based system
├── data_collector.py          # ML data collection tool
├── model_trainer.py           # ML model training pipeline
├── ml_gesture_recognizer.py   # ML-based recognition system
├── gesture_data/              # Collected training datasets
├── trained_models/            # Saved ML models
├── requirements_ml.txt        # ML dependencies
└── README_ML.md              # This file
```

## 🎯 **Advantages of ML Approach**

- **Higher accuracy** with proper training data
- **Adaptable to new gestures** without code changes
- **Personalized models** trained on your specific hand patterns
- **Robust to variations** in hand size, orientation, lighting
- **Confidence scoring** for prediction reliability
- **Extensible** - easily add new gesture classes

## 🔍 **Troubleshooting**

**Low accuracy?**
- Collect more training data (100+ samples per gesture)
- Ensure consistent, clear gestures during collection
- Check for balanced dataset across all classes

**Model not loading?**
- Verify model files exist in `trained_models/` directory
- Check that encoder and info files are present
- Ensure TensorFlow version compatibility

**Poor real-time performance?**
- Reduce model complexity if needed
- Ensure good lighting conditions
- Hold gestures steady for better recognition
