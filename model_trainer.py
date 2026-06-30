import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
from datetime import datetime

class GestureModelTrainer:
    def __init__(self):
        self.model = None
        self.label_encoder = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.history = None
        
        # Create models directory
        self.models_dir = "trained_models"
        os.makedirs(self.models_dir, exist_ok=True)
        
    def load_dataset(self, dataset_path):
        """Load dataset from JSON file"""
        print(f"Loading dataset from {dataset_path}...")
        
        with open(dataset_path, 'r') as f:
            dataset = json.load(f)
        
        # Extract features and labels
        X = []
        y = []
        
        for sample in dataset['data']:
            X.append(sample['landmarks'])
            y.append(sample['gesture'])
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Loaded {len(X)} samples with {X.shape[1]} features")
        print(f"Classes: {np.unique(y)}")
        
        return X, y, dataset['classes']
    
    def preprocess_data(self, X, y, test_size=0.2, random_state=42):
        """Preprocess the data for training"""
        print("Preprocessing data...")
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        # Normalize features
        self.X_train = self.X_train.astype('float32')
        self.X_test = self.X_test.astype('float32')
        
        # Convert labels to categorical
        num_classes = len(self.label_encoder.classes_)
        self.y_train = keras.utils.to_categorical(self.y_train, num_classes)
        self.y_test = keras.utils.to_categorical(self.y_test, num_classes)
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"Number of classes: {num_classes}")
        
        return num_classes
    
    def create_model(self, input_shape, num_classes):
        """Create a neural network model for gesture recognition"""
        print("Creating model architecture...")
        
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', input_shape=(input_shape,)),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Model architecture:")
        model.summary()
        
        self.model = model
        return model
    
    def train_model(self, epochs=100, batch_size=32, validation_split=0.2):
        """Train the gesture recognition model"""
        print(f"Training model for {epochs} epochs...")
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=10,
            min_lr=0.0001
        )
        
        # Train the model
        self.history = self.model.fit(
            self.X_train, self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        print("Evaluating model...")
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(self.y_test, axis=1)
        
        # Classification report
        class_names = self.label_encoder.classes_
        print("\nClassification Report:")
        print(classification_report(y_true_classes, y_pred_classes, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        return test_accuracy, test_loss, cm, class_names
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{self.models_dir}/training_history.png")
        plt.show()
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(f"{self.models_dir}/confusion_matrix.png")
        plt.show()
    
    def save_model(self, model_name=None):
        """Save the trained model and label encoder"""
        if self.model is None:
            print("No model to save!")
            return
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"gesture_model_{timestamp}"
        
        # Save model
        model_path = f"{self.models_dir}/{model_name}.h5"
        self.model.save(model_path)
        
        # Save label encoder
        encoder_path = f"{self.models_dir}/{model_name}_encoder.pkl"
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save model info
        info = {
            'model_name': model_name,
            'classes': self.label_encoder.classes_.tolist(),
            'input_shape': self.X_train.shape[1],
            'num_classes': len(self.label_encoder.classes_),
            'timestamp': datetime.now().isoformat()
        }
        
        info_path = f"{self.models_dir}/{model_name}_info.json"
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"Model saved as: {model_path}")
        print(f"Label encoder saved as: {encoder_path}")
        print(f"Model info saved as: {info_path}")
        
        return model_path, encoder_path, info_path
    
    def load_model(self, model_name):
        """Load a trained model and label encoder"""
        model_path = f"{self.models_dir}/{model_name}.h5"
        encoder_path = f"{self.models_dir}/{model_name}_encoder.pkl"
        
        # Load model
        self.model = keras.models.load_model(model_path)
        
        # Load label encoder
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        print(f"Model loaded from: {model_path}")
        print(f"Label encoder loaded from: {encoder_path}")
        
        return self.model, self.label_encoder
    
    def predict_gesture(self, landmarks):
        """Predict gesture from landmarks"""
        if self.model is None or self.label_encoder is None:
            print("Model not loaded!")
            return None, 0.0
        
        # Preprocess input
        landmarks = np.array(landmarks).reshape(1, -1).astype('float32')
        
        # Predict
        prediction = self.model.predict(landmarks, verbose=0)
        predicted_class_idx = np.argmax(prediction)
        confidence = prediction[0][predicted_class_idx]
        
        # Get class name
        gesture_name = self.label_encoder.classes_[predicted_class_idx]
        
        return gesture_name, confidence

def main():
    """Main training pipeline"""
    trainer = GestureModelTrainer()
    
    # Load dataset (you need to specify the path to your dataset)
    dataset_files = [f for f in os.listdir("gesture_data") if f.endswith('.json')]
    
    if not dataset_files:
        print("No dataset files found in gesture_data directory!")
        print("Please run data_collector.py first to collect training data.")
        return
    
    # Use the most recent dataset
    dataset_path = f"gesture_data/{sorted(dataset_files)[-1]}"
    print(f"Using dataset: {dataset_path}")
    
    # Load and preprocess data
    X, y, classes = trainer.load_dataset(dataset_path)
    num_classes = trainer.preprocess_data(X, y)
    
    # Create and train model
    model = trainer.create_model(X.shape[1], num_classes)
    history = trainer.train_model(epochs=100, batch_size=32)
    
    # Evaluate model
    accuracy, loss, cm, class_names = trainer.evaluate_model()
    
    # Plot results
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(cm, class_names)
    
    # Save model
    model_paths = trainer.save_model()
    
    print(f"\nTraining completed!")
    print(f"Final test accuracy: {accuracy:.4f}")
    print(f"Model saved to: {model_paths[0]}")

if __name__ == "__main__":
    main()
