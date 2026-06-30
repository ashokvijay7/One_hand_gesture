import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow import keras
import pickle
import json
import os
import time

class MLGestureRecognizer:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # ML Model variables
        self.model = None
        self.label_encoder = None
        self.model_loaded = False
        
        # Recognition variables
        self.current_gesture = "No model loaded"
        self.gesture_confidence = 0.0
        self.gesture_history = []
        
        self.setup_gui()
        
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("ML-Based Sign Language Recognition")
        self.root.geometry("1000x800")
        self.root.configure(bg='#2c3e50')
        
        # Title
        title_label = tk.Label(
            self.root, 
            text="ML-Based Sign Language Recognition", 
            font=('Arial', 24, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=10)
        
        # Main frame
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(expand=True, fill='both', padx=20, pady=10)
        
        # Camera frame
        camera_frame = tk.Frame(main_frame, bg='#34495e', relief='raised', bd=2)
        camera_frame.pack(side='left', padx=10, pady=10)
        
        self.video_label = tk.Label(camera_frame, bg='black')
        self.video_label.pack(padx=10, pady=10)
        
        # Info frame
        info_frame = tk.Frame(main_frame, bg='#34495e', relief='raised', bd=2)
        info_frame.pack(side='right', fill='both', expand=True, padx=10, pady=10)
        
        # Model controls
        model_frame = tk.Frame(info_frame, bg='#34495e')
        model_frame.pack(pady=(20, 10), fill='x')
        
        load_model_btn = tk.Button(
            model_frame,
            text="Load Model",
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white',
            command=self.load_model_dialog,
            width=15
        )
        load_model_btn.pack(side='left', padx=5)
        
        self.model_status = tk.Label(
            model_frame,
            text="No model loaded",
            font=('Arial', 10),
            bg='#34495e',
            fg='#e74c3c'
        )
        self.model_status.pack(side='left', padx=10)
        
        # Current gesture display
        gesture_title = tk.Label(
            info_frame,
            text="Current Gesture:",
            font=('Arial', 18, 'bold'),
            bg='#34495e',
            fg='white'
        )
        gesture_title.pack(pady=(20, 10))
        
        self.gesture_label = tk.Label(
            info_frame,
            text=self.current_gesture,
            font=('Arial', 24, 'bold'),
            bg='#34495e',
            fg='#e74c3c',
            wraplength=300
        )
        self.gesture_label.pack(pady=10)
        
        # Confidence display
        confidence_title = tk.Label(
            info_frame,
            text="Confidence:",
            font=('Arial', 14),
            bg='#34495e',
            fg='white'
        )
        confidence_title.pack(pady=(20, 5))
        
        self.confidence_label = tk.Label(
            info_frame,
            text="0%",
            font=('Arial', 16, 'bold'),
            bg='#34495e',
            fg='#3498db'
        )
        self.confidence_label.pack()
        
        # Confidence bar
        self.confidence_bar = ttk.Progressbar(
            info_frame,
            length=250,
            mode='determinate'
        )
        self.confidence_bar.pack(pady=10)
        
        # Model info
        self.model_info = tk.Label(
            info_frame,
            text="Load a trained model to start recognition",
            font=('Arial', 10),
            bg='#34495e',
            fg='#95a5a6',
            wraplength=300,
            justify='center'
        )
        self.model_info.pack(pady=(20, 10))
        
        # Instructions
        instructions = tk.Label(
            info_frame,
            text="Instructions:\n1. Load a trained model\n2. Show hand to camera\n3. Make clear gestures\n4. View real-time predictions",
            font=('Arial', 10),
            bg='#34495e',
            fg='#bdc3c7',
            justify='left'
        )
        instructions.pack(pady=(20, 10))
        
        # Start camera thread
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()
        
    def load_model_dialog(self):
        """Open dialog to load a trained model"""
        models_dir = "trained_models"
        if not os.path.exists(models_dir):
            messagebox.showerror("Error", "No trained_models directory found!")
            return
        
        # Get available models
        model_files = [f[:-3] for f in os.listdir(models_dir) if f.endswith('.h5')]
        
        if not model_files:
            messagebox.showerror("Error", "No trained models found!\nPlease train a model first using model_trainer.py")
            return
        
        # Create selection dialog
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Model")
        dialog.geometry("400x300")
        dialog.configure(bg='#34495e')
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(
            dialog,
            text="Select a trained model:",
            font=('Arial', 14, 'bold'),
            bg='#34495e',
            fg='white'
        ).pack(pady=20)
        
        # Model listbox
        listbox = tk.Listbox(
            dialog,
            font=('Arial', 12),
            height=8
        )
        listbox.pack(pady=10, padx=20, fill='both', expand=True)
        
        for model in model_files:
            listbox.insert(tk.END, model)
        
        # Buttons
        button_frame = tk.Frame(dialog, bg='#34495e')
        button_frame.pack(pady=10)
        
        def load_selected():
            selection = listbox.curselection()
            if selection:
                model_name = model_files[selection[0]]
                self.load_model(model_name)
                dialog.destroy()
        
        tk.Button(
            button_frame,
            text="Load",
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            command=load_selected,
            width=10
        ).pack(side='left', padx=5)
        
        tk.Button(
            button_frame,
            text="Cancel",
            font=('Arial', 12, 'bold'),
            bg='#e74c3c',
            fg='white',
            command=dialog.destroy,
            width=10
        ).pack(side='left', padx=5)
    
    def load_model(self, model_name):
        """Load a trained model and label encoder"""
        try:
            models_dir = "trained_models"
            model_path = f"{models_dir}/{model_name}.h5"
            encoder_path = f"{models_dir}/{model_name}_encoder.pkl"
            info_path = f"{models_dir}/{model_name}_info.json"
            
            # Load model
            self.model = keras.models.load_model(model_path)
            
            # Load label encoder
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            # Load model info
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    model_info = json.load(f)
                    
                info_text = f"Model: {model_name}\n"
                info_text += f"Classes: {len(model_info['classes'])}\n"
                info_text += f"Gestures: {', '.join(model_info['classes'])}"
                
                self.model_info.configure(text=info_text)
            
            self.model_loaded = True
            self.model_status.configure(text="Model loaded", fg='#27ae60')
            self.current_gesture = "Ready for recognition"
            
            messagebox.showinfo("Success", f"Model '{model_name}' loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.model_loaded = False
    
    def extract_landmarks(self, landmarks):
        """Extract normalized landmark coordinates"""
        if not landmarks:
            return None
            
        coords = []
        for lm in landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords)
    
    def predict_gesture(self, landmarks):
        """Predict gesture using the loaded ML model"""
        if not self.model_loaded or self.model is None:
            return "No model loaded", 0.0
        
        try:
            # Extract and preprocess landmarks
            landmarks_data = self.extract_landmarks(landmarks)
            if landmarks_data is None:
                return "No hand detected", 0.0
            
            # Reshape for prediction
            landmarks_data = landmarks_data.reshape(1, -1).astype('float32')
            
            # Predict
            prediction = self.model.predict(landmarks_data, verbose=0)
            predicted_class_idx = np.argmax(prediction)
            confidence = prediction[0][predicted_class_idx]
            
            # Get class name
            gesture_name = self.label_encoder.classes_[predicted_class_idx]
            
            return gesture_name, confidence
            
        except Exception as e:
            return f"Prediction error: {str(e)}", 0.0
    
    def smooth_gesture_recognition(self, gesture, confidence):
        """Smooth gesture recognition to avoid flickering"""
        current_time = time.time()
        
        # Add to history
        self.gesture_history.append((gesture, confidence, current_time))
        
        # Keep only recent history (last 1 second)
        self.gesture_history = [
            (g, c, t) for g, c, t in self.gesture_history 
            if current_time - t < 1.0
        ]
        
        # If we have enough consistent readings
        if len(self.gesture_history) >= 5:
            recent_gestures = [g for g, c, t in self.gesture_history[-5:]]
            recent_confidences = [c for g, c, t in self.gesture_history[-5:]]
            
            # Check if most recent gestures are the same
            most_common = max(set(recent_gestures), key=recent_gestures.count)
            if recent_gestures.count(most_common) >= 3:
                avg_confidence = np.mean([c for g, c, t in self.gesture_history[-5:] if g == most_common])
                return most_common, avg_confidence
        
        return gesture, confidence
    
    def camera_loop(self):
        """Main camera processing loop"""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.hands.process(frame_rgb)
            
            # Draw hand landmarks and predict gesture
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    # Predict gesture using ML model
                    gesture, confidence = self.predict_gesture(hand_landmarks)
                    gesture, confidence = self.smooth_gesture_recognition(gesture, confidence)
                    
                    self.current_gesture = gesture
                    self.gesture_confidence = confidence
            else:
                if self.model_loaded:
                    self.current_gesture = "No hand detected"
                else:
                    self.current_gesture = "No model loaded"
                self.gesture_confidence = 0.0
            
            # Add model status indicator
            if self.model_loaded:
                cv2.circle(frame, (30, 30), 15, (0, 255, 0), -1)
                cv2.putText(frame, "ML", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
                cv2.putText(frame, "NO", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Convert frame for tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            frame_pil = frame_pil.resize((480, 360))
            frame_tk = ImageTk.PhotoImage(frame_pil)
            
            # Update GUI
            self.video_label.configure(image=frame_tk)
            self.video_label.image = frame_tk
            
            self.gesture_label.configure(text=self.current_gesture)
            confidence_percent = self.gesture_confidence * 100
            self.confidence_label.configure(text=f"{confidence_percent:.1f}%")
            self.confidence_bar['value'] = confidence_percent
            
            time.sleep(0.03)  # ~30 FPS
    
    def run(self):
        """Start the application"""
        try:
            self.root.mainloop()
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    app = MLGestureRecognizer()
    app.run()
