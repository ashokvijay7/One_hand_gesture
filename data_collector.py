import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time
import tkinter as tk
from tkinter import ttk, messagebox
import threading
from PIL import Image, ImageTk

class GestureDataCollector:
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
        
        # Data collection variables
        self.current_gesture = "None"
        self.collecting = False
        self.samples_collected = 0
        self.target_samples = 100
        self.collected_data = []
        
        # Create data directory
        self.data_dir = "gesture_data"
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Gesture classes
        self.gesture_classes = [
            "Hello", "Thank_You", "Please", "Yes", "No",
            "Peace", "OK", "Good", "Love", "Stop"
        ]
        
        self.setup_gui()
        
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("Gesture Data Collector")
        self.root.geometry("1000x800")
        self.root.configure(bg='#2c3e50')
        
        # Title
        title_label = tk.Label(
            self.root, 
            text="Gesture Data Collection System", 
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
        
        # Control frame
        control_frame = tk.Frame(main_frame, bg='#34495e', relief='raised', bd=2)
        control_frame.pack(side='right', fill='both', expand=True, padx=10, pady=10)
        
        # Gesture selection
        gesture_label = tk.Label(
            control_frame,
            text="Select Gesture to Collect:",
            font=('Arial', 16, 'bold'),
            bg='#34495e',
            fg='white'
        )
        gesture_label.pack(pady=(20, 10))
        
        self.gesture_var = tk.StringVar(value=self.gesture_classes[0])
        gesture_dropdown = ttk.Combobox(
            control_frame,
            textvariable=self.gesture_var,
            values=self.gesture_classes,
            font=('Arial', 12),
            state='readonly'
        )
        gesture_dropdown.pack(pady=10)
        
        # Sample count
        self.sample_label = tk.Label(
            control_frame,
            text=f"Samples: 0/{self.target_samples}",
            font=('Arial', 14),
            bg='#34495e',
            fg='white'
        )
        self.sample_label.pack(pady=10)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            control_frame,
            length=300,
            mode='determinate'
        )
        self.progress.pack(pady=10)
        
        # Control buttons
        button_frame = tk.Frame(control_frame, bg='#34495e')
        button_frame.pack(pady=20)
        
        self.collect_button = tk.Button(
            button_frame,
            text="Start Collection",
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            command=self.toggle_collection,
            width=15
        )
        self.collect_button.pack(pady=5)
        
        save_button = tk.Button(
            button_frame,
            text="Save Dataset",
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white',
            command=self.save_dataset,
            width=15
        )
        save_button.pack(pady=5)
        
        clear_button = tk.Button(
            button_frame,
            text="Clear Data",
            font=('Arial', 12, 'bold'),
            bg='#e74c3c',
            fg='white',
            command=self.clear_data,
            width=15
        )
        clear_button.pack(pady=5)
        
        # Instructions
        instructions = tk.Label(
            control_frame,
            text="Instructions:\n1. Select gesture class\n2. Position hand clearly\n3. Click Start Collection\n4. Hold gesture steady\n5. Save when done",
            font=('Arial', 10),
            bg='#34495e',
            fg='#bdc3c7',
            justify='left'
        )
        instructions.pack(pady=(20, 10))
        
        # Dataset info
        self.dataset_info = tk.Label(
            control_frame,
            text="Dataset: Empty",
            font=('Arial', 10),
            bg='#34495e',
            fg='#95a5a6'
        )
        self.dataset_info.pack(pady=10)
        
        # Start camera thread
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()
        
    def extract_landmarks(self, landmarks):
        """Extract normalized landmark coordinates"""
        if not landmarks:
            return None
            
        coords = []
        for lm in landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords)
    
    def toggle_collection(self):
        """Toggle data collection on/off"""
        if not self.collecting:
            self.collecting = True
            self.samples_collected = 0
            self.current_gesture = self.gesture_var.get()
            self.collect_button.configure(text="Stop Collection", bg='#e74c3c')
            self.progress['value'] = 0
        else:
            self.collecting = False
            self.collect_button.configure(text="Start Collection", bg='#27ae60')
    
    def save_dataset(self):
        """Save collected data to file"""
        if not self.collected_data:
            messagebox.showwarning("Warning", "No data to save!")
            return
            
        # Create filename with timestamp
        timestamp = int(time.time())
        filename = f"{self.data_dir}/gesture_dataset_{timestamp}.json"
        
        # Prepare data for saving
        dataset = {
            'data': self.collected_data,
            'classes': self.gesture_classes,
            'timestamp': timestamp,
            'total_samples': len(self.collected_data)
        }
        
        # Save to JSON
        with open(filename, 'w') as f:
            json.dump(dataset, f, indent=2)
            
        messagebox.showinfo("Success", f"Dataset saved to {filename}")
        self.update_dataset_info()
    
    def clear_data(self):
        """Clear all collected data"""
        if messagebox.askyesno("Confirm", "Clear all collected data?"):
            self.collected_data = []
            self.samples_collected = 0
            self.progress['value'] = 0
            self.sample_label.configure(text=f"Samples: 0/{self.target_samples}")
            self.update_dataset_info()
    
    def update_dataset_info(self):
        """Update dataset information display"""
        total_samples = len(self.collected_data)
        if total_samples > 0:
            # Count samples per class
            class_counts = {}
            for sample in self.collected_data:
                gesture = sample['gesture']
                class_counts[gesture] = class_counts.get(gesture, 0) + 1
            
            info_text = f"Dataset: {total_samples} samples\n"
            for gesture, count in class_counts.items():
                info_text += f"{gesture}: {count}\n"
        else:
            info_text = "Dataset: Empty"
            
        self.dataset_info.configure(text=info_text)
    
    def camera_loop(self):
        """Main camera processing loop"""
        collection_interval = 0.1  # Collect every 100ms when collecting
        last_collection_time = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.hands.process(frame_rgb)
            
            # Draw hand landmarks and collect data
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    # Collect data if collecting is enabled
                    current_time = time.time()
                    if (self.collecting and 
                        current_time - last_collection_time > collection_interval and
                        self.samples_collected < self.target_samples):
                        
                        landmarks_data = self.extract_landmarks(hand_landmarks)
                        if landmarks_data is not None:
                            sample = {
                                'landmarks': landmarks_data.tolist(),
                                'gesture': self.current_gesture,
                                'timestamp': current_time
                            }
                            self.collected_data.append(sample)
                            self.samples_collected += 1
                            last_collection_time = current_time
                            
                            # Update UI
                            self.sample_label.configure(
                                text=f"Samples: {self.samples_collected}/{self.target_samples}"
                            )
                            self.progress['value'] = (self.samples_collected / self.target_samples) * 100
                            
                            # Stop collection when target reached
                            if self.samples_collected >= self.target_samples:
                                self.collecting = False
                                self.collect_button.configure(text="Start Collection", bg='#27ae60')
                                messagebox.showinfo("Complete", f"Collected {self.target_samples} samples for {self.current_gesture}!")
            
            # Add collection indicator
            if self.collecting:
                cv2.circle(frame, (50, 50), 20, (0, 255, 0), -1)
                cv2.putText(frame, "COLLECTING", (80, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Convert frame for tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            frame_pil = frame_pil.resize((480, 360))
            frame_tk = ImageTk.PhotoImage(frame_pil)
            
            # Update GUI
            self.video_label.configure(image=frame_tk)
            self.video_label.image = frame_tk
            
            time.sleep(0.03)  # ~30 FPS
    
    def run(self):
        """Start the application"""
        try:
            self.root.mainloop()
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = GestureDataCollector()
    collector.run()
