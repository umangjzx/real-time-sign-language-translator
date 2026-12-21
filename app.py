from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
import base64
import io
from PIL import Image
import json
import os
from datetime import datetime
import sqlite3
from threading import Lock

app = Flask(__name__)
CORS(app)

# Global variables
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Database setup
DB_LOCK = Lock()
DATABASE = 'sign_language.db'

def init_database():
    """Initialize SQLite database for storing chat history"""
    with DB_LOCK:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                text TEXT,
                confidence REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
        conn.close()

# PyTorch Model for ASL Recognition
class ASLModel(nn.Module):
    def __init__(self, input_size=63, hidden_size=128, num_classes=26, num_layers=2):
        super(ASLModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, 64)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, 32)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(32, num_classes)
        
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        out = out[:, -1, :]
        
        # Fully connected layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout1(out)
        
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout2(out)
        
        out = self.fc3(out)
        out = self.softmax(out)
        
        return out

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ASLModel().to(device)

# Load pre-trained weights if available
try:
    model.load_state_dict(torch.load('asl_model.pth', map_location=device))
    print("Loaded pre-trained model")
except:
    print("No pre-trained model found, using random weights")

model.eval()

# ASL alphabet mapping
ALPHABET = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

def extract_hand_landmarks(image):
    """Extract hand landmarks from image using MediaPipe"""
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_image)
    
    if results.multi_hand_landmarks:
        landmarks = []
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
        
        # Pad or truncate to 63 features (21 landmarks * 3 coordinates)
        if len(landmarks) < 63:
            landmarks.extend([0.0] * (63 - len(landmarks)))
        elif len(landmarks) > 63:
            landmarks = landmarks[:63]
            
        return np.array(landmarks, dtype=np.float32), results.multi_hand_landmarks
    
    return None, None

def predict_sign(landmarks):
    """Predict ASL sign from landmarks using PyTorch model"""
    if landmarks is None:
        return None, 0.0
    
    # Prepare input for model
    landmarks_tensor = torch.FloatTensor(landmarks).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(landmarks_tensor)
        probabilities = outputs.cpu().numpy()[0]
        predicted_class = np.argmax(probabilities)
        confidence = float(probabilities[predicted_class])
    
    return ALPHABET[predicted_class], confidence

def draw_landmarks(image, hand_landmarks):
    """Draw hand landmarks on image"""
    if hand_landmarks:
        for landmarks in hand_landmarks:
            mp_drawing.draw_landmarks(image, landmarks, mp_hands.HAND_CONNECTIONS)
    return image

@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('.', 'index.html')

@app.route('/api/detect', methods=['POST'])
def detect_sign():
    """Main API endpoint for sign detection"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
            
        # Decode base64 image
        image_data = base64.b64decode(data['image'].split(',')[1])
        image = Image.open(io.BytesIO(image_data))
        image_array = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_array.shape) == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
        # Extract landmarks
        landmarks, hand_landmarks = extract_hand_landmarks(image_array)
        
        if landmarks is not None:
            # Predict sign
            predicted_sign, confidence = predict_sign(landmarks)
            
            # Draw landmarks on image
            annotated_image = draw_landmarks(image_array.copy(), hand_landmarks)
            
            # Convert back to base64
            _, buffer = cv2.imencode('.jpg', annotated_image)
            annotated_b64 = base64.b64encode(buffer).decode('utf-8')
            
            response = {
                'success': True,
                'prediction': predicted_sign,
                'confidence': confidence,
                'landmarks_detected': True,
                'annotated_image': f"data:image/jpeg;base64,{annotated_b64}"
            }
            
        else:
            response = {
                'success': True,
                'prediction': None,
                'confidence': 0.0,
                'landmarks_detected': False,
                'message': 'No hand detected'
            }
            
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/save_chat', methods=['POST'])
def save_chat():
    """Save chat message to database"""
    try:
        data = request.get_json()
        session_id = data.get('session_id', 'default')
        text = data.get('text', '')
        confidence = data.get('confidence', 0.0)
        
        with DB_LOCK:
            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO chat_history (session_id, text, confidence) VALUES (?, ?, ?)',
                (session_id, text, confidence)
            )
            conn.commit()
            conn.close()
        
        return jsonify({'success': True})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get_chat_history', methods=['GET'])
def get_chat_history():
    """Retrieve chat history from database"""
    try:
        session_id = request.args.get('session_id', 'default')
        
        with DB_LOCK:
            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()
            cursor.execute(
                'SELECT text, confidence, timestamp FROM chat_history WHERE session_id = ? ORDER BY timestamp DESC LIMIT 50',
                (session_id,)
            )
            results = cursor.fetchall()
            conn.close()
        
        history = []
        for row in results:
            history.append({
                'text': row[0],
                'confidence': row[1],
                'timestamp': row[2]
            })
        
        return jsonify({'success': True, 'history': history})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/train_model', methods=['POST'])
def train_model():
    """Endpoint for training the model with new data"""
    try:
        # This would be implemented for continuous learning
        # For now, return a placeholder response
        return jsonify({
            'success': True,
            'message': 'Training endpoint ready for implementation'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_info', methods=['GET'])
def model_info():
    """Get information about the current model"""
    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        info = {
            'device': str(device),
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_architecture': 'LSTM + FC',
            'input_features': 63,
            'output_classes': len(ALPHABET),
            'alphabet': ALPHABET
        }
        
        return jsonify({'success': True, 'model_info': info})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'services': {
            'mediapipe': True,
            'pytorch': True,
            'opencv': True,
            'database': os.path.exists(DATABASE)
        }
    })

if __name__ == '__main__':
    # Initialize database
    init_database()
    
    # Start the Flask application
    print("Starting Sign Language Detection Server...")
    print(f"Model device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Debug mode exposes an interactive debugger: opt in with FLASK_DEBUG=1, and listen on localhost unless HOST says otherwise.
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', 5000)),
            debug=os.environ.get('FLASK_DEBUG', '0') == '1')
