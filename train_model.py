import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import mediapipe as mp
import os
import json
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.7
)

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
        
        return out

class ASLDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        self.label_to_idx = {}
        
        # Create label mapping
        alphabet = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                   'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
        
        for idx, letter in enumerate(alphabet):
            self.label_to_idx[letter] = idx
            
        self._load_data()
        
    def _load_data(self):
        """Load image data and extract landmarks"""
        logger.info("Loading dataset...")
        
        for letter in os.listdir(self.data_dir):
            letter_path = os.path.join(self.data_dir, letter)
            if not os.path.isdir(letter_path):
                continue
                
            if letter not in self.label_to_idx:
                continue
                
            logger.info(f"Processing letter: {letter}")
            
            for image_file in tqdm(os.listdir(letter_path)):
                if not image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                    
                image_path = os.path.join(letter_path, image_file)
                landmarks = self._extract_landmarks(image_path)
                
                if landmarks is not None:
                    self.samples.append(landmarks)
                    self.labels.append(self.label_to_idx[letter])
        
        logger.info(f"Loaded {len(self.samples)} samples")
        
    def _extract_landmarks(self, image_path):
        """Extract hand landmarks from image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
                
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)
            
            if results.multi_hand_landmarks:
                landmarks = []
                for lm in results.multi_hand_landmarks[0].landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                
                # Ensure we have exactly 63 features
                if len(landmarks) == 63:
                    return np.array(landmarks, dtype=np.float32)
                    
        except Exception as e:
            logger.warning(f"Error processing {image_path}: {e}")
            
        return None
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        landmarks = torch.FloatTensor(self.samples[idx]).unsqueeze(0)  # Add sequence dimension
        label = torch.LongTensor([self.labels[idx]])
        return landmarks, label

def train_model(model, train_loader, val_loader, num_epochs=100, learning_rate=0.001):
    """Train the ASL model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
    
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_accuracy = 0.0
    
    logger.info("Starting training...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')):
            data, target = data.to(device), target.to(device).squeeze()
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device).squeeze()
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        
        # Calculate metrics
        train_accuracy = 100. * train_correct / train_total
        val_accuracy = 100. * val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)
        
        scheduler.step(avg_val_loss)
        
        logger.info(f'Epoch {epoch+1}/{num_epochs}:')
        logger.info(f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        logger.info(f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
        
        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), 'asl_model.pth')
            logger.info(f'New best model saved with validation accuracy: {val_accuracy:.2f}%')
    
    return train_losses, val_losses, train_accuracies, val_accuracies

def evaluate_model(model, test_loader, device):
    """Evaluate the trained model"""
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device).squeeze()
            output = model(data)
            _, predicted = torch.max(output, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    accuracy = accuracy_score(all_targets, all_predictions)
    
    # Generate classification report
    alphabet = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    report = classification_report(all_targets, all_predictions, target_names=alphabet)
    
    # Create confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    return accuracy, report, cm, all_predictions, all_targets

def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    ax1.plot(train_losses, label='Training Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracies
    ax2.plot(train_accuracies, label='Training Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(cm, class_names):
    """Plot confusion matrix"""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_synthetic_data():
    """Create synthetic training data for demonstration"""
    logger.info("Creating synthetic training data...")
    
    # Create directories
    os.makedirs('synthetic_data', exist_ok=True)
    
    alphabet = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    samples_per_class = 100
    features = []
    labels = []
    
    for i, letter in enumerate(alphabet):
        for _ in range(samples_per_class):
            # Generate synthetic hand landmarks (63 features)
            # Add some class-specific patterns
            base_pattern = np.random.normal(0.5, 0.1, 63)
            class_variation = np.random.normal(i * 0.02, 0.05, 63)
            landmarks = base_pattern + class_variation
            landmarks = np.clip(landmarks, 0, 1)  # Ensure values are in [0, 1]
            
            features.append(landmarks)
            labels.append(i)
    
    return np.array(features), np.array(labels)

def main():
    """Main training function"""
    # Configuration
    batch_size = 32
    num_epochs = 50
    learning_rate = 0.001
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Check if real dataset exists, otherwise create synthetic data
    data_dir = 'asl_dataset'
    if not os.path.exists(data_dir):
        logger.info("Real dataset not found, creating synthetic data...")
        features, labels = create_synthetic_data()
        
        # Split the data
        X_train, X_temp, y_train, y_temp = train_test_split(
            features, labels, test_size=0.3, random_state=42, stratify=labels
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        # Create custom datasets
        class SyntheticDataset(Dataset):
            def __init__(self, features, labels):
                self.features = torch.FloatTensor(features).unsqueeze(1)  # Add sequence dimension
                self.labels = torch.LongTensor(labels)
            
            def __len__(self):
                return len(self.features)
            
            def __getitem__(self, idx):
                return self.features[idx], self.labels[idx]
        
        train_dataset = SyntheticDataset(X_train, y_train)
        val_dataset = SyntheticDataset(X_val, y_val)
        test_dataset = SyntheticDataset(X_test, y_test)
        
    else:
        # Load real dataset
        logger.info("Loading real dataset...")
        full_dataset = ASLDataset(data_dir)
        
        # Split dataset
        train_size = int(0.7 * len(full_dataset))
        val_size = int(0.15 * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size]
        )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Initialize model
    model = ASLModel()
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params}")
    
    # Train model
    train_losses, val_losses, train_accuracies, val_accuracies = train_model(
        model, train_loader, val_loader, num_epochs, learning_rate
    )
    
    # Plot training history
    plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
    
    # Load best model for evaluation
    model.load_state_dict(torch.load('asl_model.pth'))
    model = model.to(device)
    
    # Evaluate on test set
    test_accuracy, classification_rep, confusion_mat, predictions, targets = evaluate_model(
        model, test_loader, device
    )
    
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    logger.info("Classification Report:")
    logger.info(classification_rep)
    
    # Plot confusion matrix
    alphabet = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
               'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    plot_confusion_matrix(confusion_mat, alphabet)
    
    # Save training results
    results = {
        'test_accuracy': test_accuracy,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'model_parameters': total_params
    }
    
    with open('training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("Training completed successfully!")
    logger.info("Model saved as 'asl_model.pth'")
    logger.info("Training results saved as 'training_results.json'")

if __name__ == "__main__":
    main()