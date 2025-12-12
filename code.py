import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
import time
import psutil
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

# Configuration
IMG_SIZE = 64  # Reduced size for faster processing
DATASET_PATH = 'path/to/your/cats_dogs_dataset'  # Update this path
SAMPLE_SIZE = 1000  # Number of images to use (500 cats + 500 dogs)

class MemoryMonitor:
    """Monitor memory usage"""
    def __init__(self):
        self.process = psutil.Process()
        self.start_memory = 0
    
    def start(self):
        self.start_memory = self.process.memory_info().rss / 1024  # KB
    
    def get_usage(self):
        current_memory = self.process.memory_info().rss / 1024  # KB
        return current_memory - self.start_memory

def load_dataset(path, img_size=IMG_SIZE, sample_size=SAMPLE_SIZE):
    """Load and preprocess images"""
    print("Loading dataset...")
    images = []
    labels = []
    
    # Assuming structure: path/cats/*.jpg and path/dogs/*.jpg
    # Or path/train/cats/*.jpg and path/train/dogs/*.jpg
    
    categories = ['cats', 'dogs']
    samples_per_category = sample_size // 2
    
    for idx, category in enumerate(categories):
        # Try different possible paths
        possible_paths = [
            os.path.join(path, category),
            os.path.join(path, 'train', category),
            os.path.join(path, category.rstrip('s'))  # 'cat' and 'dog'
        ]
        
        cat_path = None
        for p in possible_paths:
            if os.path.exists(p):
                cat_path = p
                break
        
        if cat_path is None:
            print(f"Warning: Could not find path for {category}")
            continue
        
        files = os.listdir(cat_path)[:samples_per_category]
        
        for file in files:
            try:
                img_path = os.path.join(cat_path, file)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (img_size, img_size))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img)
                    labels.append(idx)
            except Exception as e:
                print(f"Error loading {file}: {e}")
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"Loaded {len(images)} images")
    return images, labels

def preprocess_for_ml(X):
    """Preprocess images for traditional ML algorithms"""
    # Flatten and normalize
    X_flat = X.reshape(X.shape[0], -1)
    X_norm = X_flat / 255.0
    return X_norm

def preprocess_for_dl(X):
    """Preprocess images for deep learning"""
    X_norm = X.astype('float32') / 255.0
    return X_norm

# ==================== 1. KNN ====================
def train_knn(X_train, y_train, X_test, y_test):
    """Train and evaluate KNN classifier"""
    print("\n" + "="*50)
    print("1. K-Nearest Neighbors (KNN)")
    print("="*50)
    
    mem_monitor = MemoryMonitor()
    mem_monitor.start()
    
    # Preprocess data
    X_train_flat = preprocess_for_ml(X_train)
    X_test_flat = preprocess_for_ml(X_test)
    
    # Train KNN
    start_time = time.time()
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    knn.fit(X_train_flat, y_train)
    training_time = time.time() - start_time
    
    # Predict
    y_pred = knn.predict(X_test_flat)
    accuracy = accuracy_score(y_test, y_pred) * 100
    
    memory_used = mem_monitor.get_usage()
    
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Memory Used: {memory_used:.2f} KB")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    return accuracy, training_time, memory_used

# ==================== 2. SVM ====================
def train_svm(X_train, y_train, X_test, y_test):
    """Train and evaluate SVM classifier"""
    print("\n" + "="*50)
    print("2. Support Vector Machine (SVM)")
    print("="*50)
    
    mem_monitor = MemoryMonitor()
    mem_monitor.start()
    
    # Preprocess data
    X_train_flat = preprocess_for_ml(X_train)
    X_test_flat = preprocess_for_ml(X_test)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_test_scaled = scaler.transform(X_test_flat)
    
    # Train SVM
    start_time = time.time()
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time
    
    # Predict
    y_pred = svm.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred) * 100
    
    memory_used = mem_monitor.get_usage()
    
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Memory Used: {memory_used:.2f} KB")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
    
    return accuracy, training_time, memory_used

# ==================== 3. Deep Learning (CNN) ====================
def train_cnn(X_train, y_train, X_test, y_test):
    """Train and evaluate custom CNN"""
    print("\n" + "="*50)
    print("3. Deep Learning (Custom CNN)")
    print("="*50)
    
    mem_monitor = MemoryMonitor()
    mem_monitor.start()
    
    # Preprocess data
    X_train_norm = preprocess_for_dl(X_train)
    X_test_norm = preprocess_for_dl(X_test)
    
    # Build CNN model
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    # Train model
    start_time = time.time()
    history = model.fit(X_train_norm, y_train,
                       epochs=10,
                       batch_size=32,
                       validation_split=0.2,
                       verbose=0)
    training_time = time.time() - start_time
    
    # Evaluate
    _, accuracy = model.evaluate(X_test_norm, y_test, verbose=0)
    accuracy *= 100
    
    memory_used = mem_monitor.get_usage()
    
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Memory Used: {memory_used:.2f} KB")
    
    return accuracy, training_time, memory_used

# ==================== 4. Transfer Learning ====================
def train_transfer_learning(X_train, y_train, X_test, y_test):
    """Train and evaluate transfer learning model"""
    print("\n" + "="*50)
    print("4. Transfer Learning (MobileNetV2)")
    print("="*50)
    
    mem_monitor = MemoryMonitor()
    mem_monitor.start()
    
    # Preprocess data
    X_train_norm = preprocess_for_dl(X_train)
    X_test_norm = preprocess_for_dl(X_test)
    
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                             include_top=False,
                             weights='imagenet')
    base_model.trainable = False  # Freeze base model
    
    # Build model
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    # Train model
    start_time = time.time()
    history = model.fit(X_train_norm, y_train,
                       epochs=5,
                       batch_size=32,
                       validation_split=0.2,
                       verbose=0)
    training_time = time.time() - start_time
    
    # Evaluate
    _, accuracy = model.evaluate(X_test_norm, y_test, verbose=0)
    accuracy *= 100
    
    memory_used = mem_monitor.get_usage()
    
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Memory Used: {memory_used:.2f} KB")
    
    return accuracy, training_time, memory_used

# ==================== Main Execution ====================
def main():
    print("="*70)
    print("CATS vs DOGS CLASSIFICATION - ALGORITHM COMPARISON")
    print("="*70)
    
    # Load dataset
    X, y = load_dataset(DATASET_PATH)
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Store results
    results = {}
    
    # 1. KNN
    acc, time_taken, mem = train_knn(X_train, y_train, X_test, y_test)
    results['KNN'] = {'accuracy': acc, 'time': time_taken, 'memory': mem}
    
    # 2. SVM
    acc, time_taken, mem = train_svm(X_train, y_train, X_test, y_test)
    results['SVM'] = {'accuracy': acc, 'time': time_taken, 'memory': mem}
    
    # 3. Deep Learning
    acc, time_taken, mem = train_cnn(X_train, y_train, X_test, y_test)
    results['Deep Learning'] = {'accuracy': acc, 'time': time_taken, 'memory': mem}
    
    # 4. Transfer Learning
    acc, time_taken, mem = train_transfer_learning(X_train, y_train, X_test, y_test)
    results['Transfer Learning'] = {'accuracy': acc, 'time': time_taken, 'memory': mem}
    
    # Display comparison table
    print("\n" + "="*70)
    print("RESULTS COMPARISON TABLE")
    print("="*70)
    print(f"{'#':<5}{'Algorithm':<25}{'Accuracy (%)':<15}{'Time (Sec)':<15}{'Memory (KB)':<15}")
    print("-"*70)
    
    for idx, (algo, metrics) in enumerate(results.items(), 1):
        print(f"{idx:<5}{algo:<25}{metrics['accuracy']:<15.2f}{metrics['time']:<15.2f}{metrics['memory']:<15.2f}")
    
    # Find best algorithm
    best_algo = max(results.items(), key=lambda x: x[1]['accuracy'])
    print("\n" + "="*70)
    print(f"BEST ALGORITHM: {best_algo[0]}")
    print(f"Accuracy: {best_algo[1]['accuracy']:.2f}%")
    print("="*70)
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    algos = list(results.keys())
    accuracies = [results[a]['accuracy'] for a in algos]
    times = [results[a]['time'] for a in algos]
    memories = [results[a]['memory'] for a in algos]
    
    axes[0].bar(algos, accuracies, color='skyblue')
    axes[0].set_title('Accuracy Comparison')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].tick_params(axis='x', rotation=45)
    
    axes[1].bar(algos, times, color='lightcoral')
    axes[1].set_title('Training Time Comparison')
    axes[1].set_ylabel('Time (seconds)')
    axes[1].tick_params(axis='x', rotation=45)
    
    axes[2].bar(algos, memories, color='lightgreen')
    axes[2].set_title('Memory Usage Comparison')
    axes[2].set_ylabel('Memory (KB)')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('comparison_results.png', dpi=300, bbox_inches='tight')
    print("\nComparison plot saved as 'comparison_results.png'")
    plt.show()

if __name__ == "__main__":
    main()