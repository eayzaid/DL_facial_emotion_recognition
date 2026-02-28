import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Make sure your LABELS array matches exactly how your data was loaded
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

def generate_confusion_matrix(model, X_val, Y_val, title="Validation Confusion Matrix"):
    print(f"\n--- Generating: {title} ---")
    
    # 1. Forward pass: Get the raw probabilities from the model
    predictions = model.predict(X_val)
    
    # 2. Collapse One-Hot arrays back to single integers (e.g., [0, 1, 0, 0, 0, 0, 0] -> 1)
    y_pred_classes = np.argmax(predictions, axis=1)
    y_true_classes = np.argmax(Y_val, axis=1)
    
    # 3. Calculate the matrix math
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    accuracy = np.mean(y_true_classes == y_pred_classes) * 100
    
    # 4. Plot it visually
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=LABELS, yticklabels=LABELS)
    plt.title(f"{title}\nAccuracy: {accuracy:.2f}%")
    plt.ylabel('True Emotion')
    plt.xlabel('Predicted Emotion')
    plt.show()