import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import cv2

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8  # Small batch size is crucial for small datasets (max 50 images)
EPOCHS = 100    # With early stopping
NUM_FOLDS = 5   # K-Fold Cross Validation due to very small dataset size

# NOTE: Replace 'path_to_your_dataset' with the actual path to your image folders
# Expecting a structure like:
# dataset/
#   normal/
#     img1.jpg, img2.jpg...
#   disease/
#     img1.jpg, img2.jpg...
DATASET_DIR = "dataset" # Placeholder: Create this folder and put the 50 images in two subfolders

def load_and_preprocess_data(data_dir):
    """
    Loads images, resizes them, normalizes pixel values, and assigns labels.
    Assumes standard binary classification structure (e.g., normal vs abnormal).
    """
    images = []
    labels = []
    
    if not os.path.exists(data_dir):
        print(f"Warning: Dataset directory '{data_dir}' not found. Creating placeholder directories...")
        os.makedirs(os.path.join(data_dir, "normal"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "abnormal"), exist_ok=True)
        print("Please place your images into the 'dataset/normal' and 'dataset/abnormal' folders.")
        return np.array([]), np.array([])

    categories = os.listdir(data_dir)
    # Filter out non-directories
    categories = [c for c in categories if os.path.isdir(os.path.join(data_dir, c))]
    
    if len(categories) != 2:
        print(f"Error: Expected exactly 2 folders for binary classification, found {len(categories)}")
        return np.array([]), np.array([])
        
    print(f"Found categories: {categories}")
    
    for label, category in enumerate(categories):
        folder_path = os.path.join(data_dir, category)
        image_files = glob.glob(os.path.join(folder_path, "*.*"))
        
        for img_file in image_files:
            try:
                # Read, resize, and convert to RGB
                img = cv2.imread(img_file)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, IMAGE_SIZE)
                
                # CLAHE Processing (Contrast Limited Adaptive Histogram Equalization)
                # Highly recommended for X-Rays to enhance contrast as per the report
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                l_channel, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                cl = clahe.apply(l_channel)
                limg = cv2.merge((cl, a, b))
                img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

                # DenseNet121 preprocessing (scales pixel values to expected range)
                img = img.astype('float32')
                img = preprocess_input(img)
                
                images.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error loading {img_file}: {e}")
                
    return np.array(images), np.array(labels)

def get_densenet121_model():
    """
    Constructs a DenseNet121-based transfer learning model for chest X-ray classification.
    Uses ImageNet pretrained weights as the base, with a custom classification head.
    """
    # Load DenseNet121 base (pretrained on ImageNet, exclude top classifier)
    base_model = DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    )
    
    # Phase 1: Freeze base model layers (feature extraction only)
    base_model.trainable = False
    
    # Custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)         # Reduces spatial dims
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)    # Dense feature layer
    x = Dropout(0.5)(x)                     # Dropout to prevent overfitting
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)  # Binary output: Normal vs Abnormal
    
    model = Model(inputs=base_model.input, outputs=output)
    
    # Compile with Adam optimizer
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    print(f"DenseNet121 base layers: {len(base_model.layers)} | Total params: {model.count_params():,}")
    return model


def unfreeze_and_finetune(model, fine_tune_at=100):
    """
    Unfreezes the top layers of DenseNet121 for fine-tuning.
    In the functional API, layers are flattened into model.layers.
    """
    # Unfreeze everything first
    model.trainable = True
    
    # Freeze all layers up to the fine_tune_at index
    # (DenseNet121 has ~427 layers, so fine_tune_at=100 leaves the rest open)
    for layer in model.layers[:fine_tune_at]:
        layer.trainable = False
    
    # Recompile with a lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    print(f"Fine-tuning enabled. All layers unfrozen, but first {fine_tune_at} layers locked.")
    return model

def train_and_evaluate(X, y):
    """
    Trains DenseNet121 using 5-Fold Cross-Validation with a 2-phase strategy:
      Phase 1 - Feature Extraction: Freeze DenseNet121 base, train classification head.
      Phase 2 - Fine-Tuning: Unfreeze top layers of DenseNet121 with a very low LR.
    """
    # K-Fold Cross Validator
    kfold = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    
    # Data Augmentation (DenseNet121 preprocessing is already applied; augment here)
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,  # Keep False for chest X-rays (heart position matters)
        fill_mode='nearest'
    )
    
    fold_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    
    print(f"Starting {NUM_FOLDS}-Fold Cross Validation on {len(X)} images with DenseNet121...")
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y)):
        print(f"\n{'='*30}\nFold {fold + 1}/{NUM_FOLDS}\n{'='*30}")
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        
        # Build fresh DenseNet121 model for each fold
        model = get_densenet121_model()
        
        # --- PHASE 1: Feature Extraction (frozen base) ---
        print("Phase 1: Training classification head (DenseNet121 base frozen)...")
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
        best_model_path = f"best_model_fold_{fold+1}.h5"
        checkpoint = ModelCheckpoint(best_model_path, monitor='val_accuracy', save_best_only=True, verbose=0)
        
        history = model.fit(
            datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
            validation_data=(X_val, y_val),
            epochs=30,  # Phase 1: fewer epochs (head training)
            callbacks=[reduce_lr, early_stop, checkpoint],
            verbose=1
        )
        
        # --- PHASE 2: Fine-Tuning (unfreeze top DenseNet121 layers) ---
        print("Phase 2: Fine-tuning top DenseNet121 layers...")
        model = unfreeze_and_finetune(model, fine_tune_at=100)
        early_stop_ft = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
        checkpoint_ft = ModelCheckpoint(best_model_path, monitor='val_accuracy', save_best_only=True, verbose=0)
        
        history_ft = model.fit(
            datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            callbacks=[reduce_lr, early_stop_ft, checkpoint_ft],
            verbose=1
        )
        
        # Evaluate Best Model for this fold
        model.load_weights(best_model_path)
        y_pred_prob = model.predict(X_val)
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Calculate Metrics
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        fold_metrics['accuracy'].append(acc)
        fold_metrics['precision'].append(prec)
        fold_metrics['recall'].append(rec)
        fold_metrics['f1'].append(f1)
        
        print(f"\nFold {fold+1} Results:")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"Confusion Matrix:\n{confusion_matrix(y_val, y_pred)}")
        
        # Plot Loss & Accuracy for this fold
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Val Loss')
        plt.title(f'Fold {fold+1} Loss')
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Val Accuracy')
        plt.title(f'Fold {fold+1} Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'fold_{fold+1}_metrics.png')
        plt.close()

    # Final Average Results across all folds
    print("\n" + "="*40)
    print("FINAL CROSS-VALIDATION RESULTS (Averages)")
    print("="*40)
    print(f"Average Accuracy:  {np.mean(fold_metrics['accuracy']):.4f} ± {np.std(fold_metrics['accuracy']):.4f}")
    print(f"Average Precision: {np.mean(fold_metrics['precision']):.4f} ± {np.std(fold_metrics['precision']):.4f}")
    print(f"Average Recall:    {np.mean(fold_metrics['recall']):.4f} ± {np.std(fold_metrics['recall']):.4f}")
    print(f"Average F1-Score:  {np.mean(fold_metrics['f1']):.4f} ± {np.std(fold_metrics['f1']):.4f}")
    print("="*40)

if __name__ == "__main__":
    print("Loading data...")
    X, y = load_and_preprocess_data(DATASET_DIR)
    
    if len(X) == 0:
        print("No image data found. Exiting.")
    elif len(X) < 10:
        print(f"Too few images ({len(X)}). K-Fold CV needs at least 10 images (2 per fold).")
    else:
        print(f"Successfully loaded {len(X)} images.")
        if len(X) > 50:
            print("Note: You have more than 50 images. The model will handle this fine, but remember your 50 dataset size constraint.")
        train_and_evaluate(X, y)
