# Optimized Deep Learning Model for Medical Image Diagnosis

This repository contains the official code for the Phase 1 Master's Thesis: **"OPTIMIZED DEEP LEARNING MODEL FOR MEDICAL IMAGE DIAGNOSIS"**.

The goal of this project is to build an automated CNN model capable of distinguishing between Normal and Abnormal (Diseased) X-Ray/MRI/CT images, achieving high accuracy with a strictly limited dataset maximum of 50 images.

---

## 📂 Project Structure

- **`train_cnn_model.py`**: The core script. It defines the Custom CNN architecture, applies aggressive data augmentation, and uses K-Fold Cross Validation to train the model securely on a 50-image dataset safely without overfitting.
- **`generate_dummy_images.py`**: A helper script to generate 50 synthetic test images to verify the architecture works. (You will replace these images with real datasets before your final run).
- **`dataset/`**: The folder containing your actual Medical Images. Must strictly follow this structure:
  - `dataset/normal/` (Put your healthy X-rays here)
  - `dataset/abnormal/` (Put your diseased/infected X-rays here)

---

## 🚀 How to Run Your Project

1. **Add Your Real Images:**
   - Go to `dataset/normal/` and delete the synthetic images there. Place your real healthy images inside.
   - Go to `dataset/abnormal/` and delete the synthetic images there. Place your real abnormal images inside.
   - _Note: Ensure you have no more than 50 total images across both folders to strictly follow your thesis bounds._
2. **Start Training:**
   Open your terminal in this repository folder and run:

   ```bash
   python3 train_cnn_model.py
   ```

3. **Check the Output:**
   Once it finishes, look at your terminal. You will see a section at the very bottom:
   ```text
   ========================================
   FINAL CROSS-VALIDATION RESULTS (Averages)
   ========================================
   Average Accuracy:  ...
   Average F1-Score:  ...
   ```
   _These exact average numbers are what you will manually add to your Phase 1 Final Report or PPT slides!_

---

## 🧠 Why Does the Output Generate 5 `.h5` Models and 5 `.png` Images?

Because you have an extremely small dataset (max 50 images), we cannot use a standard 80/20 train/test split. If we train on 40 and test on 10, the accuracy metric relies entirely on those 10 lucky test images and isn't scientifically valid.

To fix this, the script uses **5-Fold Cross-Validation (K-Fold CV)**:

1. It mathematically divides your 50 images into 5 equal groups (folds) of 10.
2. The model trains 5 completely separate times. Each time, it trains on 40 images, but rotates which 10 images are used for testing.
3. This creates **5 separate models (`best_model_fold_1.h5` through `best_model_fold_5.h5`)**.
4. By doing this, **every single one of your 50 images is used for testing exactly once**, proving scientifically that the model doesn't just work on one lucky batch.

**The 5 PNG Images (`fold_1_metrics.png` through `fold_5_metrics.png`):**
These are the Training Loss and Accuracy graphs for each rotation. You can directly copy and paste these generated graphs into your thesis document to visually prove to reviewers that your model effectively learns and stabilizes (without overfitting) despite the tiny dataset constraint.

---

## 🛠 Model Architecture (from Chapter 4 of Thesis)

The CNN architecture mathematically maps the requirements set in your report:

- **4 Convolutional Blocks:**
  - (Conv2D: 32 -> 64 -> 128 -> 256 filters) with `ReLU` and `BatchNormalization`.
  - Max Pooling layers.
- **Extreme Regularization for Small Dataset:**
  - 50% `Dropout` in dense layers mathematically forces the model not to memorize individual pixels of the 50 images.
  - Dynamically shrinking Learning Rate (`ReduceLROnPlateau`).
  - Optimization using `Adam`. Binary Classification using `Binary Cross-Entropy`.

  ***
