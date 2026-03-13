from flask import Flask, render_template, request, flash, redirect, url_for
import os
import cv2
import numpy as np
import tensorflow as tf
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "super_secret_key"  # Needed for flash messages

# Configuration
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMAGE_SIZE = (224, 224)

# Load the best model from fold 1 (you can change this to any fold or the overall best)
MODEL_PATH = "best_model_fold_1.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    model = None
    print(f"Error loading model: {e}. Please ensure you have trained the model first.")

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """
    Applies the exact same CLAHE and preprocessing used during training
    so the model sees the image the exact same way.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image")
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMAGE_SIZE)
    
    # CLAHE Processing (Contrast Limited Adaptive Histogram Equalization)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a, b))
    img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

    # Normalize to [0, 1]
    img = img.astype('float32') / 255.0
    
    # Add batch dimension: shape becomes (1, 224, 224, 3)
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        modality = request.form.get('modality')
        print(f"Selected Modality: {modality}")
        
        # Check if model is loaded
        if model is None:
            flash("Error: Model not loaded. Please train the model first.", "danger")
            return redirect(request.url)
            
        # Check if the post request has the file part
        if 'file' not in request.files:
            flash("No file part", "danger")
            return redirect(request.url)
            
        files = request.files.getlist('file')
        
        # If user does not select file, browser also
        # submit an empty part without filename
        if not files or files[0].filename == '':
            flash("No selected file", "danger")
            return redirect(request.url)
            
        if len(files) > 50:
            flash("Error: You can only upload a maximum of 50 images at a time according to project constraints.", "danger")
            return redirect(request.url)
            
        results = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                try:
                    # Preprocess and predict
                    processed_img = preprocess_image(filepath)
                    prediction_prob = model.predict(processed_img)[0][0]
                    
                    if prediction_prob >= 0.5:
                        result = "Normal (Healthy)"
                        confidence = prediction_prob * 100
                        alert_class = "success"
                    else:
                        result = "Abnormal (Disease Detected)"
                        confidence = (1 - prediction_prob) * 100
                        alert_class = "danger"
                        
                    results.append({
                        'filename': filename,
                        'result': result,
                        'confidence': f"{confidence:.2f}%",
                        'alert_class': alert_class
                    })
                    
                except Exception as e:
                    flash(f"Error processing image {filename}: {str(e)}", "danger")
            else:
                flash(f"File {file.filename} is not an allowed image type.", "danger")
                
        if results:
            return render_template('index.html', results=results)
        else:
            return redirect(request.url)
            
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True, port=5000)
