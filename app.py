from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io
import base64
from werkzeug.utils import secure_filename

# Config
APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, 'static', 'uploaded')
MODEL_PATH = os.path.join(APP_ROOT, 'model', 'fruit_model.h5')
ALLOWED_EXT = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model once at startup
model = load_model(MODEL_PATH)
class_names = ['apple', 'banana', 'orange']   # must match training order
IMG_SIZE = (64, 64)   # same as used during training

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

def preprocess_pil(img_pil):
    # img_pil: PIL.Image
    img_pil = img_pil.convert('RGB')
    img_pil = img_pil.resize(IMG_SIZE)
    arr = image.img_to_array(img_pil)
    arr = np.expand_dims(arr, axis=0) / 255.0
    return arr

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles:
    1) normal form upload -> returns rendered template with prediction
    2) AJAX/json (webcam base64) -> returns JSON {prediction, confidence, filename (if saved)}
    """
    # 1) File upload from form
    if 'file' in request.files:
        f = request.files['file']
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            f.save(save_path)

            pil_img = Image.open(save_path)
            arr = preprocess_pil(pil_img)
            preds = model.predict(arr)
            idx = int(np.argmax(preds, axis=1)[0])
            predicted = class_names[idx]
            confidence = float(np.max(preds)) * 100.0

            return render_template('index.html', prediction=f"{predicted} ({confidence:.2f}%)", image=filename)

        else:
            return redirect(url_for('index'))

    # 2) JSON / webcam (expects JSON: { "image": "data:image/png;base64,...." })
    data = request.get_json(silent=True)
    if data and 'image' in data:
        b64 = data['image']
        # strip prefix if present
        if ',' in b64:
            b64 = b64.split(',', 1)[1]
        try:
            img_bytes = base64.b64decode(b64)
            pil_img = Image.open(io.BytesIO(img_bytes))
            arr = preprocess_pil(pil_img)
            preds = model.predict(arr)
            idx = int(np.argmax(preds, axis=1)[0])
            predicted = class_names[idx]
            confidence = float(np.max(preds)) * 100.0

            # Optionally save the captured image
            filename = f"webcam_{np.random.randint(1_000_000)}.jpg"
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            pil_img.convert('RGB').save(save_path, format='JPEG')

            return jsonify({'prediction': predicted, 'confidence': round(confidence, 2), 'image': filename})
        except Exception as e:
            return jsonify({'error': 'Invalid image data', 'detail': str(e)}), 400

    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
