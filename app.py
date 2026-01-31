import tensorflow as tf
from flask import Flask, render_template, request
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)

model_s = tf.keras.models.load_model('models/model_simple.keras')
model_a = tf.keras.models.load_model('models/model_advanced.keras')

class_names = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def prepare_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((32, 32))
    img_array = np.array(img).astype("float32") / 255.0
    return np.expand_dims(img_array, axis=0)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file') 
        if file:
            img_bytes = file.read()
            processed_img = prepare_image(img_bytes)
            
            res_s = model_s.predict(processed_img)
            res_a = model_a.predict(processed_img)
            
            data = {
                "simple": class_names[np.argmax(res_s)],
                "advanced": class_names[np.argmax(res_a)],
                "conf_s": round(float(np.max(res_s)) * 100, 2),
                "conf_a": round(float(np.max(res_a)) * 100, 2)
            }
            
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')
            
            return render_template('index.html', result=data, img_data=img_base64)
            
    return render_template('index.html', result=None, img_data=None)

if __name__ == '__main__':
    app.run(debug=True)