from flask import Flask, request, render_template, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import easyocr

app = Flask(__name__)
model = YOLO('runs/detect/train/weights/best.pt')
reader = easyocr.Reader(['ru'])

def recognize_text(image, box):
    x1, y1, x2, y2 = map(int, box)
    cropped_image = image[y1:y2, x1:x2]
    result = reader.readtext(cropped_image)
    return result[0][1] if result else ''

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'})

    file = request.files['file']
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)

    results = model(image)

    detected_objects = {'title': '', 'author': '', 'year': ''}

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy()

        for box, cl in zip(boxes, cls):
            label = model.names[int(cl)]
            text = recognize_text(image, box)
            detected_objects[label] = text

    return jsonify(detected_objects)

if __name__ == '__main__':
    app.run(debug=True)