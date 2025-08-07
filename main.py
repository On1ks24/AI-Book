from ultralytics import YOLO

# Загрузка предобученной модели YOLO
model = YOLO('yolov5s.pt')

# Обучение модели
results = model.train(data='main.yaml', epochs=50, imgsz=640)
