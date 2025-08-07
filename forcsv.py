import pandas as pd
import os

# Чтение обновленного CSV файла
data = pd.read_csv('updated_dataset.csv')

# Директория для сохранения аннотаций
annotations_dir = 'annotations'
os.makedirs(annotations_dir, exist_ok=True)

# Цикл по уникальным image_name
for image_name in data['image_name'].unique():
    # Путь к текстовому файлу аннотаций
    annotation_path = os.path.join(annotations_dir, image_name.replace('.jpg', '.txt'))

    # Получение всех строк для текущего image_name
    image_data = data[data['image_name'] == image_name]

    with open(annotation_path, 'w') as f:
        for _, row in image_data.iterrows():
            class_id = row['class_id']
            x_center = row['x_center']
            y_center = row['y_center']
            width = row['width']
            height = row['height']

            # Запись аннотации в формате YOLO
            f.write(f'{class_id} {x_center} {y_center} {width} {height}\n')

print("Аннотации успешно преобразованы!")