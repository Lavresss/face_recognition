from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import base64

app = Flask(__name__)

# Папка для сохранения загруженных изображений
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Здесь храним кодировки лиц известных студентов (вместо БД)
known_face_encodings = []
known_face_names = []

# Функция для загрузки "базы данных" лиц (из папки known_faces)


def load_known_faces():
    global known_face_encodings, known_face_names
    known_faces_dir = 'known_faces'

    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        return

    for filename in os.listdir(known_faces_dir):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            image_path = os.path.join(known_faces_dir, filename)
            image = face_recognition.load_image_file(image_path)

            # Получаем кодировку первого лица на изображении
            face_encodings = face_recognition.face_encodings(image)
            if len(face_encodings) > 0:
                known_face_encodings.append(face_encodings[0])
                known_face_names.append(os.path.splitext(filename)[0])


# Загружаем известные лица при старте
load_known_faces()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file:
        # Сохраняем файл временно
        filename = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filename)

        # Определяем тип файла (изображение или видео)
        file_ext = os.path.splitext(filename)[1].lower()

        if file_ext in ['.jpg', '.jpeg', '.png']:
            # Обработка изображения
            result = process_image(filename)
        else:
            return jsonify({'error': 'Unsupported file format'}), 400

        # Удаляем временный файл
        os.remove(filename)

        return jsonify(result)


def process_image(image_path):
    # Загружаем изображение
    image = face_recognition.load_image_file(image_path)

    # Находим все лица на изображении
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    present_students = []

    for face_encoding in face_encodings:
        # Сравниваем с известными лицами
        matches = face_recognition.compare_faces(
            known_face_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        # Используем самое близкое совпадение
        face_distances = face_recognition.face_distance(
            known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)
        if matches[best_match_index]:
            name = known_face_names[best_match_index]

        present_students.append(name)

    # Конвертируем изображение с отметками для отображения
    marked_image = mark_faces_on_image(
        image_path, face_locations, present_students)

    return {
        'present': present_students,
        'image': marked_image
    }


def mark_faces_on_image(image_path, face_locations, names):
    # Загружаем изображение с OpenCV
    image = cv2.imread(image_path)

    # Конвертируем из BGR (OpenCV) в RGB (для face_recognition)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Рисуем прямоугольники и подписи
    for (top, right, bottom, left), name in zip(face_locations, names):
        # Рисуем прямоугольник вокруг лица
        cv2.rectangle(image, (left, top), (right, bottom), (0, 0, 255), 2)

        # Рисуем подпись с именем
        cv2.rectangle(image, (left, bottom - 35),
                      (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(image, name, (left + 6, bottom - 6),
                    font, 1.0, (255, 255, 255), 1)

    # Конвертируем обратно в RGB
    marked_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Сохраняем отмеченное изображение
    marked_image_path = os.path.join(UPLOAD_FOLDER, 'marked.jpg')
    cv2.imwrite(marked_image_path, marked_image)

    # Конвертируем в base64 для отображения в браузере
    with open(marked_image_path, 'rb') as img_file:
        encoded_image = base64.b64encode(img_file.read()).decode('utf-8')

    os.remove(marked_image_path)

    return f"data:image/jpeg;base64,{encoded_image}"


if __name__ == '__main__':
    app.run(debug=True)
