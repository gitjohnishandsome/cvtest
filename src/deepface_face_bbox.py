from pathlib import Path
import cv2
from deepface import DeepFace

base_dir = Path(__file__).resolve().parent
img_path = base_dir / 'face' / 'teacher.jpg'
img = cv2.imread(str(img_path))

if img is None:
    raise FileNotFoundError(f'找不到圖片: {img_path}')

# 使用 retinaface 偵測人臉與關鍵點
faces = DeepFace.extract_faces(img_path=str(img_path), detector_backend='retinaface')

if not faces:
    raise RuntimeError('沒有偵測到任何人臉。')

for item in faces:
    # 1. 畫出人臉外框
    area = item['facial_area']
    cv2.rectangle(
        img,
        (area['x'], area['y']),
        (area['x'] + area['w'], area['y'] + area['h']),
        (0, 255, 0),
        2,
    )

    # 2. 標記左右眼與鼻子
    landmarks = item.get('landmarks') or {}
    parts = [
        ('left_eye', landmarks.get('left_eye'), (255, 0, 0)),
        ('right_eye', landmarks.get('right_eye'), (255, 0, 0)),
        ('nose', landmarks.get('nose'), (0, 0, 255)),
    ]

    for name, coords, color in parts:
        if coords:
            x, y = int(coords[0]), int(coords[1])
            cv2.circle(img, (x, y), 5, color, -1)
            cv2.putText(img, name, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

output_path = base_dir / 'face' / 'teacher_with_landmarks.jpg'
cv2.imwrite(str(output_path), img)
print(f'已儲存標記結果: {output_path}')

cv2.imshow('Face and Landmarks', img)
cv2.waitKey(0)
cv2.destroyAllWindows()