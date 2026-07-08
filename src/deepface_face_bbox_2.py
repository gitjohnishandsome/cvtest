from pathlib import Path
import cv2
from deepface import DeepFace


def draw_landmark(img, x, y, name, color):
    x, y = int(x), int(y)
    cv2.circle(img, (x, y), 5, color, -1)
    cv2.putText(img, name, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def estimate_landmarks(area):
    x, y, w, h = area['x'], area['y'], area['w'], area['h']
    return {
        'left_eye': (x + w * 0.30, y + h * 0.40),
        'right_eye': (x + w * 0.70, y + h * 0.40),
        'nose': (x + w * 0.50, y + h * 0.55),
    }


base_dir = Path(__file__).resolve().parent
img_path = base_dir / 'face' / 'face.jpg'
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

    # 2. 讀取關鍵點；若缺失則用臉部框做估算
    landmarks = item.get('landmarks') or {}
    landmark_parts = {}
    use_fallback = False

    for name in ('left_eye', 'right_eye', 'nose'):
        coords = landmarks.get(name)
        if coords:
            landmark_parts[name] = (coords[0], coords[1])
        else:
            use_fallback = True
            landmark_parts[name] = None

    if use_fallback:
        print('部分關鍵點未偵測到，使用臉部框估算位置')
        fallback_points = estimate_landmarks(area)
        for name in landmark_parts:
            if landmark_parts[name] is None:
                landmark_parts[name] = fallback_points[name]

    for name, coords in landmark_parts.items():
        x, y = int(coords[0]), int(coords[1])
        color = (255, 0, 0) if 'eye' in name else (0, 0, 255)
        draw_landmark(img, x, y, name, color)

output_path = base_dir / 'face' / 'teacher_with_landmarks.jpg'
cv2.imwrite(str(output_path), img)
print(f'已儲存標記結果: {output_path}')

cv2.imshow('Face and Landmarks', img)
cv2.waitKey(0)
cv2.destroyAllWindows()