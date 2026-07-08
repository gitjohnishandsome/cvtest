import cv2
from pathlib import Path

base_dir = Path(__file__).resolve().parent
image_path = base_dir / 'data' / 'digit.jpg'
if not image_path.exists():
    image_path = base_dir / 'data' / 'digit.png'
if not image_path.exists():
    image_path = base_dir / 'data' / 'digit1.png'

if not image_path.exists():
    raise FileNotFoundError('找不到 digit.jpg / digit.png / digit1.png，請確認檔案名稱。')

output_dir = base_dir / 'data' / 'digit_segments'
output_dir.mkdir(exist_ok=True)

img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
if img is None:
    raise ValueError(f'無法讀取圖片: {image_path}')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)#把原圖灰階->二值化->反轉成黑底白字

contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

boxes = []
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    area = w * h
    if area < 80:
        continue
    boxes.append((x, y, w, h))

boxes.sort(key=lambda b: b[0])

for i, (x, y, w, h) in enumerate(boxes, start=1):
    pad = 6
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img.shape[1], x + w + pad)
    y1 = min(img.shape[0], y + h + pad)
    roi = img[y0:y1, x0:x1]

    save_path = output_dir / f'digit_{i}.png'
    cv2.imwrite(str(save_path), roi)
    print(f'已輸出: {save_path}')

if boxes:
    result = img.copy()
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(result, str(i), (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imwrite(str(output_dir / 'labeled.png'), result)
    print(f'共偵測到 {len(boxes)} 個數字，標記圖已儲存於 {output_dir / "labeled.png"}')
else:
    print('沒有找到可分割的數字輪廓。')
