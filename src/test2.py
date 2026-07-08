import cv2

for i in range(10):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"找到攝影機，編號為: {i}")
        cap.release()
    else:
        print(f"編號 {i} 無法開啟")