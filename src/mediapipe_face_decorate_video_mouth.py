import cv2
import mediapipe as mp
import numpy as np

# --- 初始化 Mediapipe ---
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="model/face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
face_landmarker = FaceLandmarker.create_from_options(options)

# --- 平滑化參數 ---
smooth_x, smooth_y, smooth_angle = 0, 0, 0
alpha = 0.4  # 平滑係數 (越小越平滑，但延遲感越高)

def overlay(original_image, overlay_image):
    # 優化後的透明貼圖疊加
    h, w = overlay_image.shape[:2]
    if h == 0 or w == 0: return original_image
    
    # 確保只有 4 個通道才處理 alpha
    if overlay_image.shape[2] == 4:
        alpha_mask = overlay_image[:, :, 3] / 255.0
        alpha_inv = 1.0 - alpha_mask
        for c in range(0, 3):
            original_image[:, :, c] = (alpha_mask * overlay_image[:, :, c] + alpha_inv * original_image[:, :, c])
    else:
        original_image = overlay_image[:, :, :3]
    return original_image

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

decorate_image = cv2.imread("src/face/crown.png", cv2.IMREAD_UNCHANGED)
if decorate_image is None:
    raise FileNotFoundError("請確認圖片路徑正確")

frame_timestamp = 0
while True:
    ret, image = cap.read()
    if not ret: break
    image = cv2.flip(image, 1)
    
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    
    frame_timestamp += 1
    results = face_landmarker.detect_for_video(mp_image, frame_timestamp)

    if results.face_landmarks:
        for face_landmarks in results.face_landmarks:
            h, w = image.shape[:2]
            # 提取關鍵座標
            pts = [(int(l.x * w), int(l.y * h)) for l in face_landmarks]
            
            # 1. 改進張嘴偵測 (使用比例：嘴巴張開距離 / 臉部長度)
            nose_y, chin_y = pts[1][1], pts[152][1]
            face_height = abs(chin_y - nose_y)
            mouth_dist = np.linalg.norm(np.array(pts[13]) - np.array(pts[14]))
            mouth_open = (mouth_dist / face_height) > 0.08
            
            # 2. 位置與角度平滑化 (EMA)
            target_x, target_y = pts[10][0], pts[10][1]
            angle = np.degrees(np.arctan2(pts[284][1] - pts[54][1], pts[284][0] - pts[54][0]))
            
            smooth_x = int(alpha * smooth_x + (1 - alpha) * target_x)
            smooth_y = int(alpha * smooth_y + (1 - alpha) * target_y)
            smooth_angle = alpha * smooth_angle + (1 - alpha) * angle
            
            # 3. 繪製邏輯
            frame_color = (0, 0, 255) if mouth_open else (255, 255, 255)
            cv2.polylines(image, [cv2.convexHull(np.array(pts))], True, frame_color, 2)
            
            # 4. 裝飾圖處理
            scale = 1.5 # 根據需要調整皇冠大小
            w_dec = int(abs(pts[284][0] - pts[54][0]) * scale)
            h_dec = int(w_dec * (decorate_image.shape[0] / decorate_image.shape[1]))
            
            dec_resized = cv2.resize(decorate_image, (w_dec, h_dec))
            M = cv2.getRotationMatrix2D((w_dec // 2, h_dec // 2), -smooth_angle, 1.0)
            dec_rotated = cv2.warpAffine(dec_resized, M, (w_dec, h_dec))
            
            # 計算擺放位置
            x1, y1 = smooth_x - w_dec // 2, smooth_y - h_dec
            
            # 簡單的邊界處理
            if 0 < y1 < h and 0 < x1 < w:
                roi = image[y1:y1+h_dec, x1:x1+w_dec]
                if roi.shape[0] == h_dec and roi.shape[1] == w_dec:
                    image[y1:y1+h_dec, x1:x1+w_dec] = overlay(roi, dec_rotated)

    cv2.imshow("Face Filter", image)
    if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()