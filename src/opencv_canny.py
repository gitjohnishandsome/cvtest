import cv2
import numpy as np

# 1. 讀取原圖
image = cv2.imread('src/data/coin.jpg')
# 複製一份原圖，用來畫輪廓，避免蓋掉原圖的像素
image_with_contours = image.copy()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (9, 9), 0)
edged = cv2.Canny(gray, 50, 150)

contours, hierarchy = cv2.findContours(
    edged, 
    cv2.RETR_EXTERNAL, 
    cv2.CHAIN_APPROX_SIMPLE)

# 2. 關鍵修改：將第一個參數改為 image_with_contours
# 這會把綠色輪廓畫在原圖的備份上
cv2.drawContours(image_with_contours, contours, -1, (0, 255, 128), 2)

# 3. 如果你想並排顯示（原圖 vs 處理後的圖）
# 將原始圖與繪製輪廓後的圖進行水平合併
final_display = cv2.hconcat([image, image_with_contours])

cv2.imshow('Original vs Contours', final_display)
cv2.waitKey(0)
cv2.destroyAllWindows()