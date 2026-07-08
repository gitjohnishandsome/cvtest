import cv2

img = cv2.imread("src/data/bunny_.jpg", cv2.IMREAD_COLOR)
print(img.shape)
h,w = img.shape[:2]
print(f"height: {h}, width: {w}")
left_half = img[:, :w//2]
print(left_half.shape)
left_grey = cv2.cvtColor(left_half, cv2.COLOR_BGR2GRAY)
left_grey_bgr = cv2.cvtColor(left_grey, cv2.COLOR_GRAY2BGR)
print(left_grey_bgr)
img[:, :w//2] = left_grey_bgr#圖片左半邊變灰階
cv2.imshow('bunny_ original', img)

cv2.waitKey(0)  # 永遠等待
cv2.destroyAllWindows()