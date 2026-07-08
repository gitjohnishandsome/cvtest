import cv2

# 讀取圖片 (確認路徑是否正確)
image = cv2.imread('src/data/bunny_.jpg', 0)

if image is None:
    print("錯誤：找不到圖片，請檢查 'src/data/bunny_.jpg' 路徑是否正確。")
else:
    # --- 修改部分 ---
    # SIFT 不再位於 xfeatures2d 下，直接從 cv2 呼叫
    feature_sift = cv2.SIFT_create()
    
    # ORB 本來就在 cv2 下，保持不變
    feature_orb = cv2.ORB_create(50)

    # 繪製 SIFT 特徵點
    image_sift = cv2.drawKeypoints(
        image, feature_sift.detect(image, None), None, 
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # 繪製 ORB 特徵點
    image_orb = cv2.drawKeypoints(
        image, feature_orb.detect(image, None), None, 
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # 水平合併圖片
    combined_image = cv2.hconcat([image_sift, image_orb])
    
    # 顯示結果
    cv2.imshow('SIFT vs ORB', combined_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()