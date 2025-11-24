# -*- coding: utf-8 -*-
import cv2
import numpy as np
import sys
# 确保终端和组合环境支持 UTF-8
sys.stdout.reconfigure(encoding='utf-8')


# ========================
# 1. 加载相机参数
# ========================
mtx = np.load("mtx.npy")
dist = np.load("dist.npy")
img_size = tuple(np.load("img_size.npy"))
print("加载相机参数成功")

# ========================
# 2. 加载测试图像
# ========================
img = cv2.imread("test.jpg")
h, w = img.shape[:2]

# ========================
# 3. 计算新的相机矩阵
# ========================
new_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1)

# ========================
# 4. 畸变矫正
# ========================
dst = cv2.undistort(img, mtx, dist, None, new_mtx)

# ========================
# 5. 显示前后对比（缩放）
# ========================
scale = 0.2
img_show1 = cv2.resize(img, None, fx=scale, fy=scale)
img_show2 = cv2.resize(dst, None, fx=scale, fy=scale)

cv2.imshow("Original image".encode('gbk').decode(errors='ignore'), img_show1)
cv2.imshow("Undistorted image".encode('gbk').decode(errors='ignore'), img_show2)

cv2.waitKey(0)
cv2.destroyAllWindows()
