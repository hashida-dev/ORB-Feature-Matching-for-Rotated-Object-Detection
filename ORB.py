import cv2
import numpy as np

img1 = cv2.imread("sample_input1.jpg")
img2 = cv2.imread("sample_input2.jpg")

detect = cv2.ORB_create()

kp1,desc1 = detect.detectAndCompute(img1,None)
kp2,desc2 = detect.detectAndCompute(img2,None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING)

matching = bf.knnMatch(desc1,desc2,k=2)
good = []
for m,n in matching:
    if m.distance < 0.75 * n.distance:
        good.append(m)

if len(good) >= 4:
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    H,mask = cv2.findHomography(src_pts,dst_pts,cv2.RANSAC,5)
    inlier_matching = []
    for n,m in enumerate(good):
        if mask[n] == 1:
            inlier_matching.append(m)

dst = cv2.drawMatches(img1,kp1,img2,kp2,inlier_matching,None,flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite("sample_result.jpg",dst)