import cv2
import numpy as np

# Read image
img = cv2.imread("image.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -------- 1. Thresholding --------
_, th1 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
th2 = cv2.adaptiveThreshold(gray, 255,
                            cv2.ADAPTIVE_THRESH_MEAN_C,
                            cv2.THRESH_BINARY, 11, 2)

# -------- 2. Region Growing --------
seed = (100, 100)
h, w = gray.shape
visited = np.zeros((h, w), np.uint8)
out = np.zeros((h, w), np.uint8)
stack = [seed]
seed_val = gray[seed]

while stack:
    x, y = stack.pop()
    if visited[x, y]: continue
    visited[x, y] = 1
    out[x, y] = 255

    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            nx, ny = x+dx, y+dy
            if 0 <= nx < h and 0 <= ny < w:
                if not visited[nx, ny] and abs(int(gray[nx, ny]) - int(seed_val)) < 10:
                    stack.append((nx, ny))

# -------- 3. Watershed --------
_, thresh = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

kernel = np.ones((3,3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, 2)
bg = cv2.dilate(opening, kernel, 3)

dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, fg = cv2.threshold(dist, 0.7*dist.max(), 255, 0)
fg = np.uint8(fg)

unknown = cv2.subtract(bg, fg)
_, markers = cv2.connectedComponents(fg)
markers += 1
markers[unknown == 255] = 0

watershed = img.copy()
markers = cv2.watershed(watershed, markers)
watershed[markers == -1] = [255, 0, 0]

# -------- Show Outputs --------
cv2.imshow("Global Threshold", th1)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imshow("Adaptive Threshold", th2)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imshow("Region Growing", out)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imshow("Watershed", watershed)
cv2.waitKey(0)
cv2.destroyAllWindows()