import cv2
import numpy as np

# Read image
img = cv2.imread("image.jpg")
if img is None:
    raise Exception("image.jpg not found in the current folder")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
rows, cols = img.shape[:2]

# Translation
tx, ty = 80, 50
M_translate = np.float32([[1, 0, tx], [0, 1, ty]])
translated = cv2.warpAffine(img, M_translate, (cols, rows))
# Scaling
sx, sy = 0.7, 0.7
scaled_small = cv2.resize(img, None, fx=sx, fy=sy)
scaled = cv2.resize(scaled_small, (cols, rows))
# Rotation
angle = 45
M_rotate = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
rotated = cv2.warpAffine(img, M_rotate, (cols, rows))
# Shearing
shx = 0.5
M_shear = np.float32([[1, shx, 0], [0, 1, 0]])
sheared = cv2.warpAffine(img, M_shear, (cols, rows))




# Composite Transformation (Scaling → Rotation → Translation)

M_scale = np.float32([[0.6, 0, 0], [0, 0.6, 0]])
img1 = cv2.warpAffine(img, M_scale, (cols, rows))
M_rot = cv2.getRotationMatrix2D((cols/2, rows/2), 30, 1)
img2 = cv2.warpAffine(img1, M_rot, (cols, rows))
M_trans = np.float32([[1, 0, 60], [0, 1, 30]])
composite = cv2.warpAffine(img2, M_trans, (cols, rows))
# Affine Transformation
M_affine = np.float32([[1, 0.4, 0], [0, 1, 0]])
affine_img = cv2.warpAffine(img, M_affine, (cols, rows))

# Perspective Transformation

pts1 = np.float32([[50,50], [200,50], [50,200],[200,200]])

pts2 = np.float32([[10,100],
[200,50],
[50,250],
[220,220]])


M_p = cv2.getPerspectiveTransform(pts1, pts2)

perspective = cv2.warpPerspective(img, M_p, (cols, rows))

# Display results

images = [
img,
translated,
scaled,
rotated,
sheared,
composite,
affine_img,
perspective
]

for i in range(len(images)):
    cv2.imshow("image",images[i])
    cv2.waitKey(0)
    cv2.destroyAllWindows()


