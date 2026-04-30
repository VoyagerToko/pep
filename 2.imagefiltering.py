import cv2
import numpy as np

# Read Image
img = cv2.imread("image.jpg")
if img is None:
    raise Exception("image.jpg not found in folder")

# Convert to Grayscale for filtering

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Mean Filter
mean = cv2.blur(gray, (3,3))

# Gaussian Filter
gaussian = cv2.GaussianBlur(gray, (5,5), 0)

# Median Filter
median = cv2.medianBlur(gray, 5)

# Bilateral Filter
bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

# Laplacian Filter
laplacian = cv2.Laplacian(gray, cv2.CV_64F)
laplacian = np.uint8(np.absolute(laplacian))

# Kernel for Min/Max filters
kernel = np.ones((3,3), np.uint8)

# Min Filter (Erosion)
min_filter = cv2.erode(gray, kernel)

# Max Filter (Dilation)
max_filter = cv2.dilate(gray, kernel)

# Display Results
images = [
gray,
mean,
gaussian,
median,
bilateral,
laplacian,
min_filter,
max_filter
]

for i in range(len(images)):
    cv2.imshow("Image", images[i])
    cv2.waitKey(0)
    cv2.destroyAllWindows()