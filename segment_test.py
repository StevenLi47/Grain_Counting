import numpy as np
import matplotlib.pyplot as plt
import cv2
import utils


img = cv2.imread('images/34322 stitch image 4.jpg')
bw_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
bw_img = cv2.GaussianBlur(bw_img, (3,3), 0)
var, thresh = utils.multi_otsu(img, 2)
print(var)
ret, thresh1 = cv2.threshold(bw_img, thresh[1], 150, cv2.THRESH_BINARY)
ret, thresh2 = cv2.threshold(bw_img, thresh[0], 255, cv2.THRESH_BINARY)
display = cv2.bitwise_or(thresh1, thresh2)
ret, thresh = cv2.threshold(bw_img, 120, 255, cv2.THRESH_BINARY)
hist = cv2.calcHist(bw_img, [0], None, [245], [10, 256]).flatten()
plt.plot(np.arange(10, 255), hist)
plt.show()
cv2.imshow('test', thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()