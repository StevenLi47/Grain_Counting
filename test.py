import numpy as np
import cv2
import grains
import processed_images as pi
import utils

img_name = '19625.SGS_stich_500x_4'
dir = 'images/' + img_name + '.jpg'
img = cv2.imread(dir)
display = img.copy()
processed_images = pi.images(img_name, img)
marker_map = pi.marker_map(processed_images)
prev_grain = -1

for i in range(len(processed_images.seg_list)):
    marker_map.update(i)
    display[marker_map.map[0] > 1] = [0, 0, 255]
    display[marker_map.map[1] > 3] = [0, 255, 0]
    for grain in marker_map.grain_list[prev_grain + 1:]:
        cv2.putText(display, str(grain['id']), grain['center'], cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), thickness = 2)
    cv2.imshow('test', display)
    cv2.waitKey(1)
cv2.waitKey(0)
cv2.destroyAllWindows()