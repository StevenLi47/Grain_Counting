import cv2
import numpy as np
import os
import utils
import json


class images:
    '''
    Generates and stores processed images used in the grain_identifier class

    Attributes:
        image: base image
        bw_image: black and white version of the base image
        img_b, img_g, img_r: blue, green and red channels of the base image
        rgb_otsu: RGB Otsu thresholded image
        grain_mask: mask to highlight all potential grains
        tipsulf_mask: mask to highlight potential tip/sulf grains
        midtail_mask: mask to highlight potential mid/tail grains
    '''

    def __init__(self, img_name, img):
        self.img_name = img_name
        if not  os.path.isdir('images/' + img_name):
            os.mkdir('images/' + img_name)
            os.mkdir('images/' + img_name + '/segment')
            os.chdir('images/' + img_name)
            info = utils.segment_image(img, (800, 800), 'segment')
            with open('image_info.json', 'w') as file:
                json.dump(info, file)
        else:
            os.chdir('images/' + img_name)


        with open('image_info.json', 'r') as file:
            self.seg_list = json.load(file)
        self.seg_thresh_list = np.zeros((2, np.size(self.seg_list)))
        self.image = img
        self.bw_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        os.chdir('segment')

        for i, seg in enumerate(self.seg_list):
            im = cv2.imread(seg['name'])

            im = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            ret, mask = cv2.threshold(im, 80, 255, cv2.THRESH_BINARY)
            otsu_var, otsu_thresh = utils.multi_otsu(im, 2, mask)

            if otsu_var[0] > 2500:
                self.seg_thresh_list[0, i] = otsu_thresh[0]
            else:
                self.seg_thresh_list[0, i] = 255

            if otsu_var[1] > 2500:
                self.seg_thresh_list[1, i] = otsu_thresh[1]
            else:
                self.seg_thresh_list[1, i] = otsu_thresh[0]

        #rel_mult = np.power(self.seg_thresh_list[1] / 255 - 1, 2)
        #rel_mult = 1 - self.seg_thresh_list[1] / 255
        #rel_thresh = rel_mult * self.seg_thresh_list[0]
        #avg_rel_thresh = np.mean(rel_thresh)
        #rel_thresh_std = np.std(rel_thresh)
        #print(avg_rel_thresh)
        #for i in range(len(self.seg_list)):
        #    print(i, rel_thresh[i])
        #    print(self.seg_thresh_list[1, i], self.seg_thresh_list[0, i])
        #    if rel_thresh[i] <= avg_rel_thresh:
        #        self.seg_thresh_list[0, i] = avg_rel_thresh / rel_mult[i]
        #        print(self.seg_thresh_list[0, i])
        #        print()
        #hist_high = np.histogram(self.seg_thresh_list[0], 50, range = (0, 255))
        #hist_low = np.histogram(self.seg_thresh_list[1], 50, range = (0, 255))

        #id_low = int(np.min(self.seg_thresh_list[0]) // (255 / 50))
        #id_high = int(np.max(self.seg_thresh_list[1]) // (255 / 50))
        #intersect_range = hist_high[0][id_low:id_high] - hist_low[0][id_low:id_high]
        #self.intersect_point = int(hist_high[1][id_low + np.argmin(np.abs(intersect_range))])

        #for i in range(np.shape(self.seg_thresh_list)[1]):
        #    if self.seg_thresh_list[0, i] <= self.intersect_point:
        #        self.seg_thresh_list[1, i] = self.seg_thresh_list[0, i]
        #        self.seg_thresh_list[0, i] = 255


    def otsu_thresh_im(self, img):
        '''
        generates 3 time Otsu thresholded image
        :param img: image to be thresholded
        :return: thresholded image
        '''
        blur_im = cv2.GaussianBlur(img, (5, 5), 0)
        _, otsu_thresh = utils.multi_otsu(blur_im, 3)
        _, background = cv2.threshold(img, otsu_thresh[0] + 5, otsu_thresh[0], cv2.THRESH_BINARY)
        _, thresh_1 = cv2.threshold(img, otsu_thresh[1], otsu_thresh[1], cv2.THRESH_BINARY)
        _, thresh_2 = cv2.threshold(img, otsu_thresh[2], otsu_thresh[2], cv2.THRESH_BINARY)

        canvas = cv2.max(thresh_1, background)
        canvas = cv2.max(canvas, thresh_2)
        return canvas

    def RGB_otsu(self, img):
        img_b, img_g, img_r = cv2.split(img)
        rgb_otsu = cv2.merge([self.otsu_thresh_im(img_b),
                                   self.otsu_thresh_im(img_g),
                                   self.otsu_thresh_im(img_r)])
        return rgb_otsu

    def get_masks(self, id):
        img = cv2.imread(self.seg_list[id]['name'])
        bw_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, primary_mask = cv2.threshold(bw_img, self.seg_thresh_list[0, id], 255, cv2.THRESH_BINARY)
        _, foreground_mask = cv2.threshold(bw_img, self.seg_thresh_list[1, id], 255, cv2.THRESH_BINARY)
        secondary_mask = cv2.subtract(foreground_mask, primary_mask)
        return primary_mask, secondary_mask, foreground_mask


class marker_map:

    def __init__(self, images):
        self.images = images
        self.map = np.zeros((3, *np.shape(self.images.bw_image)))
        self.grain_list = []
        self.num_grains = 0

    def make_grain(self, x, y, w, h, center, area, type):
        grain = {'id': len(self.grain_list),
                'x1': x,
                'y1': y,
                'x2': x + w,
                'y2': y + h,
                'bbox': [int(x), int(y), int(w), int(h)],
                'center': center,
                'area': area,
                'features': None,
                'type': type}

        self.grain_list.append(grain)
        if type == 0:
            grain_img = self.images.bw_image[grain['y1']:grain['y2'], grain['x1']:grain['x2']]
            mask = self.grain_mask(grain['id'])
            _, otsu_val = utils.multi_otsu(grain_img, 1, mask)
            _, otsu_val = utils.multi_otsu(grain_img, 1, mask)
            if len(otsu_val) == 0:
                grain['features'] = 0
            else:
                _, thresh_im = cv2.threshold(grain_img, otsu_val[0] - 15, 255, cv2.THRESH_BINARY_INV)
                feature_mask = cv2.bitwise_and(thresh_im, thresh_im, mask=mask)
                feature_counts, feature_markers = cv2.connectedComponents(feature_mask)
                grain['features'] = feature_counts - 1
                feature_markers[feature_markers != 0] = grain['id']
                #self.add(np.uint8(feature_markers), (y, x), 2)
        return grain

    def add(self, marker, coords, index):
        height, width = np.shape(marker)
        y, x = coords
        self.map[index, y:y+height, x:x+width] = marker

    def grain_mask(self, id):
        grain = self.grain_list[id]
        canvas = self.map[grain['type'], grain['y1']:grain['y2'], grain['x1']:grain['x2']].copy()
        canvas[canvas == id] = 255
        canvas[canvas != 255] = 0
        return np.uint8(canvas)

    def update(self, segment):
        seg = self.images.seg_list[segment]
        x_coord = seg['coords'][0]
        y_coord = seg['coords'][1]
        prim_map_seg = self.map[0][y_coord - 800:y_coord, x_coord - 800:x_coord]
        sec_map_seg = self.map[1][y_coord - 800:y_coord, x_coord - 800:x_coord]
        img = cv2.imread(seg['name'])
        primary_mask, secondary_mask, foreground_mask = self.images.get_masks(segment)
        primary_mask[prim_map_seg > 1] = 0
        secondary_mask[sec_map_seg > 1] = 0

        rgb_otsu = self.images.RGB_otsu(img)
        counts, marker, stats, centeroids = utils.watershed(primary_mask, rgb_otsu)
        marker[marker > 1] += self.num_grains
        marker[marker <= 1] = 0
        self.num_grains += counts
        self.map[0][y_coord - 800:y_coord, x_coord - 800:x_coord] = cv2.bitwise_or(prim_map_seg.astype(np.uint8),
                                                                                   marker.astype(np.uint8))

        for i in range(1, counts):
            x, y, w, h, area = stats[i]
            center = (np.uint32(centeroids[i, 0] + x_coord - 800), np.uint32(centeroids[i, 1] + y_coord - 800))
            new_grain = self.make_grain(x, y, w, h, center, area, 0)

        counts, marker, stats, centeroids = utils.watershed(secondary_mask, rgb_otsu)
        marker[marker > 1] += self.num_grains
        marker[marker <= 1] = 0
        self.num_grains += counts
        self.map[1][y_coord - 800:y_coord, x_coord - 800:x_coord] = cv2.bitwise_or(sec_map_seg.astype(np.uint8),
                                                                                   marker.astype(np.uint8))

        for i in range(1, counts):
            x, y, w, h, area = stats[i]
            center = (np.uint32(centeroids[i, 0] + x_coord - 800), np.uint32(centeroids[i, 1] + y_coord - 800))
            new_grain = self.make_grain(x, y, w, h, center, area, 0)

