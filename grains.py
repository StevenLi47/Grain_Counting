import utils
import numpy as np
import cv2
from abc import ABC
from abc import abstractmethod

class grain_category(ABC):

    def __init__(self, marker_map, image):
        self.marker_map = marker_map
        self.image = image
        self.counts = 0
        self.centeroids = None
        self.grain_list = []

    @abstractmethod
    def find_grains(self):
        pass

    @abstractmethod
    def draw_contours(self, rgb):
        pass


class grain(ABC):
    '''
    Defines a grain object along with characteristics of the grain

    Attributes:
        id: identification number
        x: x bounding box coordinate
        y: y bounding box coordinate
        w: width of bounding box
        h: height of bounding box
        area: area of grain
    '''

    def __init__(self, marker_map, id, x, y, w, h, area):
        self.marker_map = marker_map
        self.id = id
        self.x1 = x
        self.y1 = y
        self.x2 = x + w
        self.y2 = y + h
        self.bbox = [int(x), int(y), int(w), int(h)]
        self.area = area

    @abstractmethod
    def grain_mask(self):
        pass


class secondary_grain(grain):

    def __init__(self, marker_map, id, x, y, w, h, area):
        super().__init__(marker_map, id, x, y, w, h, area)

    def grain_mask(self):
        canvas = self.marker_map.map[1, self.y1:self.y2, self.x1:self.x2].copy()
        canvas[canvas == self.id] = 255
        canvas[canvas != 255] = 0
        return np.uint8(canvas)


class secondary(grain_category):

    def __init__(self, marker_map, image):
        super().__init__(marker_map, image)

    def find_grains(self):
        self.counts, marker, stats, self.centeroids = utils.watershed(self.image.secondary_mask, self.image.rgb_otsu)
        self.marker_map.update(marker, 1)

        for i in range(1, self.counts):
            x, y, w, h, area = stats[i]
            new_grain = secondary_grain(self.marker_map, i+1, x, y, w, h, area)
            self.grain_list.append(new_grain)

    def draw_contours(self):
        '''
        Show detected grains on image
        '''
        self.image.display_im[self.marker_map.map[1] == -1] = (0, 255, 0)
        for grain in self.grain_list:
            cv2.rectangle(self.image.display_im, (grain.x1, grain.y1),
                          (grain.x2, grain.y2), (0, 255, 0))
