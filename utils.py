import numpy as np
import os
import cv2


def segment_image(image, dimensions, name):
    width, height = dimensions
    im_height, im_wid = image.shape[:2]
    segment_x_coords = np.arange(width, im_wid - im_wid % width + 1, width / 2, dtype = np.uint32)
    segment_y_coords = np.arange(height, im_height - im_height % height + 1, height / 2, dtype = np.uint32)
    prev_x, prev_y = (0, 0)
    im_counter = 0
    images = []

    for x in segment_x_coords:
        for y in segment_y_coords:
            file = name + '_{:02d}'.format(im_counter) + '.jpg'
            images.append({'name':file, 'coords':(int(x),int(y))})
            cv2.imwrite('segment/' + file, image[prev_y:y, prev_x:x])
            prev_y = np.uint32(y - height / 2)
            im_counter += 1
        prev_x = np.uint32(x - width / 2)
        prev_y = 0

    return images


def multi_otsu(image, num_thresh=1, mask=None):
    '''
    Finds n Otsu threshold values, where n is set by the user

    Attributes:
    :param image: image to be thresholded
    :param num_thresh: number of thresholds
    :param mask: (optional) if provided, the image will only be thresholded using values within the mask
    :return: the maximum variance values and threshold parameters
    '''
    limit = None
    total_mean = np.mean(image)

    def otsu_eq(prob, inten, hist, inverse=False):
        if inverse:
            cumm_hist = np.cumsum(hist[::-1])[::-1]
            cumm_inten = np.cumsum(inten[::-1])[::-1]
            cumm_prob = np.cumsum(prob[::-1])[::-1]
        else:
            cumm_hist = np.cumsum(hist)
            cumm_inten = np.cumsum(inten)
            cumm_prob = np.cumsum(prob)
        return np.multiply(cumm_prob, np.square(np.divide(cumm_inten, cumm_hist) - total_mean))

    def calc_var(iter=0, lower=0, upper=256, var=0, limit=None):
        orig_upper = upper
        upper = upper - num_thresh + iter
        b_var = otsu_eq(prob[lower:upper], inten_sum[lower:upper], hist[lower:upper])
        max_var = var
        max_thresh = []
        for val in range(lower + 1, upper):
            if limit is not None:
                if val not in range(*list(limit[iter])):
                    continue
            cur_var = b_var[val - lower - 1]
            if cur_var != 0:
                if iter != num_thresh - 1:
                    final_var, final_thresh = calc_var(iter=iter + 1, lower=val, upper=orig_upper,
                                                       var=var + cur_var)
                    if final_var > max_var:
                        max_var = final_var
                        max_thresh = final_thresh + [val]
                else:
                    final_var = var + cur_var + end_thresh[val]
                    if final_var > max_var:
                        max_var = final_var
                        max_thresh = [val]

        return max_var, max_thresh

    var_ar = []
    for i in range(1, num_thresh + 1)[::-1]:
        num_bin = int(256 / i)
        upper = num_bin
        hist = cv2.calcHist([image], [0], mask, [num_bin], [0, 256]).flatten()
        total_pixels = np.sum(hist)

        prob = hist / total_pixels
        inten_sum = np.multiply(np.linspace(0, 256, num_bin), hist)
        end_thresh = otsu_eq(prob, inten_sum, hist, True)
        max_var, thresh_val = calc_var(upper=upper, limit=limit)
        var_ar.append(max_var)
        if i != 1:
            thresh_val = [int((j * i) / (i - 1)) for j in thresh_val]
            limit = list(zip(thresh_val[::-1], [j + i for j in thresh_val[::-1]]))

    return var_ar, thresh_val


def watershed(mask, image, kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8), with_stats = True,
              remove_borders = True):
    open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=3)
    bg = cv2.dilate(open, kernel, iterations=1)
    fg = np.uint8(cv2.erode(open, kernel, iterations=1))
    unknown = cv2.subtract(bg, fg)
    if remove_borders:
        fg = cv2.rectangle(fg, (0, 0), (799, 799), 255)
    if with_stats:
        counts, markers, stats, centroids = cv2.connectedComponentsWithStats(fg)
    else:
        counts, markers = cv2.connectedComponents(fg)
    if remove_borders:
        markers[markers == 1] = 0
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)
    if with_stats:
        return counts, markers, stats, centroids
    else:
        return counts, markers