import numpy as np
import cv2
import time
from copy import copy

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

    if mask is not None:
        vals = image[mask > 0]
    else:
        vals = image.ravel()
    total_mean = float(vals.mean())
    total_pixels = vals.size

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
        if limit is not None:
            val_range = range(*list(limit[iter]))
        else:
            val_range = range(lower + 1, upper)
        for val in val_range:
            cur_var = b_var[val - lower - 1]
            if cur_var != 0:
                if iter != num_thresh - 1:
                    final_var, final_thresh = calc_var(iter=iter + 1, lower=val, upper=orig_upper,
                                                       var=var + cur_var, limit=limit)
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
    bin_size = num_thresh
    while 1:
        num_bin = int(256 / bin_size)
        upper = num_bin
        hist = cv2.calcHist([image], [0], mask, [num_bin], [0, 256]).flatten()

        prob = hist / total_pixels
        inten_sum = np.multiply(np.linspace(0, 256, num_bin), hist)
        end_thresh = otsu_eq(prob, inten_sum, hist, True)
        max_var, thresh_val = calc_var(upper=upper, limit=limit)
        var_ar.append(max_var)
        if bin_size != 1:
            thresh_val = [int((j * bin_size)) for j in thresh_val]
            u_lim = np.array(thresh_val[::-1]) + bin_size
            bin_size = int(bin_size / 2)
            l_lim = np.array(thresh_val[::-1]) / bin_size
            u_lim = u_lim / bin_size
            limit = list(zip(l_lim.astype(int), u_lim.astype(int)))
        else:
            break

    return var_ar, thresh_val


def multi_otsu_2(image, num_thresh=1, mask=None):
    '''
    Finds n Otsu threshold values, where n is set by the user

    Attributes:
    :param image: image to be thresholded
    :param num_thresh: number of thresholds
    :param mask: (optional) if provided, the image will only be thresholded using values within the mask
    :return: the maximum variance values and threshold parameters
    '''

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

        if limit is not None:
            val_range = range(*list(limit[iter]))
        else:
            val_range = range(lower + 1, upper)
        for val in val_range:
            cur_var = b_var[val - lower - 1]
            if cur_var != 0:
                if iter != num_thresh - 1:
                    final_var, final_thresh = calc_var(iter=iter + 1, lower=val, upper=orig_upper,
                                                       var=var + cur_var, limit = limit)
                    if final_var > max_var:
                        max_var = final_var
                        max_thresh = final_thresh + [val]
                else:
                    final_var = var + cur_var + end_thresh[val]
                    if final_var > max_var:
                        max_var = final_var
                        max_thresh = [val]
        return max_var, max_thresh

    total_mean = np.mean(image)
    var_ar = []
    hist = cv2.calcHist([image], [0], mask, [256], [0, 256]).flatten()
    total_pixels = np.sum(hist)

    if num_thresh > 1:
        prob = hist / total_pixels
        u_lim = [int(total_mean), 256]
        inten_val = np.arange(256)

        for i in range(num_thresh - 2):
            new_lim = []
            prev_lim = 0

            for l in range(len(u_lim)):
                lim = u_lim[l]
                l_prob = prob[prev_lim:lim] / sum(prob[prev_lim:lim])
                l_mean = int(np.dot(inten_val[prev_lim:lim], l_prob))
                new_lim.append(l_mean)
                prev_lim = lim
            u_lim = new_lim
            u_lim.append(256)

        l_lim = copy(u_lim)
        u_lim = np.array(u_lim)/ num_thresh
        l_lim.insert(0, 0)
        l_lim = np.array(l_lim[:-1]) / num_thresh
        limit = list(zip(l_lim.astype(int), u_lim.astype(int)))
        print(np.array(limit) * num_thresh)

    else:
        limit = None

    bin_size = num_thresh
    while 1:
        num_bin = int(256 / bin_size)
        upper = num_bin
        hist = cv2.calcHist([image], [0], mask, [num_bin], [0, 256]).flatten()

        prob = hist / total_pixels
        inten_sum = np.multiply(np.linspace(0, 256, num_bin), hist)
        end_thresh = otsu_eq(prob, inten_sum, hist, True)
        max_var, thresh_val = calc_var(upper=upper, limit=limit)
        var_ar.append(max_var)
        if bin_size != 1:
            thresh_val = [int((j * bin_size)) for j in thresh_val]
            u_lim = np.array(thresh_val[::-1]) + bin_size
            bin_size = int(bin_size / 2)
            l_lim = np.array(thresh_val[::-1]) / bin_size
            u_lim = u_lim / bin_size
            limit = list(zip(l_lim.astype(int), u_lim.astype(int)))
        else:
            break

    return var_ar, thresh_val

image = cv2.imread('cat6.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
ret, mask = cv2.threshold(image, 250, 255, cv2.THRESH_BINARY_INV)

start_time = time.time()
variance, thresh_val = multi_otsu(image, num_thresh=6, mask = mask)
final_time = time.time() - start_time
print(final_time)
print(thresh_val)
#start_time = time.time()
#variance, thresh_val = multi_otsu_2(image, num_thresh=5, mask = mask)
#final_time = time.time() - start_time
#print(final_time)
#print(thresh_val)

canvas = np.zeros_like(image)

inten_val = [30, 50, 80, 100, 150, 255]

for t, val in zip(thresh_val[::-1], inten_val):
    ret, thresh_im = cv2.threshold(image, t, val, cv2.THRESH_BINARY)
    canvas = cv2.bitwise_xor(canvas, thresh_im)
    canvas = cv2.bitwise_or(canvas, thresh_im)
cv2.imshow('test', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()