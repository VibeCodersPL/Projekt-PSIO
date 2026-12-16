import skimage as ski
import numpy as np
import cv2

im_names = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
im_names = ['10']
for name_short in im_names:
    image = cv2.imread(f'src/cards_photos/{name_short}.jpg', flags=cv2.IMREAD_GRAYSCALE)
    thresh = ski.filters.threshold_otsu(image)
    image = ((image < thresh) * 255).astype(np.uint8)
    image = ski.morphology.closing(image, footprint=ski.morphology.footprint_rectangle((9,9)))
    if name_short != '10':
        lbl = ski.measure.label(image)
        regions = ski.measure.regionprops(lbl)
        max_region = max(regions, key = lambda r : r.area)
        min_row, min_col, max_row, max_col = max_region.bbox
        image = image[min_row:max_row, min_col:max_col]
    image = cv2.resize(image,(300,550))
    cv2.imwrite(f'src/normalized_cards/{name_short}.png', image)
    
