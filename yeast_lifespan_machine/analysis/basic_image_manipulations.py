'''
Created on Mar 7, 2017

@author: natethayer
'''
import numpy as np


def crop(image, x, y, width, height):
    assert len(image.shape) == 2
    y_max, x_max = image.shape
    x=int(x)
    y=int(y)
    y_max=int(y_max)
    x_max=int(x_max)
    left = max(0,(x-width//2))
    right = min(x_max,(x+width//2))
    top = max(0,(y-height//2))
    bottom = min(y_max,(y+height//2))
    cropped_image = image[top:bottom,left:right]
    to_return = np.zeros((width,height),dtype=np.uint16)
    left_padding = min(0,(x-width//2))
    right_padding = min(0,x_max-(x+width//2))
    top_padding = min(0,(y-height/2))
    bottom_padding = min(0,y_max-(y+height//2))
#     print('x%d,y%d' % (x,y))
#     print(top, bottom, left, right)
#     print(cropped_image.shape)
#     print(to_return.shape)
#     print(-top_padding,height-bottom_padding,
#               -left_padding,width+right_padding)
    to_return[-top_padding:height+bottom_padding,
              -left_padding:width+right_padding]=cropped_image
    return to_return

def display(
        image,
        display_min, 
        display_max, 
        modify_original=False): # copied from Bi Rico
    # Here I set copy=True in order to ensure the original image is not
    # modified. If you don't mind modifying the original image, you can
    # set copy=False or skip this step.
    if not modify_original:
        image = np.array(image, copy=True)
    image.clip(display_min, display_max, out=image)
    image -= display_min
    np.floor_divide(image, (display_max - display_min + 1) / 256,
                    out=image, casting='unsafe')
    return image.astype(np.uint8)

def convert_to_eight_bit(
        image, 
        display_min, 
        display_max, 
        modify_original=False) :
    lut = np.arange(2**16, dtype='uint16')
    lut = display(lut,
            display_min, 
            display_max, 
            modify_original=modify_original)
    return np.take(lut, image)

if __name__ == '__main__':
    pass
