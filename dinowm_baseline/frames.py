"""Frame geometry shared by dataset conversion and the planning agent.

stable-worldmodel's DINO-WM script assumes square images, while the course frame is the two
128 px wrist views tiled side by side (128 x 256). Both the converter and the agent go through
to_square() so the world model sees identical pixels at training and at planning time.
"""
import numpy as np
from PIL import Image

LAYOUTS = ('squash', 'pad')


def to_square(frame, size=224, layout='squash'):
    """(H, W, 3) uint8 tiled frame -> (size, size, 3) uint8.

    squash: resize straight to size x size, so every patch covers image content.
    pad:    letterbox onto a black square first, keeping the aspect ratio.
    """
    frame = np.asarray(frame)
    if layout == 'pad':
        h, w = frame.shape[:2]
        side = max(h, w)
        canvas = np.zeros((side, side, 3), np.uint8)
        top, left = (side-h)//2, (side-w)//2
        canvas[top:top+h, left:left+w] = frame
        frame = canvas
    elif layout != 'squash':
        raise ValueError(f'layout must be one of {LAYOUTS}, got {layout!r}')
    if frame.shape[:2] == (size, size):
        return frame
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR))
