import cv2
import numpy as np

def preprocess_canvas_image(img):

    # Convert RGBA to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)

    # Threshold
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    # Find digit
    coords = cv2.findNonZero(thresh)

    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)

    digit = thresh[y:y+h, x:x+w]

    # Resize while keeping aspect ratio
    size = 20

    if h > w:
        new_h = size
        new_w = int(w * size / h)
    else:
        new_w = size
        new_h = int(h * size / w)

    digit = cv2.resize(digit, (new_w, new_h))

    # Create blank image
    canvas = np.zeros((28, 28), dtype=np.uint8)

    start_x = (28 - new_w) // 2
    start_y = (28 - new_h) // 2

    canvas[start_y:start_y+new_h,
           start_x:start_x+new_w] = digit

    canvas = canvas.astype("float32") / 255.0

    canvas = canvas.reshape(1, 28, 28, 1)

    return canvas