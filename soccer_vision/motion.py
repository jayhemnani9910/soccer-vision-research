"""How the camera moves from frame to frame."""

import cv2
import numpy as np

GREY = (640, 360)  # enough to see it


class Motion:
    """Give it the frames in order. The answer takes a pixel of the frame before to the same thing in this one."""

    def __init__(self):
        self.last = None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        grey = cv2.cvtColor(cv2.resize(image, GREY, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        last, self.last = self.last, grey
        size = np.diag([image.shape[1] / GREY[0], image.shape[0] / GREY[1], 1])
        return size @ _motion(last, grey) @ np.linalg.inv(size)


def _motion(a: np.ndarray | None, b: np.ndarray) -> np.ndarray:
    """3x3 matrix from a pixel of picture a to the same thing in picture b."""
    still = np.eye(3)
    corners = None if a is None else cv2.goodFeaturesToTrack(a, 300, 0.01, 8)
    if corners is None:
        return still
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None)
    ok = ok.ravel() == 1
    move = cv2.estimateAffinePartial2D(corners[ok], moved[ok])[0] if ok.sum() >= 6 else None
    # a matrix that squeezes the picture flat cannot be turned round
    return still if move is None or np.linalg.det(move[:, :2]) < 0.1 else np.vstack([move, [0, 0, 1]])
