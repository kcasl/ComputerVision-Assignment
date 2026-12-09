'''
    Prof. Seokju Lee @ EL4001

    Original code from:
    https://opencv24-python-tutorials.readthedocs.io/

    Prerequisite:
    which pip
    pip install opencv-contrib-python

    Visual application to understand camera parameters:
    If you want to study more, please try VirtualCam!
    https://github.com/kaustubh-sadekar/VirtualCam

    *Questions in the code are for self-understanding purposes, so answering them is optional.
'''

import numpy as np
import cv2 as cv
import glob, os
import pdb

np.set_printoptions(suppress=True)


################ FIND CHESSBOARD CORNERS - OBJECT POINTS AND IMAGE POINTS ################

chessboardSize = (10, 7)    # [Q] Please discuss the meaning of the paramter
# Inner corners, not squares. 10 along one side and 7 along the other gives 70 corners.
# The printed board is then 11 by 8 squares.

frameSize = (3060, 4080)    # [Q] Please discuss the meaning of the paramter
# (width, height) in pixels. calibrateCamera uses this one size for every photo.
# These photos are 3060 x 4080. The 960 x 720 pair later in the file is the lecture sample.
# I keep every photo in this same orientation, because one principal point cannot be
# the center of both 3060 x 4080 and a sideways 4080 x 3060.

# termination criteria
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)    # [Q] Please discuss why we need this "criteria".
# cornerSubPix has to know when to stop. It stops if the corner moves by less than 0.001 pixel,
# or after 30 steps. Without this it would not have an end.

# prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
objp = np.zeros((chessboardSize[0] * chessboardSize[1], 3), np.float32)
objp[:,:2] = np.mgrid[0:chessboardSize[0],0:chessboardSize[1]].T.reshape(-1,2)

size_of_chessboard_squares_mm = 25
objp = objp * size_of_chessboard_squares_mm     # [Q] Please discuss the meaning of the paramter. Specify the unit of it.
# This sets the real size of one square. The unit is millimeters.
# A corner index (i, j) becomes (25*i, 25*j, 0) mm on the board plane.
# If the print is not 25 mm, t scales and fx, fy do not, because fx and fy are in pixels.

# Arrays to store object points and image points from all the images.
objpoints = []  # 3d point in real world space  # [Q] How many points?
# 70 per accepted photo, and the same 70 points every time, with Z = 0.
# N good photos give 70*N points in this list.

imgpoints = []  # 2d points in image plane.     # [Q] How many points?
# Also 70 per accepted photo, but these are pixels, shape (70, 1, 2). Total is 70*N.
# The loop stores corners2. cornerSubPix pulls each corner onto the local saddle before the fit.

images = glob.glob('./imgs_calib/*.jpg')        # [Q] How many images?
# Every jpg directly in ./imgs_calib. The undist folder is not included.
# A photo is used only when the whole board is found, so the count can be smaller than the folder.
# This folder has 22 photos. 04.jpg, 07.jpg, 14.jpg, and 22.jpg sit in imgs_calib_held.
# Their corner error was above the rest, so they are not in the fit. The slide asks for more than 15.
# pdb.set_trace()

for image in images:

    img = cv.imread(image)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Find the chess board corners
    ret, corners = cv.findChessboardCorners(gray, chessboardSize, None)     # [Q] Please discuss the role of "findChessboardCorners()". Specify the meaning of its outputs.
    # It searches the gray image for the (10, 7) inner-corner pattern.
    # ret is True only when all 70 corners are inside the photo.
    # corners is those 70 pixel locations, in board order.

    # If found, add object points, image points (after refining them)
    if ret == True:

        objpoints.append(objp)
        corners2 = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        imgpoints.append(corners2)

        # Draw and display the corners
        cv.drawChessboardCorners(img, chessboardSize, corners2, ret)
        cv.imshow('img', img)
        cv.waitKey(1000)
    # pdb.set_trace()

cv.destroyAllWindows()
# pdb.set_trace()



############################ CALIBRATION ############################

ret, cameraMatrix, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, frameSize, None, None)
# pdb.set_trace()
'''
    *retval: Average RMS re-projection error. This should be as close to zero as possible. 0.1 ~ 1.0 pixels in a good calibration.

    [Q] Please specify the focal length (fx, fy) and the principal point (cx, cy).
    fx and fy are cameraMatrix[0, 0] and [1, 1], in pixels. cx and cy are [0, 2] and [1, 2].
    On a 3060 x 4080 photo the center is about (1530, 2040), so cx, cy should be near that,
    and fx should be close to fy. A 26 mm equivalent lens is about 3065 pixels here.
    This fit gives fx = 3099.52, fy = 3097.84, cx = 1527.99, cy = 2036.62.
    sfm.py does not use this K as-is. getOptimalNewCameraMatrix replaces fx and fy,
    and the crop origin (96, 117) is subtracted from cx and cy.
    The values pasted into sfm.py are fx = 2938.35, fy = 2909.15, cx = 1424.23, cy = 1912.20.

    [Q] Please specify the radial (k1, k2, k3) and tangential (p1, p2) distortion coefficients.
    dist is in this order: (k1, k2, p1, p2, k3) =
    (0.0829, 0.1158, -0.000324, -0.001088, -0.8226).
    k1, k2, k3 are radial. They scale a normalized pixel by 1 + k1*r^2 + k2*r^4 + k3*r^6.
    p1, p2 are tangential.

    *Tangential distortion occurs because the image-taking lens is not aligned perfectly parallel to the imaging plane.

    k2 and k3 are only really fixed if the board reaches the edges and corners of the photo.
    If the board stays in the middle, those two can grow and still fit the same corners.

    [Q] Please discuss the meaning of "rvecs" and "tvecs".
    One rvec and one tvec per photo. rvec is the rotation, stored as a 3-vector (Rodrigues).
    The lecture writes that same rotation as a 3x3 matrix R. tvec is the translation t.
    They move a board point into the camera frame: X_cam = R*X + t.
    They change when the phone moves. K and dist do not.

'''


############################ UNDISTORTION ############################
newCameraMatrix, roi = cv.getOptimalNewCameraMatrix(cameraMatrix, dist, frameSize, 1, frameSize)
x, y, w, h = roi

### for calib samples ###
for image in images:
    print("saving undistorted calib sample: {}".format(image) )

    img = cv.imread(image)
    dst = cv.undistort(img, cameraMatrix, dist, None, newCameraMatrix)

    dst = dst[y:y+h, x:x+w]
    cv.imwrite('./imgs_calib/undist/' + os.path.basename(image), dst)
    # pdb.set_trace()

# '''
### for SfM samples ###
for image in glob.glob('./imgs_sfm/*.jpg'):
    print("saving undistorted sfm sample: {}".format(image) )

    img = cv.imread(image)
    dst = cv.undistort(img, cameraMatrix, dist, None, newCameraMatrix)

    dst = dst[y:y+h, x:x+w]
    cv.imwrite('./imgs_sfm/undist/' + os.path.basename(image), dst)
    # pdb.set_trace()
# '''

# Calculate reprojection Error
mean_error = 0

for i in range(len(objpoints)):
    imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], cameraMatrix, dist)
    error = cv.norm(imgpoints[i].reshape(-1, 2), imgpoints2.reshape(-1, 2), cv.NORM_L2)/len(imgpoints2)
    mean_error += error

print( "total error: {}".format(mean_error/len(objpoints)) )

'''
    [Q] What is the meaning of "Reprojection Error"? Please specify the unit of it.
    Take a known board point, push it through R, t, K, and dist, and see which pixel it lands on.
    The error is the distance from that pixel to the corner the detector found. The unit is pixels.
    cv.NORM_L2 is the square root of the sum of squared distances, and the code divides by 70.
    The printed total error is the average of that over the photos.
    total error: 0.025507821411490855 (from 16 samples)

'''

print(cameraMatrix)
print(newCameraMatrix)
'''
    Original: 960 x 720
    [[692.67046753   0.         356.70654675]
     [  0.         692.26201058 474.30976317]
     [  0.           0.           1.        ]]

    Undistortion 후: 900 x 674
    [[708.44900329   0.         356.46065978]
     [  0.         714.32420939 472.46438312]
     [  0.           0.           1.        ]]

    (Pdb) dist
    array([[ 0.27700066, -1.05917982, -0.00286452, -0.00043914,  1.33467987]])

'''

pdb.set_trace()
