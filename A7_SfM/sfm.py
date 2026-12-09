'''
    Prof. Seokju Lee @ EL4001
    Basic code (Two-View Geometry) for Structure-from-Motion

'''

import cv2
import sys
import numpy as np
from matplotlib import pyplot as plt
import pdb

np.set_printoptions(suppress=True)


img_path = './imgs_sfm/undist/'
img1_name = '13.jpg'
img2_name = '16.jpg'

intrinsics = np.array([[2938.35015972,   0.,         1424.23326848],
                       [  0.,         2909.14831169, 1912.19728879],
                       [  0.,           0.,           1.        ]], dtype=np.float64)


#############################################################
#################### Feature Extraction #####################
#############################################################
# Load image
def load_image(img_path, img1_name, img2_name):
    img1 = cv2.imread(img_path + img1_name)
    img2 = cv2.imread(img_path + img2_name)
    img1 = cv2.cvtColor(img1,cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(img2,cv2.COLOR_BGR2RGB)
    return img1, img2


# Find feature correspondence with SIFT
def SIFT(img1, img2):
    sift = cv2.SIFT_create()
    sift = cv2.SIFT_create(nfeatures=5000)
    img1_kp, img1_des = sift.detectAndCompute(img1, None)
    img2_kp, img2_des = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(img1_des, img2_des, k=2)
    matches_good = [m1 for m1, m2 in matches if m1.distance < 0.95*m2.distance]
    sorted_matches = sorted(matches_good, key=lambda x: x.distance)

    res = cv2.drawMatches(img1, img1_kp, img2, img2_kp, sorted_matches, img2, flags=2) 
    
    # draw matches
    plt.ion(); plt.figure(figsize=(15, 15))
    plt.imshow(res)
    plt.tight_layout(); plt.show()
    return matches_good, img1_kp, img2_kp


#############################################################
################ Essential Matrix Estimation ################
#############################################################

# Preprocessing
def Estimation_E(matches_good, img1_kp, img2_kp):
    query_idx = [match.queryIdx for match in matches_good]
    train_idx = [match.trainIdx for match in matches_good]
    p1 = np.float32([img1_kp[ind].pt for ind in query_idx])
    p2 = np.float32([img2_kp[ind].pt for ind in train_idx])

    # Find Essential Matrix and Inliers with RANSAC and Intrinsics
    E, mask = cv2.findEssentialMat(p1, p2, intrinsics)

    p1 = p1[mask.ravel()==1]    # left image inlier
    p2 = p2[mask.ravel()==1]    # right image inlier

    return E, p1, p2


#############################################################
############### Essential Matrix Decomposition ##############
############### Four possible solutions from E ##############
#############################################################

def EM_Decomposition(E, p1, p2, K):
    _, R, t, mask = cv2.recoverPose(E, p1, p2, K)

    return np.hstack((R, t))


#############################################################
###### Generate 3D point by implementing Triangulation ######
#############################################################

# Rescale to Homogeneous Coordinate
def rescale_point(pts1, pts2, length):
    a = [[]]
    b = [[]]
    for i in range(length):
        tmp1 = pts1[i].flatten()
        tmp1 = np.append(tmp1, 1)
        a = np.append(a, tmp1)
        tmp2 = pts2[i].flatten()
        tmp2 = np.append(tmp2, 1)
        b = np.append(b, tmp2)
    
    a = a.reshape((length),3)
    b = b.reshape((length),3)
    return a, b


# intrinsic parameter K
def initialize_CM(CM, K):
    Rt0 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    Rt1 = K @ CM
    return Rt0, Rt1


def make_3dpoint(p1, p2, Rt0, Rt1):
    # p1, p2: (N, 3) -> (N, 2) -> (2, N)
    points1 = p1[:, :2].T
    points2 = p2[:, :2].T

    # Triangulation
    points4D = cv2.triangulatePoints(Rt0, Rt1, points1, points2)

    # Homogeneous coordinates to 3D
    points3D = points4D[:3] / points4D[3]

    return points3D.T  # (3, N) -> (N, 3)


#############################################################
######################### visualize #########################
#############################################################
def extract_colors(img, points):
    colors = np.array([img[int(pt[1]), int(pt[0])] for pt in points])
    return colors


def visualize_3d(p3ds, colors):
    X, Y, Z = p3ds[:, 0], p3ds[:, 1], p3ds[:, 2]

    plt.ion()
    fig = plt.figure(figsize=(15, 15))
    ax = plt.axes(projection='3d')
    ax.scatter3D(X, Y, Z, c=colors/255.0, marker='o')
    ax.set_xlabel('x-axis')
    ax.set_ylabel('y-axis')
    ax.set_zlabel('z-axis')
    ax.set_xlim(np.min(X), np.max(X))
    ax.set_ylim(np.min(Y), np.max(Y))
    ax.set_zlim(np.min(Z), np.max(Z))
    plt.tight_layout(); plt.show()

    pdb.set_trace()


# main run
img1, img2 = load_image(img_path, img1_name, img2_name)
matches_good, img1_kp, img2_kp = SIFT(img1, img2)
E, p1_inlier, p2_inlier = Estimation_E(matches_good, img1_kp, img2_kp)
CameraMatrix = EM_Decomposition(E, p1_inlier, p2_inlier, intrinsics)
Rt0, Rt1 = initialize_CM(CameraMatrix, intrinsics)
p1, p2 = rescale_point(p1_inlier, p2_inlier, len(p1_inlier))
point3d = make_3dpoint(p1, p2, Rt0, Rt1)

# extract colors of inlier pixels
colors = extract_colors(img1, p1_inlier)    # use the first image's colors
visualize_3d(point3d, colors)

pdb.set_trace()
