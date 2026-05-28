import numpy as np


def extract_features(landmarks):

    features = []

    for lm in landmarks:
        features.extend([lm[0], lm[1], lm[2]])

    return np.array(features)
