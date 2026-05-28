import math


def calculate_angle(a, b, c):
    # a,b,c = (x,y)
    ab = [a[0] - b[0], a[1] - b[1]]
    cb = [c[0] - b[0], c[1] - b[1]]

    dot = ab[0] * cb[0] + ab[1] * cb[1]
    mag_ab = math.sqrt(ab[0] ** 2 + ab[1] ** 2)
    mag_cb = math.sqrt(cb[0] ** 2 + cb[1] ** 2)

    if mag_ab * mag_cb == 0:
        return 0

    cos_angle = dot / (mag_ab * mag_cb)
    angle = math.degrees(math.acos(max(min(cos_angle, 1), -1)))

    return angle
