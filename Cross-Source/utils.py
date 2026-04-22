import numpy as np


def resample_contour(points, target_n=128):
    """
    等距重采样轮廓点

    input:
        points: [N,2]

    output:
        [128,2]
    """

    points = np.array(points)

    if len(points) < 2:
        return np.zeros((target_n, 2))


    diff = np.diff(points, axis=0)

    dist = np.sqrt((diff ** 2).sum(axis=1))

    cumulative = np.insert(np.cumsum(dist), 0, 0)


    total_length = cumulative[-1]


    uniform_dist = np.linspace(0, total_length, target_n)


    new_points = []

    for d in uniform_dist:

        idx = np.searchsorted(cumulative, d)

        if idx == 0:

            new_points.append(points[0])

        elif idx >= len(points):

            new_points.append(points[-1])

        else:

            ratio = (d - cumulative[idx - 1]) / \
                    (cumulative[idx] - cumulative[idx - 1])

            interpolated = points[idx - 1] + \
                           ratio * (points[idx] - points[idx - 1])

            new_points.append(interpolated)


    return np.array(new_points)


def compute_bbox(points):
    """
    根据轮廓计算 bounding box
    """

    x_min = np.min(points[:, 0])
    x_max = np.max(points[:, 0])

    y_min = np.min(points[:, 1])
    y_max = np.max(points[:, 1])

    return x_min, y_min, x_max, y_max


def normalize_global(points, width, height):
    """
    相对整图归一化
    """

    norm = points.copy()

    norm[:, 0] /= width
    norm[:, 1] /= height

    return norm


def normalize_bbox(points):
    """
    相对目标 bbox 归一化
    """

    x_min, y_min, x_max, y_max = compute_bbox(points)

    w = x_max - x_min
    h = y_max - y_min

    norm = points.copy()

    norm[:, 0] = (norm[:, 0] - x_min) / (w + 1e-6)
    norm[:, 1] = (norm[:, 1] - y_min) / (h + 1e-6)

    return norm


def build_lwen_feature(points, width, height):
    """
    构造 LWEN 输入特征

    output:

        [128,4]

        前2维:
            global normalized

        后2维:
            bbox normalized
    """

    global_norm = normalize_global(points, width, height)

    bbox_norm = normalize_bbox(points)

    feature = np.concatenate(

        [global_norm, bbox_norm],

        axis=1

    )

    return feature