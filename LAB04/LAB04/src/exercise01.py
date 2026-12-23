import numpy as np

def assign_clusters(X, centroids):
    """Vector chỉ số tâm gần nhất, hòa chọn tâm đầu."""
    X = np.asarray(X)
    centroids = np.asarray(centroids)

    distances = np.linalg.norm(
        X[:, None, :] - centroids[None, :, :],
        axis=2
    )

    return np.argmin(distances, axis=1)


def update_centroids(X, labels, old_centroids):
    """Trung bình từng nhóm. Giữ tâm cũ khi rỗng."""
    X = np.asarray(X)
    labels = np.asarray(labels)
    new_centroids = np.array(old_centroids, dtype=float, copy=True)

    for i in range(len(new_centroids)):
        if np.any(labels == i):
            new_centroids[i] = X[labels == i].mean(axis=0)

    return new_centroids


def compute_wcss(X, labels, centroids):
    """Tổng bình phương khoảng cách tới tâm được gán."""
    X = np.asarray(X)
    labels = np.asarray(labels, dtype=int)
    centroids = np.asarray(centroids)

    return float(np.sum((X - centroids[labels]) ** 2))


def kmeans_manual(X, initial_centroids, max_iter=100):
    if max_iter < 1:
        raise ValueError

    c = np.asarray(initial_centroids, dtype=float)

    for _ in range(max_iter):
        y = assign_clusters(X, c)
        new = update_centroids(X, y, c)

        if np.allclose(new, c):
            c = new
            break

        c = new

    return assign_clusters(X, c), c