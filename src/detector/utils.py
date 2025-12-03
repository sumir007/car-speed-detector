def resize_image(image, width, height):
    return cv2.resize(image, (width, height))

def draw_bounding_box(image, box, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

def calculate_euclidean_distance(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))