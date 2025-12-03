import cv2
import numpy as np

class YOLOModel:
    def __init__(self, cfg_path, weights_path, names_path):
        self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        with open(names_path, 'r') as f:
            self.class_names = [line.strip() for line in f.readlines()]
        self.car_class_id = self.class_names.index('car')
        self.confidence_threshold = 0.05  # Lowered for more detections
        self.nms_threshold = 0.2  # Lowered for more boxes

    def detect_cars(self, frame):
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (608, 608), swapRB=True, crop=False)
        self.net.setInput(blob)
        layer_names = self.net.getLayerNames()
        output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers().flatten()]
        detections = self.net.forward(output_layers)
        boxes = []
        confidences = []
        class_ids = []
        for output in detections:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > self.confidence_threshold and class_id == self.car_class_id:
                    box = detection[0:4] * np.array([w, h, w, h])
                    center_x, center_y, width, height = box.astype('int')
                    x1 = int(center_x - width / 2)
                    y1 = int(center_y - height / 2)
                    x2 = int(center_x + width / 2)
                    y2 = int(center_y + height / 2)
                    boxes.append([x1, y1, x2, y2])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes([box[:4] for box in boxes], confidences, self.confidence_threshold, self.nms_threshold)
        filtered_boxes = [boxes[i] for i in indices.flatten()] if len(indices) > 0 else []
        print(f"Detected {len(filtered_boxes)} cars")
        return filtered_boxes
