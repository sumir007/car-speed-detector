class SpeedCalculator:
    def __init__(self, fps):
        self.fps = fps  # Frames per second of the video
        self.entry_points = {}
        self.exit_points = {}

    def add_entry_point(self, car_id, entry_point):
        self.entry_points[car_id] = entry_point

    def add_exit_point(self, car_id, exit_point):
        self.exit_points[car_id] = exit_point

    def calculate_speed(self, car_id):
        if car_id in self.entry_points and car_id in self.exit_points:
            entry_point = self.entry_points[car_id]
            exit_point = self.exit_points[car_id]
            distance = self.euclidean_distance(entry_point, exit_point)
            speed = (distance * self.fps) / 1000  # Convert to km/h
            return speed
        return None

    @staticmethod
    def euclidean_distance(point1, point2):
        return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5