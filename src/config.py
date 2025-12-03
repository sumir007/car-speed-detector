prototxt_path = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\MobileNetSSD_deploy.prototxt.txt"
model_path = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\mobilenet_iter_73000.caffemodel"
video_source = r"C:\Users\sumir\Desktop\New folder\car-speed-detector\test2.mp4"
entry_point = (0, 0)  # Define the entry point coordinates (x, y)
exit_point = (100, 100)  # Define the exit point coordinates (x, y)
fps = 30  # Frames per second of the video
distance_per_pixel = 0.05  # Distance represented by one pixel (in meters) for speed calculation
speed_limit = 60  # Speed limit in km/h for alerts or notifications