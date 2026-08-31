import cv2
import threading
import time
from typing import Union, Tuple, Optional
import numpy as np

class WebcamStream:
    """Threaded camera stream class to capture frames asynchronously and prevent blocking."""
    def __init__(self, src: Union[int, str] = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.src = src
        self.width = width
        self.height = height
        self.fps = fps
        
        self.stream = None
        self.grabbed = False
        self.frame = None
        self.started = False
        self.read_lock = threading.Lock()
        self.thread = None

    def start(self) -> 'WebcamStream':
        """Opens the camera source and starts the background acquisition thread."""
        if self.started:
            return self
        
        self.stream = cv2.VideoCapture(self.src)
        if not self.stream.isOpened():
            raise IOError(f"Could not open video source: {self.src}")
            
        # Configure resolution and FPS
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.stream.set(cv2.CAP_PROP_FPS, self.fps)
        
        # Read back actual configured parameters
        self.width = int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.started = True
        self.grabbed, self.frame = self.stream.read()
        
        self.thread = threading.Thread(target=self.update, name="WebcamStreamThread", daemon=True)
        self.thread.start()
        return self

    def update(self):
        """Continuously pulls frames from the stream at the configured frame rate."""
        delay = 1.0 / self.fps
        while self.started:
            start_time = time.time()
            grabbed, frame = self.stream.read()
            
            with self.read_lock:
                self.grabbed = grabbed
                if grabbed:
                    self.frame = frame
                else:
                    # In case of camera drop, wait slightly before next read attempt
                    time.sleep(0.05)
                    
            # Cap reading speed to desired FPS
            elapsed = time.time() - start_time
            sleep_time = max(0.001, delay - elapsed)
            time.sleep(sleep_time)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Returns the last grabbed frame and success status in a thread-safe manner."""
        with self.read_lock:
            # Return a copy or just reference. OpenCV frames are numpy arrays.
            # Returning reference is fast; copying is safer but slower. Reference is fine here.
            return self.grabbed, self.frame

    def stop(self):
        """Stops the frame thread and releases VideoCapture resources."""
        if not self.started:
            return
        self.started = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.stream:
            self.stream.release()
            self.stream = None
        self.grabbed = False
        self.frame = None
