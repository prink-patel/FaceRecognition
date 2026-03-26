from Managers.ConfigManager import ConfigManager
from logger import setup_logger
import traceback
import queue
import cv2
import time
import threading
import faiss

class CameraObject:
    def __init__(self, camera_id, camera_manager):
        """
        Initializes a CameraObject instance.
        
        :param camera_id: The unique identifier for the camera.
        :param camera_manager: The CameraManager instance that manages this camera.
        """
        self.config_manager = ConfigManager()
        self.camera_manager = camera_manager
        self.camera_id = camera_id
        self.logger = setup_logger(__name__)
        self.running = True

        # Get the stream URL and is_video flag from the camera configuration
        try:
            camera_config = self.config_manager.CAMERA_DETAILS[self.camera_id]
            self.stream_url = str(camera_config['stream_url'])
            self.is_video = bool(camera_config['is_video'])
        except KeyError as e:
            self.logger.critical(f"Camera configuration missing key: {e}")
            raise ValueError(f"Invalid configuration for camera {self.camera_id}.")

        # Validate the stream URL
        if self.stream_url is None:
            self.logger.critical(f"Camera configuration for camera {self.camera_id} has a null stream URL.")
            raise ValueError(f"Invalid configuration for camera {self.camera_id}.")

        # Initialize the frame count
        self.frame_count = 0

        # Initialize the stream
        self.stream = None
        try:
            self.initializing_stream()
        except Exception as e:
            self.logger.critical(f"Exception initializing stream for camera {self.camera_id}: {e}")
            raise e

        # Set the is_running flag
        self.is_running = True

        # Initialize the queues
        self.streamer_queue = queue.Queue(maxsize=1)
        self.face_detector_queue = queue.Queue(maxsize=1)
        self.face_recognizer_queue = queue.Queue(maxsize=1)
        self.face_emotion_queue = queue.Queue(maxsize=1)

        # initialize video writer
        if self.config_manager.IS_SAVE_RESULTS:
            self.video_writer = None
    
    def initializing_stream(self):
        """
        Initialize the video stream for the camera.

        This method attempts to open the video stream using the provided stream URL.
        It handles errors related to invalid stream URLs and failures in reading frames.
        """
        try:
            self.logger.debug(f"Initializing stream for camera {self.camera_id} with URL: {self.stream_url}")

            # Attempt to convert the stream URL to an integer if it represents a camera index
            try:
                self.stream_url = int(self.stream_url)
            except ValueError:
                self.logger.warning(f"Stream URL for camera {self.camera_id} is not an integer.")

            # Open the video stream using OpenCV
            if self.stream_url is None:
                self.logger.critical(f"Stream URL for camera {self.camera_id} is null.")
                raise ValueError(f"Invalid configuration for camera {self.camera_id}.")
            self.stream = cv2.VideoCapture(self.stream_url)

            # Check if the stream can read a frame
            if not self.stream.isOpened():
                self.logger.error(f"Error initializing stream for camera {self.camera_id}: Unable to open stream.")
                if self.stream:
                    self.stream.release()
            else:
                ret, _ = self.stream.read()
                if not ret:
                    self.logger.error(f"Error initializing stream for camera {self.camera_id}: Unable to read frames.")
                    if self.stream:
                        self.stream.release()
                else:
                    self.logger.debug(f"Stream for camera {self.camera_id} has been initialized.")
        except Exception as e:
            self.logger.error(f"Error initializing stream for camera {self.camera_id}: {e}\n{traceback.format_exc()}")

    def run(self):
        """
        Starts all the threads for the camera.

        This method starts four threads:
        1. A thread to read frames from the camera stream.
        2. A thread to detect faces in the frames.
        3. A thread to recognize faces in the frames.
        4. A thread to detect emotions from the faces in the frames.
        """
        if not self.stream:
            self.logger.error(f"Stream not initialized for camera {self.camera_id}.")
            return

        self.thread_list = []

        try:
            # Thread to read frames from the camera stream
            t1 = threading.Thread(target=self.streamer_thread, daemon=True)
            # Thread to detect faces in the frames
            t2 = threading.Thread(target=self.face_detector_thread, daemon=True)
            # Thread to recognize faces in the frames
            t3 = threading.Thread(target=self.face_recognizer_thread, daemon=True)
            # Thread to detect emotions from the faces in the frames
            # t4 = threading.Thread(target=self.face_emotion_detection_thread, daemon=True)

            self.thread_list.extend([t1, t2, t3])

            for thread in self.thread_list:
                thread.start()
        except Exception as e:
            self.logger.error(f"Error starting threads for camera {self.camera_id}: {e}\n{traceback.format_exc()}")
            self.is_running = False

    def streamer_thread(self):
        """
        This thread reads frames from the camera stream and adds them to the streamer queue.
        """
        false_ret_count = 0
        while self.is_running:
            try:
                # Read a frame from the camera stream
                ret, frame = self.stream.read()
                if not ret:
                    false_ret_count += 1
                    self.logger.warning(f"Frame read failed for camera {self.camera_id}. Attempt {false_ret_count}.")
                    if false_ret_count > 10:  # Allow a few retries before quitting
                        self.logger.error(f"Error reading frame for camera {self.camera_id}. Retrying limit reached.")
                        self.streamer_queue.put(None)
                        self.is_running = False
                        break
                    continue
                
                # Reset false_ret_count on successful read
                false_ret_count = 0
                
                data = {'frame': frame}
                # Add the frame count to the data if it's not a video
                if not self.is_video:
                    if self.streamer_queue.empty():
                        data['frame_count'] = self.frame_count
                        self.streamer_queue.put(data)
                        self.frame_count += 1
                        # self.logger.debug(f"Frame {self.frame_count} for camera {self.camera_id} added to queue.")
                else:
                    data['frame_count'] = self.frame_count
                    self.streamer_queue.put(data)
                    self.frame_count += 1
                    # self.logger.debug(f"Frame {self.frame_count} for camera {self.camera_id} added to queue.")
            
            except Exception as e:
                self.logger.error(f"Unexpected error for camera {self.camera_id}: {e}\n{traceback.format_exc()}")
                self.streamer_queue.put(None)
                self.is_running = False  # Stop the loop
                break
        self.logger.info(f"Streamer thread stopped for camera {self.camera_id}.")
    
    def face_detector_thread(self):
        """
        This thread detects faces in the frames from the camera stream.

        It reads frames from the streamer queue and adds them to the face detector queue.
        If the frame contains faces, it adds the face data to the face detector queue.
        """
        total_time = 0
        while self.is_running:
            try:
                start_time = time.time()
                data = self.streamer_queue.get()

                if data is None:
                    self.logger.debug(f"Video ended for camera {self.camera_id}")
                    self.face_detector_queue.put(None)
                    self.is_running = False
                    break

                frame = data.get('frame')
                if frame is None:
                    self.logger.warning(f"Frame data missing for camera {self.camera_id}")
                    continue

                # Detect faces in the frame
                if self.config_manager.IS_DETECT:
                    det_start_time = time.time()
                    try:
                        faces = self.camera_manager.face_detector.detect(
                            frame,
                            self.config_manager.X_ROTATION_THRESHOLD,
                            self.config_manager.Y_ROTATION_THRESHOLD
                        )
                        self.logger.debug(
                            f"Face detection time for camera {self.camera_id}: {(time.time() - det_start_time) * 1000:.2f} ms"
                        )
                        data['faces'] = faces
                    except Exception as e:
                        self.logger.error(
                            f"Error during face detection for camera {self.camera_id}: {e}\n{traceback.format_exc()}"
                        )
                        continue

                # Add the frame to the face detector queue
                self.face_detector_queue.put(data)

                # Print the fps of the face detector
                if (data['frame_count'] + 1) % 20 == 0:
                    if total_time > 0:
                        self.logger.info(
                            f"face detector fps for camera {self.camera_id}: {(20 / total_time):.2f} fps"
                        )
                    total_time = 0
                total_time += (time.time() - start_time)

            except Exception as e:
                self.logger.error(f"Unexpected error for camera {self.camera_id}: {e}\n{traceback.format_exc()}")
                try:
                    self.face_detector_queue.put(None)
                except Exception as e_put:
                    self.logger.error(
                        f"Failed to put None in face_detector_queue for camera {self.camera_id}: {e_put}"
                    )
                self.is_running = False
                break
        self.logger.info(f"Face detector thread stopped for camera {self.camera_id}.")
    
    def face_recognizer_thread(self):
        """
        This function runs the face recognition thread for a camera.
        
        It gets the frame and faces data from the face detector queue, performs face recognition, and puts the data in the face recognition queue.
        
        Args:
            None
        
        Returns:
            None
        """
        total_time = 0
        while self.is_running:
            try:
                start_time = time.time()
                data = self.face_detector_queue.get()
                if data is None:
                    self.logger.debug(f"Face detector ended for camera {self.camera_id}")
                    break
                
                if self.config_manager.IS_RECOGNIZE:
                    rec_start_time = time.time()
                    if data['frame'] is None or data['faces'] is None:
                        self.logger.warning(f"Frame or faces data missing for camera {self.camera_id}")
                        continue
                    data['faces'] = self.camera_manager.face_recognizer.predict(data['frame'],data['faces'])
                    
                    for face in data['faces']:
                        if face.embedding is None:
                            face.name = None  # if the embedding is None, set the name to None
                            continue
                        embedding = face.embedding.reshape(1,-1)
                        faiss.normalize_L2(embedding)
                        result = self.camera_manager.index_with_ids.search(embedding, 1)
                        idx = int(result[1][0][0])
                        score = result[0][0][0]
                        if score < self.config_manager.MATCHING_THRESHOLD:
                            face.name = "Unknown"
                        else:
                            face.name = self.camera_manager.person_name_list[idx]
                    self.logger.debug(f"face recognizer time for camera {self.camera_id}: {(time.time() - rec_start_time)*1000:.2f} ms")

                self.face_recognizer_queue.put(data)
                
                if (data['frame_count']+1) % 20 == 0:
                    self.logger.info(f"face recognizer fps for camera {self.camera_id}: {(20/total_time):.2f} fps")
                    total_time = 0
                total_time += (time.time() - start_time)

            except Exception as e:
                self.logger.error(f"Unexpected error for camera {self.camera_id}: {e}\n{traceback.format_exc()}")
                if data is not None:
                    self.face_detector_queue.put(None)
                self.is_running = False  # Stop the loop
                break
        self.logger.info(f"Face recognizer thread stopped for camera {self.camera_id}.")
    
    def face_emotion_detection_thread(self):
        """
        This function runs the face emotion detection thread for a camera.
        
        It gets the frame and faces data from the face recognizer queue, performs face emotion detection, and puts the data in the face emotion queue.
        
        Args:
            None
        
        Returns:
            None
        """
        total_time = 0
        
        while self.is_running:
            try:
                start_time = time.time()
                data = self.face_recognizer_queue.get()
                if data is None:
                    self.logger.debug(f"Face recognizer ended for camera {self.camera_id}")
                    self.face_emotion_queue.put(None)
                    self.is_running = False
                    break
                
                if self.config_manager.IS_EMOTION:
                    # Get the faces data from the frame
                    faces = data.get('faces')
                    if faces is None:
                        self.logger.warning(f"Faces data missing for camera {self.camera_id}")
                        continue
                    
                    # Perform face emotion detection
                    emot_start_time = time.time()
                    try:
                        data['faces'] = self.camera_manager.face_emotion_detector.predict(faces)
                        self.logger.debug(f"Face emotion detection time for camera {self.camera_id}: {(time.time() - emot_start_time)*1000:.2f} ms")
                    except Exception as e:
                        self.logger.error(f"Error during emotion detection for camera {self.camera_id}: {e}\n{traceback.format_exc()}")
                        continue
                
                # Put the data in the face emotion queue
                self.face_emotion_queue.put(data)
                
                # Print the fps of the face emotion detection
                if (data.get('frame_count', 0) + 1) % 20 == 0:
                    if total_time > 0:
                        self.logger.info(f"face emotion detection fps for camera {self.camera_id}: {(20/total_time):.2f} fps")
                    total_time = 0
                total_time += (time.time() - start_time)

            except Exception as e:
                self.logger.error(f"Unexpected error for camera {self.camera_id}: {e}\n{traceback.format_exc()}")
                try:
                    self.face_emotion_queue.put(None)
                except Exception as e_put:
                    self.logger.error(f"Failed to put None in face_emotion_queue for camera {self.camera_id}: {e_put}")
                self.is_running = False
                break
        
        self.logger.info(f"Face emotion detection thread stopped for camera {self.camera_id}.")
    
    
    def stop(self):
        try:
            self.is_running = False
            
            # Ensure all queues are processed and threads are finished
            while not self.streamer_queue.empty():
                self.streamer_queue.get()
            while not self.face_detector_queue.empty():
                self.face_detector_queue.get()
            while not self.face_recognizer_queue.empty():
                self.face_recognizer_queue.get()
            while not self.face_emotion_queue.empty():
                self.face_emotion_queue.get()
            
            # Release the video stream if it's initialized
            self.stream.release()
        
        except Exception as e:
            self.logger.error(f"Error stopping camera {self.camera_id}: {e}\n{traceback.format_exc()}")
        
        self.logger.info(f"Camera {self.camera_id} stopped.")
