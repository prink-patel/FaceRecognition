from typing import List, Dict, Any
import time
import cv2
import numpy as np
import os
from queue import Empty
from Objects.CameraObject import CameraObject
from Managers.ConfigManager import ConfigManager
from Classes.FaceDetector import FaceDetector
from Classes.FaceRecognition import Recognizer
from Classes.FaceEmotionDetector import FaceEmotionDetector
import traceback
import faiss
from datetime import datetime, timedelta
from logger import setup_logger
from utils import put_text_with_background


class CameraManager:
    def __init__(self) -> None:
        """
        Initializes the CameraManager instance.
        
        Loads the camera details from the configuration and initializes the face detector, face recognizer and face emotion detector.
        Also initializes the FAISS index.
        """
        self.logger = setup_logger(__name__)
        self.camera_objects = {}  # Stores the camera objects
        self.config_manager = ConfigManager()  # Configuration manager
        self.face_detector = FaceDetector()  # Face detector
        self.face_recognizer = Recognizer()  # Face recognizer
        # self.face_emotion_detector = FaceEmotionDetector()  # Face emotion detector
        self.initialize_faiss()  # Initialize the FAISS index
        self.running = True  # Control loop termination
        self.logger.debug('CameraManager initialized.')

    def run(self):
        """
        This method runs the camera manager.
        
        It reads frames from the streamer queue and adds them to the face detector queue.
        If the frame contains faces, it adds the face data to the face detector queue.
        """
        
        for camera_id in self.config_manager.CAMERA_DETAILS:
            camera_object = CameraObject(camera_id,self)
            camera_object.run()
            self.camera_objects[camera_id] = camera_object

        while self.running:
            try:
                for camera_id in list(self.camera_objects.keys()):
                    if self.camera_objects[camera_id].is_running:
                        
                        while self.camera_objects[camera_id].face_recognizer_queue.empty():
                            time.sleep(0.001)
                        
                        data = self.camera_objects[camera_id].face_recognizer_queue.get()
                        
                        if self.config_manager.IS_SAVE_RESULTS:
                            if self.camera_objects[camera_id].video_writer is None:
                                self.camera_objects[camera_id].save_folder_path = f"results/{camera_id}/{camera_id}_{int(time.time())}.avi"
                                os.makedirs(os.path.dirname(self.camera_objects[camera_id].save_folder_path), exist_ok=True)
                                self.camera_objects[camera_id].video_writer = cv2.VideoWriter(self.camera_objects[camera_id].save_folder_path, cv2.VideoWriter_fourcc(*'XVID'), 2, (data['frame'].shape[1], data['frame'].shape[0])) 

                        if self.config_manager.IS_DISPLAY or self.config_manager.IS_SAVE_RESULTS:
                            frame = data['frame']
                            if data is None:
                                self.logger.debug(f"video ended for camera {camera_id}")
                                self.camera_objects[camera_id].stop()
                                del self.camera_objects[camera_id]
                                break

                            faces = data['faces']
                            if len(faces) > 0:
                                for face in faces:
                                    bbox = face.bbox.astype(int)  # Convert bbox to integer for drawing
                                    x1, y1, x2, y2 = bbox
                                    score = face.det_score
                                    rotation = face.rotation
                                    name = face.name
                                    emotion = face.emotion
                                    emotion_conf = face.emotion_conf
                                    
                                    # Draw bounding box
                                    if rotation[1]:
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), self.config_manager.VALID_FACE_COLOR, 2)
                                        put_text_with_background(frame,f"score:{score:.2f}",(x1, y1+10),font=cv2.FONT_HERSHEY_SIMPLEX,text_color=self.config_manager.TEXT_COLOR,bg_color=self.config_manager.VALID_FACE_COLOR,padding_ratio=0.00002,ratio=0.00055)
                                    else:
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), self.config_manager.INVALID_FACE_COLOR, 2)
                                        put_text_with_background(frame,f"score:{score:.2f}",(x1, y1+10),font=cv2.FONT_HERSHEY_SIMPLEX,text_color=self.config_manager.TEXT_COLOR,bg_color=self.config_manager.INVALID_FACE_COLOR,padding_ratio=0.00002,ratio=0.00055)
                                    
                                    if name is not None:
                                        put_text_with_background(frame,f"{name}",(x1, y1-5),font=cv2.FONT_HERSHEY_SIMPLEX,text_color=self.config_manager.TEXT_COLOR,bg_color=self.config_manager.BACKGROUND_COLOR,padding_ratio=0.00002,ratio=0.00055)
                                    
                                    # if emotion is not None:
                                    #     put_text_with_background(frame,f"{emotion} | {(emotion_conf)*100:.2f}%",(x1, y2-5),font=cv2.FONT_HERSHEY_SIMPLEX,text_color=self.config_manager.TEXT_COLOR,bg_color=self.config_manager.BACKGROUND_COLOR,padding_ratio=0.00002,ratio=0.00055)
                            
                            if self.config_manager.IS_DISPLAY:
                                cv2.imshow(f"Camera {camera_id}", frame)
                                # self.logger.debug(f"Displayed frame for camera {camera_id}.")
                                
                                # Check for user interrupt
                                if cv2.waitKey(1) == ord('q'):
                                    self.stop()
                                    break
                            
                            if self.config_manager.IS_SAVE_RESULTS:
                                self.camera_objects[camera_id].video_writer.write(frame)

            except KeyboardInterrupt:
                self.stop()
                if self.config_manager.IS_SAVE_RESULTS:
                    for camera_id in self.camera_objects:
                        self.camera_objects[camera_id].video_writer.release()
                break

            except Exception as e:
                self.logger.error(f"Error in camera manager: {e}\n{traceback.format_exc()}")
                self.stop()
                break

    
    def initialize_faiss(self):
        """
        Initializes the FAISS library for indexing face embeddings.
        
        This method reads the person list file and loads the embeddings and names into the FAISS index.
        """
        self.person_name_list = []
        try:
            # Read the person list file
            with open(self.config_manager.PERSON_LIST_FILE_PATH,"r") as f:
                for line in f:
                    self.person_name_list.append(line.strip())
        except Exception as e:
            self.logger.error(f"Error reading person list file: {e}\n{traceback.format_exc()}")

        # Indexing for the embeddings file for Inner Product
        self.indexing = faiss.IndexFlatIP(512)
        self.index_with_ids = faiss.IndexIDMap(self.indexing)
        # self.index_with_ids.probe = 50

        # Load the embeddings and names
        embeddings = np.load(self.config_manager.EMBEDDINGS_FILE_PATH)
        for i,embedding in enumerate(embeddings):
            embedding= embedding.reshape(1, -1)
            # Add the embedding to the index with the corresponding id
            self.index_with_ids.add_with_ids(embedding,np.array([i],dtype=np.int64))

    def stop(self):
        """
        Stops the camera manager.
        
        This method stops all the threads of the camera objects and releases all the resources.
        """
        self.running = False
        
        # Stop all the camera objects
        for camera_id in self.camera_objects:
            self.camera_objects[camera_id].stop()
        
        # Release all the resources
        if self.config_manager.IS_DISPLAY:
            cv2.destroyAllWindows()
