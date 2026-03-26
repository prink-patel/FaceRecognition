import threading
import time
import configparser
import ast
import json
import traceback
class ConfigManager:
    _instance = None

    def __new__(cls, *args, **kwargs):
        """
        This magic method is called when an instance of the class is created.
        It is used to implement the Singleton pattern, which ensures that only
        one instance of the class is created.
        """

        if cls._instance is None:
            # Create a new instance of the class if one does not exist
            cls._instance = object.__new__(cls)
        return cls._instance
    
    def __init__(self, config_file_path="config.cfg"):
        if not hasattr(self, 'initialized'):  # Ensure __init__ runs only once
            self.initialized = True
            self.load_config(config_file_path)
            self.is_running = True  
    
    def load_config(self, config_file_path):

        try:
            config = configparser.ConfigParser()
            config.read(config_file_path)
            
            # self.IS_VIDEOS = config.getboolean('CAMERACONFIGS', 'IS_VIDEO')
            self.CAMERA_DETAILS = json.loads(config.get('CAMERACONFIGS', 'CAMERA_DETAILS'))

            # Logging
            self.LOGGING_LEVEL = config.get('LOGGING', 'LOGGING_LEVEL')
            self.LOGGING_FILE_PATH = config.get('LOGGING', 'LOGGING_FILE_PATH')

            #face detection
            self.FACE_DETECTION_MODEL_PATH = str(config.get('FACE_DETECTION', 'FACE_DETECTION_MODEL_PATH'))
            self.FACE_DETECTION_THRESH = config.getfloat('FACE_DETECTION', 'FACE_DETECTION_THRESHOLD')
            self.X_ROTATION_THRESHOLD = config.getint('FACE_DETECTION', 'X_ROTATION_THRESHOLD')
            self.Y_ROTATION_THRESHOLD = config.getint('FACE_DETECTION', 'Y_ROTATION_THRESHOLD')
            self.IS_DETECT = config.getboolean('FACE_DETECTION', 'IS_DETECT')
            self.FD_PROVIDERS = ast.literal_eval(config.get('FACE_DETECTION', 'FD_PROVIDERS'))

            #face recognition
            self.FACE_RECOGNIZER_MODEL_PATH = str(config.get('FACE_RECOGNIZER', 'FACE_RECOGNIZER_MODEL_PATH'))
            self.EMBEDDINGS_FILE_PATH = config.get('FACE_RECOGNIZER', 'EMBEDDINGS_FILE_PATH')
            self.PERSON_LIST_FILE_PATH = config.get('FACE_RECOGNIZER', 'PERSON_LIST_FILE_PATH')
            self.MATCHING_THRESHOLD = config.getfloat('FACE_RECOGNIZER', 'MATCHING_THRESHOLD')
            self.IS_RECOGNIZE = config.getboolean('FACE_RECOGNIZER', 'IS_RECOGNIZE')
            self.FR_PROVIDERS = ast.literal_eval(config.get('FACE_RECOGNIZER', 'FR_PROVIDERS'))

            #face emotion detection 
            # self.FACE_EMOTION_DETECTION_MODEL_PATH = str(config.get('FACE_EMOTION_DETECTION','FACE_EMOTION_DETECTION_MODEL_PATH'))
            # self.FE_PROVIDERS = ast.literal_eval(config.get('FACE_EMOTION_DETECTION', 'FE_PROVIDERS'))
            # self.IS_EMOTION = config.getboolean('FACE_EMOTION_DETECTION', 'IS_EMOTION')
            # self.FACE_EMOTION_THRESHOLD = config.getfloat('FACE_EMOTION_DETECTION', 'FACE_EMOTION_THRESHOLD')
            # self.IN_USE_CLASSES = ast.literal_eval(config.get('FACE_EMOTION_DETECTION', 'IN_USE_CLASSES'))

            #DISPLAY_METADATA
            self.IS_DISPLAY = config.getboolean('INFERENCE_METADATA', 'IS_DISPLAY')
            self.VALID_FACE_COLOR = ast.literal_eval(config.get('INFERENCE_METADATA', 'VALID_FACE_COLOR'))
            self.INVALID_FACE_COLOR = ast.literal_eval(config.get('INFERENCE_METADATA', 'INVALID_FACE_COLOR'))
            self.TEXT_COLOR = ast.literal_eval(config.get('INFERENCE_METADATA', 'TEXT_COLOR'))
            self.BACKGROUND_COLOR = ast.literal_eval(config.get('INFERENCE_METADATA', 'BACKGROUND_COLOR'))
            self.IS_SAVE_RESULTS = config.getboolean('INFERENCE_METADATA', 'IS_SAVE_RESULTS')
            self.RESULTS_PATH = config.get('INFERENCE_METADATA', 'RESULTS_PATH')
            
        except Exception as e:
            print(f"Error loading config file: {e}/n{traceback.format_exc()}")