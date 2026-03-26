import faiss
import glob
import os
import cv2
import numpy as np
from Classes.FaceDetector import FaceDetector
from Classes.FaceRecognition import Recognizer
import glob
from Managers.ConfigManager import ConfigManager
from tqdm import tqdm

import onnxruntime as ort

config_manager = ConfigManager()

session_providers = ['CUDAExecutionProvider']

face_session = ort.InferenceSession(config_manager.FACE_DETECTION_MODEL_PATH,providers=session_providers)
face_reco_session = ort.InferenceSession(config_manager.FACE_RECOGNIZER_MODEL_PATH,providers=session_providers)
face_detector = FaceDetector()
face_reco = Recognizer()
print("session is created")


numpy_list = None
names_file = open("names.txt","w+")

image_folder = r"C://Users//prink//Documents//project//FR//photos"
images = glob.glob(f"{image_folder}//*")
for image in tqdm(images):
    img = cv2.imread(image)
    faces = face_detector.detect(img,360,360)
    faces = face_reco.predict(img,faces)
    for face in faces:
        print(f"faces : {face}")
        embedding= face.embedding.reshape(1, -1)
        faiss.normalize_L2(embedding)
        if numpy_list is None:
            numpy_list = embedding
        else:
            numpy_list = np.append(numpy_list,embedding,axis=0)
        base_name = os.path.basename(image).split(".")[0]
        names_file.write(base_name)
        names_file.write("\n")
names_file.close()
np.save("embeddings.npy",numpy_list)

numpy_load = np.load("embeddings.npy")
print(numpy_load.shape)