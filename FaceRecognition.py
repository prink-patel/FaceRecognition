# import onnx 
import onnxruntime as ort
import cv2
import numpy as np
# from utils import norm_crop
from skimage import transform as trans
from multiprocessing.pool import ThreadPool
from logger import setup_logger
from Managers.ConfigManager import ConfigManager

class Recognizer:
    def __init__(self):
        self.logger = setup_logger(__name__)    
        self.config_manager = ConfigManager()

        self.providers = self.config_manager.FR_PROVIDERS
        for i in range(len(self.providers)):
            if isinstance(self.providers[i],list):
                self.providers[i] = tuple(self.providers[i])
        # self.logger.info("Providers for Face Detection Model:",self.providers)
        self.logger.info(f"Providers for Face Recognition Model: {self.providers}")
        self.logger.info("Loading the Face recognition model")
        # self.providers = ["TensorrtExecutionProvider","CUDAExecutionProvider","CPUExecutionProvider"]
        # self.providers = ["CUDAExecutionProvider","TensorrtExecutionProvider","CPUExecutionProvider"]
        # self.providers = [("TensorrtExecutionProvider",{"trt_engine_cache_enable": True,"trt_engine_cache_path": "fr_model_cache"}),"CUDAExecutionProvider",
        #                   "CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.config_manager.FACE_RECOGNIZER_MODEL_PATH,providers=self.providers)
        current_providers = self.session.get_providers()
        self.logger.info(f"Face recognition session running on: {current_providers}")

        # Determine if GPU is being used
        using_gpu = 'CUDAExecutionProvider' in current_providers
        if using_gpu:
            self.logger.info("ONNX Runtime is using a GPU.")
        else:
            self.logger.info("ONNX Runtime is not using a GPU.")
        self.logger.info("Face Recognition Model is loaded successfully")
        find_sub = False
        find_mul = False
        # model = onnx.load(self.model_file)
        # graph = model.graph
        # for nid, node in enumerate(graph.node[:8]):
        #     #self.logger.info(nid, node.name)
        #     if node.name.startswith('Sub') or node.name.startswith('_minus'):
        #         find_sub = True
        #     if node.name.startswith('Mul') or node.name.startswith('_mul'):
                # find_mul = True
                
        if find_sub and find_mul:
            #mxnet arcface model
            input_mean = 0.0
            input_std = 1.0
        else:
            input_mean = 127.5
            input_std = 127.5
        self.input_mean = input_mean
        self.input_std = input_std
        input_cfg = self.session.get_inputs()[0]
        self.arcface_dst = np.array(
        [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041]],
        dtype=np.float32)
        input_shape = input_cfg.shape
        input_name = input_cfg.name
        self.input_size = tuple(input_shape[2:4][::-1])
        self.input_shape = input_shape
        outputs = self.session.get_outputs()
        output_names = []
        for out in outputs:
            output_names.append(out.name)
        self.input_name = input_name
        self.output_names = output_names
        assert len(self.output_names)==1
        self.output_shape = outputs[0].shape
        self.warmup_steps = 10
        self.warmup()
    def warmup(self):
        dummy_input = np.random.rand(3,112,112).astype(np.float32)
        dummy_input = np.expand_dims(dummy_input, axis=0) 
        for i in range(self.warmup_steps):
            self.session.run(None,{self.input_name : dummy_input})    

    def estimate_norm(self,lmk, image_size=112,mode='arcface'):
        assert lmk.shape == (5, 2)
        assert image_size%112==0 or image_size%128==0
        if image_size%112==0:
            ratio = float(image_size)/112.0
            diff_x = 0
        else:
            ratio = float(image_size)/128.0
            diff_x = 8.0*ratio
        dst = self.arcface_dst * ratio
        dst[:,0] += diff_x
        tform = trans.SimilarityTransform()
        tform.estimate(lmk, dst)
        M = tform.params[0:2, :]
        return M

    def norm_crop(self,img, landmark, image_size=112, mode='arcface'):
        M = self.estimate_norm(landmark, image_size, mode)
        warped = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
        return warped

    
    def get(self, data):
        img,face = data
        face.crop_img = self.norm_crop(img, landmark=face.kps, image_size=self.input_size[0])
        if not face.rotation[1]: # do not find the face embedding of the face is rotated or the person do not want face to be recognized
            face.embedding = None
            # self.logger.info("Face not approved the embedding is None")
            return face
        face.embedding = self.get_feat(face.crop_img).flatten()
        return face
    
    def get_feat(self, imgs):
        if not isinstance(imgs, list):
            imgs = [imgs]
        input_size = self.input_size
        
        blob = cv2.dnn.blobFromImages(imgs, 1.0 / self.input_std, input_size,
                                      (self.input_mean, self.input_mean, self.input_mean), swapRB=True)
        net_out = self.session.run(self.output_names, {self.input_name: blob})[0]
        return net_out
    
    def predict(self,img,faces):
        pool_length =len(faces) if len(faces) <5 else 5 
        # self.logger.info(f'pool_length:{pool_length}")
        if pool_length!=0:
            pool = ThreadPool(pool_length)
            data = [(img,face) for face in faces]
            faces = pool.map(self.get,data)
            pool.close()
            pool.join()
        else:
            faces=[]
        # for i,face in enumerate(faces):
        #     temp_embedding = self.get(img,face)
        #     face.embedding = temp_embedding
        return faces
        
    # def batch_prediction(self,img,faces,batch_size=4):
    #     for i in range(0,len(faces),4):
            
        

# if __name__ == '__main__':
#     img = cv2.imread("multi-faces.jpg")
#     detector = FaceDetector(det_threshold=0.65)
#     faces = detector.detect(img)
#     recognizer = Recognizer()
#     faces = recognizer.predict(img,faces)
#     for face in faces:
#         self.logger.info(face.keys())
    