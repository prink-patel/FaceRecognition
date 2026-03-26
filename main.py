from Managers.CameraManager import CameraManager
from logger import setup_logger
import traceback

def main():
    camera_manager = CameraManager()
    camera_manager.run()
if __name__ == '__main__':
    main()