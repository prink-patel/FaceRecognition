import logging
import sys
import os
from datetime import datetime, timezone
from Managers.ConfigManager import ConfigManager

# Set the logging formatter to use UTC time
class UTCFormatter(logging.Formatter):
    def converter(self, timestamp):
        # Convert the timestamp to UTC
        dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        return dt.timetuple()

def setup_logger(name, overwrite=False):
    """
    Setup the logger for the application.

    Args:
        name (str): The name of the logger.
        overwrite (bool): Whether to overwrite the log file (defaults to False).

    Returns:
        logging.Logger: Configured logger instance.
    """
    config_manager = ConfigManager()
    logger = logging.getLogger(name)

    if logger.hasHandlers():
        logger.debug('Logger already configured.')
        return logger

    log_levels = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }

    base_path = "logs"

    log_file_path = os.path.join(base_path, f'{config_manager.LOGGING_FILE_PATH}.log')	
    os.makedirs(os.path.dirname(log_file_path),exist_ok=True)
    
    file_handler_level = log_levels.get(config_manager.LOGGING_LEVEL, logging.INFO)

    logger.setLevel(file_handler_level)

    # file_mode = 'w' if name =="__main__" else 'a'
    file_handler = logging.FileHandler(log_file_path, mode='a')
    console_handler = logging.StreamHandler(sys.stdout)

    formatter = UTCFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s', 
                                datefmt='%Y-%m-%d %H:%M:%S')
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    file_handler.setLevel(file_handler_level)
    console_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.debug(f'Logger configured with level: {config_manager.LOGGING_LEVEL}, log file path: {config_manager.LOGGING_FILE_PATH}')

    return logger


# import logging
# import os
# from logging.handlers import TimedRotatingFileHandler
# import shutil


# #TODO: Seprat logging for each funcitonality 
# BASE_DIR = os.getcwd()
# LOG_DIR = os.path.join(BASE_DIR, "logs")
# if os.path.exists(LOG_DIR):
#     shutil.rmtree(LOG_DIR)
# if not os.path.exists(LOG_DIR):
#     os.mkdir(LOG_DIR)
# BASE_LOGGING_FORMAT = '[%(asctime)s] %(levelname)-5s {%(module)s:%(lineno)d} - %(message)s'
# logging.basicConfig(format=BASE_LOGGING_FORMAT, datefmt='%Y-%m-%d %H:%M:%S')

# def get_logger() -> logging.Logger:
#     """Get the logger with the current filename as its name."""
#     current_filename = os.path.basename(__file__)
#     return logging.getLogger(current_filename)

# def setup_logging(log_path="server_log.log") -> logging.Logger:
#     """Setup loggers with handlers.

#     This function configures the root logger with a file handler that rotates
#     every hour. The file handler saves logs to the "logs" directory in the
#     current working directory. The logs are saved in the format
#     "OCR_log_%Y-%m-%d_%H-%M-%S.log".

#     The function also configures the root logger with a console handler that
#     prints logs with a level of WARNING or higher to the console.

#     Returns:
#         The root logger.
#     """
#     logger = get_logger()
#     logger.setLevel(logging.DEBUG)
#     logger.handlers.clear()

#     # Create file handler with rotation
#     file_handler = TimedRotatingFileHandler(
#         os.path.join(LOG_DIR, log_path),
#         when="S",
#         interval=3600,
#         backupCount=30
#     )
#     # Set the suffix for the rotated logs
#     file_handler.suffix = "%Y-%m-%d_%H-%M-%S.log"
#     # Set the format for the logs
#     formatter = logging.Formatter(
#         BASE_LOGGING_FORMAT, datefmt='%Y-%m-%d %H:%M:%S')
#     file_handler.setFormatter(formatter)
#     # Add the file handler to the logger
#     logger.addHandler(file_handler)

    
#     # Base logging 
#     console_handler = logging.StreamHandler()
#     if logger.level == logging.DEBUG:
#         console_handler.setLevel(logging.DEBUG)
#     else:
#         console_handler.setLevel(logging.WARNING)
#     # Create console handler
#     # Set the level of the console handler
#     # Add the console handler to the logger
#     logger.addHandler(console_handler)

#     return logger

# # logger = get_logger()
# # import time
# # while True:
# #     logger.info("This is an info message.")
# #     logger.warning("This is a warning message.")
# #     logger.error("This is an error message.")
# #     time.sleep(3.0)