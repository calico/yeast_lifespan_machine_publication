import multiprocessing as mp
import logging
import datetime as dt


class LifespanLogger:
    CRITICAL = 50
    ERROR = 40
    WARNING = 30
    PRINT = 25
    INFO = 20
    DEBUG = 10
    NOTSET = 0

    def __init__(self):
        self.logger = mp.get_logger()
        self._name_levels()


    def _name_levels(self):
        logging.addLevelName(LifespanLogger.PRINT, 'MESSAGES')

    def print(self, msg):
        self.logger.log(LifespanLogger.PRINT, msg)

    def warning(self, msg):
        self.logger.log(LifespanLogger.WARNING, msg)

    def error(self, msg):
        self.logger.log(LifespanLogger.ERROR, msg)

    def error(self, msg, **kwargs):
        self.logger.error(msg, **kwargs)

    def critical(self, msg, **kwargs):
        self.logger.critical(msg, **kwargs)

    def exception(self, msg):
        self.logger.exception(msg)

    def debug(self, msg):
        self.logger.log(LifespanLogger.DEBUG, msg)

    def info(self, msg):
        self.logger.log(LifespanLogger.INFO, msg)

    def set_level(self, lvl):
        self.logger.setLevel(lvl)

    def log_to_stderr(self):
        self.logger = mp.log_to_stderr()

    def log_to_file(self, file_path):
        handler = logging.FileHandler(file_path)
        formatter = MyFormatter(fmt='%(asctime)s %(levelname)-8s %(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

class MyFormatter(logging.Formatter):
    converter=dt.datetime.fromtimestamp
    def formatTime(self, record, datefmt=None):
        ct = self.converter(record.created)
        if datefmt:
            s = ct.strftime(datefmt)
        else:
            t = ct.strftime("%Y-%m-%d %H:%M:%S")
            s = "%s.%03d" % (t, record.msecs)
        return s

