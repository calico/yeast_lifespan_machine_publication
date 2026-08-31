from .mocking import MockedSerialPort
import threading
import time
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()


class MockedSutter10SerialPort(MockedSerialPort):
        
    def write(self, data):
        super().write(data)
        th = threading.Thread(target=self._loop)
        th.start()  
        time.sleep(.001)

    def _loop(self):
        if len(self.buffer_in) < 1:
            return
        cmd = bytes(self.buffer_in[0:1])
        self.buffer_in = self.buffer_in[1:]
        self._handle_command(cmd)
        
    def _handle_command(self, command):
        logger.debug(f"MockedSutter10SerialPort: received command {command}")
        if command == b'\xFD':
            self._send_configuration()
        elif command == b'\xEE':
            self._online()
        else:
            self._move(command) 
    
    def _send_configuration(self, command=None):
        logger.debug(f"MockedSutter10SerialPort: sending configuration {self.configuration}")
        self.buffer_out += self.configuration
    
    def _move(self, command):
        ## Expected command:
        ## cmd  = bytes([(wheel << 7) + (speed << 4) + position])
        wheel, speed, position = command[0] >> 7, (command[0] >> 4) & 0x07, command[0] & 0x0F
        logger.debug(f"MockedSutter10SerialPort: moving wheel {wheel} to position {position} (speed={speed})")
        ## The response is just the command echoed back
        self.buffer_out += command + b'\r'

    def _online(self):
        logger.debug(f"MockedSutter10SerialPort: going online")
        self.buffer_out += b'\r'

    



        