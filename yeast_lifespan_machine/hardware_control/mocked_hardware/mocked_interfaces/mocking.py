from io import BytesIO
import time
import threading

class MockedSerialPort():
    def __init__(self, *args, **kwargs):
        self.buffer_in = b""
        self.buffer_out = b""
        self.timeout = 3
        for k, v in kwargs.items():
            setattr(self, k, v)

    def read(self, size=1):
        t0 = time.perf_counter()
        while len(self.buffer_out) < size:
            if (time.perf_counter() - t0) > self.timeout:
                raise TimeoutError()
        bytes_read = self.buffer_out[:size]
        self.buffer_out = self.buffer_out[size:]
        return bytes_read

    def readline(self, *args, **kwargs):
        t0 = time.perf_counter()
        line_fragment = b''
        while not line_fragment.endswith(b'\n'):
            time.sleep(.001) ## allow other threads to finish
            if (time.perf_counter() - t0) > self.timeout:
                raise TimeoutError(f'Timedout unread: {self.buffer_out}')
            bytes_read = BytesIO(self.buffer_out).readline()
            self.buffer_out = self.buffer_out[len(bytes_read):]
            line_fragment += bytes_read
        return line_fragment


    def read_until(self, delim):
        t0 = time.perf_counter()
        line_fragment = b''
        while not line_fragment.endswith(delim):
            time.sleep(.001) ## allow other threads to finish
            if (time.perf_counter() - t0) > self.timeout:
                raise TimeoutError(f'Timedout unread: {self.buffer_out}, {line_fragment}')
            b = BytesIO(self.buffer_out).read()
            # b_str = b.decode('ascii')
            # delim_str = delim.decode('ascii')
            delim_idx = b.find(delim)
            if delim_idx < 0: 
                continue
            self.buffer_out, bytes_read = self.buffer_out[delim_idx+1:], b[:delim_idx+1]
            line_fragment += bytes_read
        return line_fragment


    def write(self, data):
        self.buffer_in += data
        return None

    @property
    def in_waiting(self):
        return len(self.buffer_out)

    def inWaiting(self):
        return len(self.buffer_out)


    def close(self):
        return None