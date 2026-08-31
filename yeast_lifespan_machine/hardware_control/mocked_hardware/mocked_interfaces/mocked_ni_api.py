import threading
import time
class MockedNiApi():
    def __init__(self):
        self._task_complete = False

    def get_error_info(self, error_buffer, num_bytes):
        msg = 'This is just a mocked error message'
        if error_buffer is not None:
            error_buffer.value = msg.encode('ascii')
        return len(msg)

    def create_task(self, task, task_handle):
        return 0

    def create_ao_voltage_channel(self, *args, **kwargs):
        return 0

    def create_do_channel(self, *args, **kwargs):
        return 0

    def clock_timing(self, task_handle, clock_name, rate, a1, a2, length):
        self._task_length_seconds = length / rate
        return 0

    def write_digits(self, task_handle, shape, autostart, timeout, groupby,
                     voltages, num_points_written, a1):
        num_points_written.value = shape
        return 0

    def write_voltages(self, task_handle, shape, autostart, timeout, groupby,
                     voltages, num_points_written, a1):
        num_points_written.value = shape
        return 0

    def start_task(self, task_handle):
        def f():
            time.sleep(self._task_length_seconds)
            self._task_complete = True
        th = threading.Thread(target=f)
        th.start()
        return 0

    def finish_task(self, task_handle, a):
        while not self._task_complete:
            pass
        return 0

    def stop_task(self, task_handle):
        return 0

    def clear_task(self, task_handle):
        return 0