import multiprocessing as mp
import traceback


logger = mp.get_logger()

class FunctionWithTimeout:
    def __init__(self, f, name='FunctionWithTimeout', timeout=5):
        self.f = f
        self.name = name
        self.timeout = timeout
        self._start_process()
        return None

    def call(self, *args, **kwargs):
        '''
        Pass arguments to function as you would for the normal function prototype

        e.g. :

        print(1) -> FunctionWithTimeout.call(1)
        shutil.copy2 -> FunctionWithTimeout.call(src='/path', dst='/new_path')
        '''
        self.parent_pipe.send((args, kwargs))
        if self.parent_pipe.poll(self.timeout):
            response = self.parent_pipe.recv()
            if isinstance(response, Exception):
                raise response
            return response
        else:
            self.child.terminate()
            self.child.join(self.timeout)  # Block for timeout, but not forever
            self._start_process()
            raise TimeoutError(f"function '{self.f.__name__}' timed out:\n"
                               f'args: {args}\n'
                               f'kwargs: {kwargs}\n')

    def _start_process(self):
        self.parent_pipe, self.child_pipe = mp.Pipe()
        self.child = mp.Process(
            target=child_loop,
            name=self.name,
            args=(self.f, self.child_pipe))
        self.child.start()
        return None

    def _kill_process(self):
        self.child.terminate()
        self.child.join(self.timeout)
        return None

    def close(self):
        self.parent_pipe.send(None)
        self.child.join()

    def __enter__(self):
        return self

    def __exit__(self, type, value, tb):
        self.close()
        return None


class GenericSubProcess(FunctionWithTimeout):
    def __init__(self, f, name='GenericSubProcess'):
        self.f = f
        self.name=name
        self._start_process()
        self.expected_responses = 0
        return None

    def call(self, *args, **kwargs):
        '''
        Pass arguments to function as you would for the normal function prototype

        e.g. :

        print(1) -> GenericSubProcess.call(1)
        shutil.copy2 -> GenericSubProcess.call(src='/path', dst='/new_path')
        '''
        self.expected_responses += 1
        self.parent_pipe.send((args, kwargs))

    def get_return(self, timeout=0.5):
        if not self.expected_responses:
            raise RuntimeError('No expected responses')
        if self.parent_pipe.poll(timeout):
            response = self.parent_pipe.recv()
            self.expected_responses -= 1
            if isinstance(response, Exception):
                raise response
            return response
        else:
            raise TimeoutError('No response ready')

def child_loop(f, child_pipe):
    try:
        import time
        while True:
            if child_pipe.poll():
                cmd = child_pipe.recv()
                if cmd is None:  # poison pill
                    break  # exit loop
                args, kwargs = cmd
                try:
                    response = f(*args, **kwargs)
                    child_pipe.send(response)
                except Exception as e:
                    logger.warning(traceback.format_exc())
                    child_pipe.send(e)
            else:
                time.sleep(.005)  # sleep for a little bit
    except Exception as e:
        logger.critical(traceback.format_exc())


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('spawn')

    import time
    x = FunctionWithTimeout(time.sleep, timeout=1)
    for i in [0, .5, 1, 2, 4]:
        print('sleep for %.2f (1 second timeout)' % i)
        try:
            x.call(i)
        except TimeoutError:
            print('Timed out!')
    x.close()

    import shutil
    a_name, b_name = 'Test_To_Move.txt', 'Test_Copied.txt'
    a = open(a_name, 'w')
    a.close()
    with FunctionWithTimeout(shutil.copy2, timeout=1) as x:
        ## Test successful copies
        for i in range(4):
            args = {'src':a_name,
                    'dst':b_name}
            print(args['src'], '>', args['dst'])
            try:
                r = x.call(**args)
            except Exception as e:
                print(e)
        ## Test failures
        for i in range(4):
            args = {'src':a_name+'.should_not_exist',
                    'dst':b_name}
            print(args['src'], '>', args['dst'])
            try:
                r = x.call(**args)
            except Exception as e:
                print(e)
    import os
    print('Cleaning up...')
    os.remove(a_name)
    os.remove(b_name)
