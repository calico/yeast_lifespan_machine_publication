import shutil
import queue
import os

from . import concurrency_tools as ct


class NetworkTransfer:

    def __init__(self):
        self.queue = queue.Queue()

    def move(self, src, dst):
        if not os.path.exists(src):
            raise FileNotFoundError(f'{src} does not exist.')
        directory = os.path.dirname(dst)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        shutil.move(src, dst)

    def transfer(self, srcs, dsts):
        if isinstance(srcs, str):
            srcs = [srcs]
        if isinstance(dsts, str):
            dsts = [dsts]
        if len(srcs) != len(dsts):
            assert len(dsts) == 1
            dsts = dsts * len(srcs)
        for s, d in zip(srcs, dsts):
            th = ct.ResultThread(target=self.move, args=(s, d)).start()
            th.src = s
            th.dst = d
            self.queue.put(th)
        
    def check_transfers(self):
        """ Check on transfer status
        
        Returns: (
            <int> number of threads finished transferring,
            <int> number of threads still transferring,
            [exceptions_that_occured_in_transfer, ...]
        )

        """
        finished = []
        not_finished = []
        exceptions = []

        while not self.queue.empty():
            th = self.queue.get()
            if th.is_alive():
                not_finished.append(th)
            else:
                try:
                    finished.append(th.get_result(timeout=1e-6))
                except TimeoutError:
                    ## If we get a timeout error, we'll just put it back in the queue.
                    ## There seems to be some type of network issue that can cause a thread
                    ## to not be alive, but will not join/get_result. This is a workaround.
                    ## If we know how to fix when this happens, we should probably raise 
                    ## an exception and resolve this in the main process/thread. 
                    not_finished.append(th)
                except Exception as e:
                    e.src = th.src
                    e.dst = th.dst
                    exceptions.append(e)
        for th in not_finished:
            self.queue.put(th)
        return (len(finished), len(not_finished), exceptions)

    def finish_network_transfers(self, timeout=None, raise_exceptions=True):
        while not self.queue.empty():
            th = self.queue.get()
            try:
                th.get_result(timeout=timeout)
            except TimeoutError:
                raise
            except Exception as e:
                if raise_exceptions:
                    raise e
            
    def close(self):
        self.finish_network_transfers()

if __name__ == '__main__':
    import os
    s = 'delete_me.txt'
    d = 'delete_me.txt2'
    with open(s, 'w'):
        pass
    n = NetworkTransfer()
    n.transfer(s, d)

    while True:
        f, num_pending, exceptions = n.check_transfers()
        if num_pending == 0:
            break
    try:
        assert os.path.exists(d)
        assert not os.path.exists(s)
    except:
        raise
    finally:
        for p in [s,d]:
            if os.path.exists(p):
                os.unlink(p)

    ## Test exceptions
    n.transfer(s, d)
    while True:
        f, num_pending, exceptions = n.check_transfers()
        if num_pending == 0:
            break
    try:
        assert isinstance(exceptions[0], FileNotFoundError)
    except:
        raise
    finally:
        for p in [s,d]:
            if os.path.exists(p):
                os.unlink(p)
    print('We actually succeeded')
    n.close()


        
