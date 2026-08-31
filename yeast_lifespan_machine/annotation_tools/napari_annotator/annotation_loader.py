import atexit
from contextlib import redirect_stdout
import io
import os
import threading
import queue
import time
import numpy as np
from queue import Queue, Empty

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import hyperstack_compression, stack_utils
from yeast_lifespan_machine.analysis import media_utils
from .annotation import Annotation


class AnnotationLoader:
    ''' Simple queue to keeep images/annotations loaded in mem in a queue '''
    DATA_PATH = os.path.join(os.path.dirname(__file__), '.data')
    def __init__(self, data_path=DATA_PATH, close_at_exit=True):
        MAX_LIMIT = 30
        self.num_workers = 5
        self.local_path = os.path.join(data_path, 'tmp_cache')
        self.remote_path = os.path.join(data_path, 'mounted_share')
        self.cleanup_tasks = []

        self.db_lock = threading.Lock()
        self.catcher_queue = Queue() ## Q of catcher_ids to load
        self.results = Queue()
        self.working_threads = [None for i in range(self.num_workers)]
        self.timers = [None for i in range(self.num_workers)]
        self.stale_results = set() # ids that we should not use

        if close_at_exit:
            atexit.register(self.close)

    def close(self):
        self.empty_catcher_queue()
        self.empty_workers()
        print('Waiting on working threads...', end='')
        for th in self.working_threads:
            if th is not None:
                th.join()
        print('Done!')

    def empty_workers(self):
        for thread_id, th in enumerate(self.working_threads):
            if th is not None:
                self.stale_results.add(thread_id)
        while 'READY' in self.timers:
            self.get_next(timeout=1, skip_stale=False)

    def empty_catcher_queue(self):
        while True:
            try:
                self.catcher_queue.get_nowait()
            except queue.Empty:
                return

    def fill_catcher_queue(self, catcher_id_list):
        for c in catcher_id_list:
            self.catcher_queue.put(c)
        self.refill_workers()

    def restart_queue(self, catcher_id_list):
        self.empty_catcher_queue()
        self.empty_workers()
        self.fill_catcher_queue(catcher_id_list)

    def refill_workers(self):
        while True:
            if None not in self.working_threads:
                break
            try:
                c = self.catcher_queue.get(timeout=.01)
            except queue.Empty:
                return
            else:
                self.preload_annotation(c)

    def _preload_annotation(self, catcher_id, thread_id, cleanup_tasks=()):
        ''' Function to be run in a thread that loads images in a queue
        and sets any attributes of the annotation that should be set.

        This is the function that should be customized to do different things.
        '''
        a = Annotation()
        a.catcher_id = catcher_id
        with self.db_lock:
            try:
                c = ylm.db.models.ProcessedCatcher.objects.get(id=catcher_id)
                a.experiment_name = str(c.experiment.name)
                a.catcher_name = str(c.name)
                a.catcher_id = int(c.id)
                a.channel_number = int(c.channel.channel_number)
                a.strain_name = str(c.channel.strain.name)
                a.media = str(media_utils.get_media_from_channel(c.channel))
                a.failed = bool(c.failed)
                a.img = img = c.load(tif=False)
            except Exception as e:
                self.results.put((thread_id, e))
                self.timers[thread_id] = None
                return
        try:
            # Create the focused stack and max z-projections of any
            # fluorescent channels
            #
            # WARNING: Assumes the brightfield image is the first channel.
            # TZCYX
            bf = img[:,:,0,:,:]
            bf = stack_utils.focus_stack(np.squeeze(bf))
            bf = np.reshape(
                bf, (bf.shape[0], 1, 1, bf.shape[1], bf.shape[2]))

            proj = np.max(img, axis=1, keepdims=True)

            a.focused_stack = np.concatenate(
                (bf, proj[:,:,1:]), axis=2)

        except Exception as e:
            self.results.put((thread_id, e))
        else:
            self.results.put((thread_id, a))
        finally:
            self.timers[thread_id] = 'READY'
        for f in cleanup_tasks:
            f()

    def preload_annotation(self, catcher_id):
        ''' Start a thread to load an image'''
        next_available_thread_id = self.working_threads.index(None)
        t = threading.Thread(
            target=self._preload_annotation,
            args=(catcher_id, next_available_thread_id, self.cleanup_tasks)
            )
        t.start()
        self.timers[next_available_thread_id] = time.perf_counter()
        self.working_threads[next_available_thread_id] = t

    def _clear_results(self, thread_id):
        if self.working_threads[thread_id] is None:
            return
        self.working_threads[thread_id].join()
        self.working_threads[thread_id] = None
        self.timers[thread_id] = None

    def get_next(self, *args, skip_stale=True, **kwargs):
        try:
            thread_id, result = self.results.get(*args, **kwargs)
        except Empty:
            t1 = time.perf_counter()
            print('Workers:')
            print(f'    {self.catcher_queue.qsize()} annotations in queue')
            for i, (t, th) in enumerate(zip(self.timers, self.working_threads)):
                if t is None:
                    t_string = 'idle'
                elif t == 'READY':
                    t_string = 'READY'
                else:
                    t_string = f'{t1 - t} seconds'
                print(f'   Worker <{i}>: {th}  -- {t_string}')
            raise TimeoutError('Timed out waiting for working threads')
        self._clear_results(thread_id)
        self.refill_workers()
        if thread_id not in self.stale_results:
            if isinstance(result, Exception):
                raise result
            return result
        self.stale_results.remove(thread_id)
        if skip_stale:
            return self.get_next(*args, **kwargs)
        else:
            return None

if __name__ == '__main__':
    test()
