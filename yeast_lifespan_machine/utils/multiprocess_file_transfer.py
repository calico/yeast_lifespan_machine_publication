import datetime
import filecmp
import multiprocessing as mp
import os
import queue as Q
import shutil
import time
import traceback
import warnings

try:
    from .function_with_timeout import FunctionWithTimeout
except ImportError:
    warnings.warn(
        'Unable to import FunctionWithTimeout. \n' +
        'Falling back to calling shutil.copy2 directly.' +
        'In some circumstances, we have seen this block forever.',
        UserWarning)
    FunctionWithTimeout = None

## If not available, create a logger
try:
    from .logging import LifespanLogger
    logger = LifespanLogger()
    info = logger.info
    debug = logger.debug
    warning = logger.debug
    print = logger.print

except ImportError:
    log = mp.get_logger()
    info = log.info
    debug = log.debug
    warning = log.warning


class MultiprocessFileTransferer:
    '''
    Used for executing file transfers in the backgroundself.

    Defaults to use multiprocessing_utils.FunctionWithTimeout to make sure that
    calls to shutil.copy2 do not block forever. Will fallback to calling
    shutil.copy2 directly is multiprocessing_utils module is not available.

    init arguments:
        - input_queue <mp.Queue obj> | Can optionally use an existing queue
            to use for child process

        - deletion_delay <int>| None | If None, src files will not be deleted.
            If <int>, then this is the number of minutes before the src file
            will be deleted.

            When calling the `close` method of this class, there is an optional
            keyword to immediately delete all pending deletions.

        - loop_delay <int> | Time in seconds that each child process will sleep
            when it has nothing to do. This can be used to tune how much CPU
            is burned when the child processes have nothing to do.

    Methods:

        - transfer
        - cancel_pending_transfers
        - get_pending_transfers
        - receive
        - get_messages
        - close

    Example usage:
    import os
    import time
    import multiprocessing as mp
    mp.set_start_method('spawn')

    import logging
    logger = mp.log_to_stderr()
    logger.setLevel(logging.INFO)

    ## Create test files to move around
    cwd = os.path.dirname(__file__)
    src_path = os.path.join(cwd, 'src.tmp')
    dest_path = os.path.join(cwd, 'dest.tmp')
    if not os.path.exists(src_path):
        with open(src_path, 'w') as tmp:
            tmp.write('Test File')
        info('`{}` created'.format(src_path))

    ## Initialize Network_Saving Class
    delayed_deletion = True
    test = NetworkSaving(delayed_deletion=True)
    info("Will transfer files")
    ## Request a transfer
    test.transfer(src_path, dest_path)
    time.sleep(2)
    info("Will collect messages from transfer process:")
    for m in test.get_messages():
        info(' > %s' % m)
    test.close()

    '''
    def __init__(self, input_queue=None, expected_transfer_time=30,
                 deletion_delay=None, loop_delay=.001, restart_children=False):
        self.max_child_loop_time = 10
        self.loop_delay = loop_delay
        self.expected_transfer_time = expected_transfer_time
        self.restart_children = restart_children
        if input_queue is None:
            self.input_queue = mp.Queue()
            self.transfer_results_queue = mp.Queue()
        else:
            self.input_queue = input_queue
        self.commands, self.child_commands = mp.Pipe()

        self.deletion_delay = deletion_delay
        if self.deletion_delay is not None:
            self.deletion_queue = mp.Queue()
            self.deletion_commands, self.deletion_child_commands = mp.Pipe()
            self._start_deletion_process()
        else:
            self.deletion_queue = None
            self.deletion_child = None
        self._start_transfer_process()
        return None

    def _start_transfer_process(self):
        self.child = mp.Process(
            target=network_saving_child_process,
            args=(self.input_queue,
                  self.transfer_results_queue,
                  self.child_commands),
            kwargs={'deletion_queue': self.deletion_queue,
                    'deletion_delay': self.deletion_delay,
                    'loop_delay': self.loop_delay,
                    'expected_transfer_time':
                        self.expected_transfer_time,
                    'max_loop_time' : self.max_child_loop_time},
            name='Transferer')
        self.child.start()

    def _start_deletion_process(self):
        self.deletion_child = mp.Process(
            target=delayed_deletion_child_process,
            args=(self.deletion_queue,
                  self.deletion_child_commands),
            kwargs={'loop_delay': self.loop_delay},
            name='DelayedDeletion')
        self.deletion_child.start()

    def _check_children(self, restart=True):
        ## Transfer child
        if not self.child.is_alive():
            warning('Transfer child process was unexpectedly killed')
            if restart:
                warning('Will restart transfer process...')
                self._start_transfer_process()
            else:
                raise ChildProcessError('Transfer process was killed')
        ## Deletion child
        if self.deletion_child is not None:
            if not self.deletion_child.is_alive():
                warning('Deletion child process was unexpectedly killed')
                if restart:
                    warning('Will restart deletion process...')
                    self._start_deletion_process()
                else:
                    raise ChildProcessError('Deletion process was killed')

    def transfer(self, src, dest):
        '''
        Schedule a file to be transferred.

        args:
            src <str> | file (relative or absolute) path to be transferred
            dest <str> | destination file (relative or absolute) path.
        '''
        info('Will place ({}->{}) into queue'.format(src, dest))
        self.input_queue.put((src, dest))
        return None

    def cancel_pending_transfers(self, to_cancel=()):
        '''
        Cancel pending transfers

        args:

            to_cancel <iterable> | list/tuple of transfers (src, dest) to
                to cancel. Defaults to cancelling all pending transfers.
        '''
        self._check_children(self.restart_children)
        if to_cancel == ():
            to_cancel = self.get_pending_transfers()
        if to_cancel == ():
            return None
        self.commands.send(('cancel_pending_transfers',
                           {'transfers_to_cancel': to_cancel}))
        return self.receive()

    def get_pending_transfers(self):
        '''
        Get a list of all currently pending transfers.
        Blocks until input_queue is empty.
        '''

        self._check_children(self.restart_children)
        # According to the docs, mp.Queue.empty() can
        # return True after something has been put
        # into the queue, so pause before asking.
        time.sleep(0.001)
        info('Waiting for input queue to empty...')
        while not self.input_queue.empty():
            time.sleep(0.5)

        info('Input queue empty, getting pending transfers...')
        self.commands.send(('get_pending_transfers', {}))
        pending_transfers = self.receive()
        info('received pending transfers.')

        return pending_transfers

    def get_results(self):
        '''
        Get a list of all messages from child process.

        Expected messages:
            ('timed_out', (`src`, `dest`))
            ('CORRUPTED TRANSFER', (`src`, `dest`))
            ('FAILED', (`src`, `dest`))
            ('SUCCESS', (`src`, `dest`))
        '''
        self._check_children(self.restart_children)
        results = []
        while not self.transfer_results_queue.empty():
            results.append(self.transfer_results_queue.get_nowait())
        return results


    def receive(self, timeout=None):
        '''
        Receive a response from the child process.

        This should be used instead of self.commands.recv() because this
        could potentially block forever if the child process is stuck.

        This will raise a TimeoutError if a response is not received from
        the child process in `timeout` seconds.
        '''
        self._check_children(self.restart_children)
        if timeout is None:
            timeout = self.expected_transfer_time
        if self.commands.poll(timeout):
            return self.commands.recv()
        else:
            raise TimeoutError('Transfer Child process timed out.')

    def get_deletion_messages(self):
        '''Get a list of messages from deletion child process'''
        self._check_children(self.restart_children)
        if self.deletion_queue is None:
            return None ## No child process
        self.deletion_commands.send(('get_messages', {}))
        return self.receive_deletion()

    def get_pending_deletions(self):
        '''
        Get a list of all currently pending deletions.
        '''
        self._check_children(self.restart_children)
        self.deletion_commands.send(('get_pending_deletions', {}))
        return self.receive_deletion()

    def cancel_pending_deletions(self, to_cancel=()):
        '''
        Cancel pending deletions

        args:

            to_cancel <iterable> | list/tuple of transfers (src, dest) to
                to cancel. Defaults to cancelling all pending transfers.
        '''
        self._check_children(self.restart_children)
        if to_cancel == ():
            to_cancel = self.get_pending_deletions()
        if to_cancel == ():
            return None
        self.deletion_commands.send(('cancel_pending_deletions',
                            {'deletions_to_cancel': to_cancel}))
        return self.receive_deletion(timeout=120)

    def schedule_deletion(self, file_name, current_time=None, delta=0):
        '''
        Small wrapper for scheduling deletions with slightly better syntax.
        '''
        self._check_children(self.restart_children)
        if current_time is None:
            current_time = datetime.datetime.now()
        self.deletion_queue.put((file_name, current_time, delta))
        return None

    def receive_deletion(self, timeout=10):
        '''
        See doc for receive method.
        '''
        self._check_children(self.restart_children)
        if not hasattr(self, 'deletion_commands'):
            return None
        if self.deletion_commands.poll(timeout):
            return self.deletion_commands.recv()
        else:
            raise TimeoutError('Deletion queue child process timed out')

    def close(self, wait=True, cleanup_deletions=True):
        '''
        Close the child processes

        args:
            cleanup_deletions <bool> | If true and delayed_deletion == True,
                all pending deletions are changed to be deleted immediately.
                This will block until all original src files are deleted and
                then stop the delayed_deletion child process.
        '''
        if wait:
            pending_transfers = self.get_pending_transfers()
            debug(f'Will wait for {len(pending_transfers)} transfers...')
            while len(self.get_pending_transfers()) > 0:
                self.get_results()
                time.sleep(1)
            debug(f'Did wait for transfers to complete.')

        if self.deletion_queue is not None and cleanup_deletions:
            pending_deletions = self.get_pending_deletions()
            self.cancel_pending_deletions(to_cancel=pending_deletions)
            debug(f'Will delete {len(pending_deletions)} '
                   'files immediately')
            for (file_name,
                 original_time,
                 original_delta) in pending_deletions:
                self.schedule_deletion(file_name)
            debug('Will wait for deletions to complete...')
            while self.get_pending_deletions():
                time.sleep(self.loop_delay*2)
            debug('Did wait for deletions to complete.')
            debug("Will collect messages from deletion process:")
            for m in self.get_deletion_messages():
                debug(f' > {m}')
            debug("Did collect messages from deletion process.")
            debug('All deletions have been completed. Ok to close.')
        self.input_queue.put(None)
        self.child.join(self.expected_transfer_time)
        if self.deletion_queue is not None:
            self.deletion_child.join(self.loop_delay*2)

def _transfer(src=None, dst=None):
    ''' Function that will create dest file structure, transfer and compare
        destination file against the source file.

        Returns None if completed successfully. Raises IOError if filecmp.cmp
        fails.
        '''

    if os.path.isdir(src):
        raise ValueError(f'src ({src}) must be a path to a file.')

    if os.path.isdir(dst):
        raise ValueError(f'dst ({dst}) must be a path to a file.')

    if os.path.isfile(dst):
        if filecmp.cmp(src, dst):
            return None

    dest_dir, dest_fname = os.path.split(dst)

    if not os.path.exists(dest_dir) and dest_dir != '':
        os.makedirs(dest_dir)

    shutil.copy(src, dst)

    if filecmp.cmp(src, dst):
        return None
    else:
        raise IOError('File comparison failed')

def network_saving_child_process(
        input_queue,
        transfer_results_queue,
        commands,
        deletion_queue=None,
        deletion_delay=None,
        loop_delay=.001,
        expected_transfer_time=10,
        max_loop_time = 10):
    try:
        import os
        import shutil
        import time
        import queue as Q
        import multiprocessing as mp
        import filecmp
        files_to_move = []
        if FunctionWithTimeout is not None:
            transfer = FunctionWithTimeout(
                _transfer, timeout=expected_transfer_time)
        else:
            transfer = None
        initial_loop_time = 0
        current_loop_time = initial_loop_time
        last_attempted_transfer = 0
        debug('Transfer Process Started')
        while True:
            if commands.poll():
                cmd, args = commands.recv()
                info("Command received:" + cmd)
                if cmd == 'get_pending_transfers':
                    commands.send(files_to_move)
                    continue
                elif cmd == 'cancel_pending_transfers':
                    transfers_to_cancel = args['transfers_to_cancel']
                    for pending in transfers_to_cancel:
                        try:
                            canceled_transfer = files_to_move.pop(
                                files_to_move.index(pending))
                            debug(f'Canceled transfer '
                                  f'{pending[0]} -> {pending[1]}')
                        except ValueError:
                            debug(f'Unknown transfer '
                                  f'{pending[0]} -> {pending[1]}')
                    commands.send(None)
                else:
                    debug('Unkown command recieved')
                    commands.send('Unkown command')
                    continue
            try:
                file_to_move = input_queue.get_nowait()
                if file_to_move is None:  # Poison pill! Quit.
                    debug('Poison pill recieved, '
                          'will kill deletion process...')
                    if deletion_queue is not None:
                        deletion_queue.put(None)
                    break
                files_to_move.append(file_to_move)
                continue
            except Q.Empty:
                pass

            elapsed = time.perf_counter()-last_attempted_transfer
            if not files_to_move or elapsed < current_loop_time:
                time.sleep(loop_delay)
                continue
            else:
                src, dest = files_to_move.pop(0)
                debug(f'Will move {src} -> {dest}')
                last_attempted_transfer = time.perf_counter()
                try:
                    if transfer is not None:
                        transfer.call(src=src, dst=dest)
                    else:
                        ## FunctionWithTimeout is not available
                        _transfer(src=src, dst=dest)
                except Exception as e:
                    try:
                        files_to_move.append((src, dest))
                        current_loop_time = min(current_loop_time + 1,
                                                max_loop_time)
                        raise
                    except ValueError as e:
                        transfer_results_queue.put(('FAILED', (src, dest)))
                        warning(f'ValueError: {e}')
                    except PermissionError as e:
                        transfer_results_queue.put(('FAILED', (src, dest)))
                        warning(f'PermissionError: {e}')
                    except TimeoutError as e:
                        transfer_results_queue.put(
                                ('TIMED_OUT', (src, dest)))
                        warning(f'TimeoutError: {e}')
                        warning(f'Failed to move {src} -> {dest}')
                    except FileNotFoundError as e:
                        transfer_results_queue.put(('FAILED', (src, dest)))
                        warning(f'FileNotFoundError: {e}')
                    except IOError as e:
                        warning(f'IOError: {e}')
                        transfer_results_queue.put(
                                ('CORRUPTED_TRANSFER', (src, dest)))
                        warning(f'Failed to move {src} -> {dest}')
                    except Exception as e:
                        etype = type(e).__name__
                        transfer_results_queue.put(('FAILED', (src, dest)))
                        warning(f'{etype}: {e}')
                        warning(f'Failed to move {src} -> {dest}')
                else:
                    ## reset wait time
                    current_loop_time = initial_loop_time
                    transfer_results_queue.put(('SUCCESS', (src, dest)))
                    transfer_time = (
                            time.perf_counter() - last_attempted_transfer)
                    info(f'Transfer completed to {dest} '
                            '| {:.6f} seconds'.format(transfer_time))

                    if deletion_queue is not None:
                        deletion_queue.put(
                            (src, datetime.datetime.now(), deletion_delay))
        if transfer is not None:
            transfer.close()
        return None
    except Exception as e:
        logger.critical(traceback.format_exc())
        transfer.close()

def delayed_deletion_child_process(
        input_queue,
        commands,
        loop_delay=.001):
    import os
    import shutil
    import time
    import queue as Q
    messages = []
    files_to_delete = []
    debug('Deletion Process Started')
    while True:
        if commands.poll():
            cmd, args = commands.recv()
            debug("Command received:" + cmd)
            if cmd == 'get_pending_deletions':
                commands.send(files_to_delete)
                continue
            elif cmd == 'get_messages':
                commands.send(messages)
                messages = []
            elif cmd == 'cancel_pending_deletions':
                deletions_to_cancel = args['deletions_to_cancel']
                for deletion in deletions_to_cancel:
                    try:
                        canceled_deletion = files_to_delete.pop(
                            files_to_delete.index(deletion))
                        file_name, start, delta = canceled_deletion
                        debug('Canceled deletion of '
                              '{file_name} at {}'.format(file_name,
                                  start+datetime.timedelta(minutes=delta)))
                    except ValueError:
                        debug(f'Unknown deletion {deletion}')
                commands.send(None)
            else:
                warning(f'Unknown command recieved {cmd}')
                commands.send('Unknown command')
                continue
        try:
            file_to_delete = input_queue.get_nowait()
            try:
                if file_to_delete is None: #Poison pill! Quit.
                    debug('Deletion process got file poison pill, '
                          'will break')
                    break
                if file_to_delete[2] is None:
                    debug(f'Will not delete {file_to_delete[2]}')
                    continue
                debug('Will delete {} in {}'.format(file_to_delete[0],
                                                    file_to_delete[2]))
                files_to_delete.append(file_to_delete)
            except FileNotFoundError:
                pass ## File already deleted
            except Exception as e:
                warning(str(e))
                raise
            continue
        except Q.Empty:
            pass
        if not files_to_delete:
            time.sleep(loop_delay)
            continue
        else:
            ready_to_delete = next(
                (f for f in files_to_delete
                    if (datetime.datetime.now()-f[1]
                        ) > datetime.timedelta(minutes=f[2])), None)
            if ready_to_delete is None:
                time.sleep(loop_delay)
                continue
            f_path, t0, delta_t = files_to_delete.pop(
                files_to_delete.index(ready_to_delete))
            debug('{} is ready to delete'.format(ready_to_delete))
            try:
                os.remove(f_path)
            except Exception as e:
                warning(f'Failed to delete {f_path}:')
                warning(f'   {type(e).__name__}: {e}')
                messages.append(('attempted', (f_path)))
                files_to_delete.append((f_path, t0, delta_t))
                continue
            debug(f'Deleted {f_path}')
    return None

if __name__ == '__main__':
    import os
    import time
    import multiprocessing as mp
    mp.set_start_method('spawn')

    import logging
    logger = mp.log_to_stderr()
    logger.setLevel(logging.INFO)

    ## Create test files to move around
    cwd = os.path.dirname(__file__)
    src_path = os.path.join(cwd, 'src.tmp')
    dest_path = os.path.join(cwd, 'dest.tmp')
    if not os.path.exists(src_path):
        with open(src_path, 'w') as tmp:
            tmp.write('Test File')
        debug('`{}` created'.format(src_path))

    ## Initialize Network_Saving Class
    test = MultiprocessFileTransferer(deletion_delay=10)
    debug("Will transfer files")
    ## Request a transfer
    test.transfer(src_path, dest_path)
    time.sleep(2)
    debug("Will collect messages from transfer process:")
    for m in test.get_results():
        debug(f' > {m}')
    debug("Did collect messages from transfer process")

    test.close()
