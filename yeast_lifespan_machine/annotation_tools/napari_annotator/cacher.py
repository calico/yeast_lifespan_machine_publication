import collections
import json
import multiprocessing as mp
import os
import pprint
import re
import time
import warnings

import yeast_lifespan_machine.utils.multiprocess_file_transfer as ft

log = mp.get_logger()
info = log.info
debug = log.debug

def _full_path_listdir(path):
    return [os.path.join(path, x) for x in os.listdir(path)]

class Cacher():
    '''
    Cacher handles file transfers from one location to another.

    It keeps track of the set of source files to be transferred, and
    tries to maintain a cache of files at the destination. As files are
    delted from the destination cache, more file transfers are initialized.

    File transfer is performed in a different process, and files are not
    considered sucessfully transferred until this process has moved the
    file and performed a file comparison check.
    '''

    object_attributes = ['transferer', 'regex']

    def __init__(self, size, min_size, local_path,
                 remote=None, pattern=None):

        if size < min_size:
            raise ValueError('Cache size < min cache size.')

        self.size = size
        self.min_size = min_size
        self.local_path = local_path
        self.remote = remote
        self.pattern = pattern

        self.remote_paths = set()
        self.items_to_transfer = list()
        self.transferred = dict()
        self.failed = dict()

        self.transferer = ft.MultiprocessFileTransferer(
                deletion_delay=None,
                loop_delay=0.001)

        if pattern is not None:
            self.regex = re.compile(self.pattern)


        self.update_item_list()

    def __str__(self):
        return pprint.pformat(self.__dict__)

    def close(self):
        self.cleanup()
        self.transferer.close()

    def cleanup(self):
        '''
        Compare the list of transferred files to the files in the local
        cache. Remove files that are not in the transferred file list.
        '''

        if os.path.exists(self.local_path):
            files_on_disk = set(_full_path_listdir(self.local_path))
            to_remove = files_on_disk - self.get_transferred_destinations()
            for file in to_remove:
                if os.path.exists(file):
                    os.remove(file)

    def update_item_list(self):
        '''
        Generates a Set of file paths to transfer.
        Refreshes the paths associated with the remote location
        and updates the items to transfer by removing items that have
        already been transferred.
        '''

        if self.remote is None:
            return None

        self.remote_paths = set()
        if isinstance(self.remote, list) or isinstance(self.remote, set):
            self.remote_paths = set(self.remote)
        elif os.path.isdir(self.remote):
            if self.pattern is None:
                raise ValueError(
                    'Pattern must be set if `remote` is a directory')
            for file in os.listdir(self.remote):
                if re.search(self.regex, file):
                    self.remote_paths.add(os.path.join(self.remote, file))
        else:
            raise ValueError('Not sure what to do with this remote type.')

        self.items_to_transfer = list(self.remote_paths -
                                      self.get_transferred_sources())

        # Initialize failure dictionary
        self.failed = dict.fromkeys(self.items_to_transfer, 0)

    def fetch(self, n):
        '''
        Fetch n items from the remote location.
        Fetch will ignore subsequent calls while
        file transfer is in progress.
        '''

        if self.get_pending_transfers():
            info(f"Won't fetch {n} images: "
                    'still fetching previous request.')
            return

        n_to_transfer = len(self.items_to_transfer)
        if n > n_to_transfer:
            raise ValueError(f'Requested {n} transfers, '
                             f'but only {n_to_transfer} remain')

        info(f'initializing {n} transfers')
        for i in range(n):
            source_path = self.items_to_transfer[i]
            dest_name = self.create_unique_name(source_path)
            dest_path = os.path.join(self.local_path, dest_name)
            self.transferer.transfer(source_path, dest_path)

    def create_unique_name(self, path):
        return path.replace(os.sep, '__')

    def create_path_from_name(self, name):
        return name.replace('__', os.sep)

    def create_remote_path_from_local_name(self, local_name):
        return self.create_path_from_name(os.path.basename(local_name))

    def get_pending_transfers(self):
        pending = dict(self.transferer.get_pending_transfers())
        return pending

    def update_transfer_state(self):
        '''
        Since file transfer occurs in a separate process,
        must use this method instead of calling self.transferred
        directly to ensure the set of transferred items is up to date.

        Message format:
            (MESSAGE, (source_path, destination_path))
        '''

        for message in self.transferer.get_results():
            src = message[1][0]
            dst = message[1][1]
            if message[0] == 'SUCCESS':
                self.transferred[src] = dst
                try:
                    self.items_to_transfer.remove(src)
                except ValueError as e:
                    warnings.warn(f'Error removing {src}:')
                    warnings.warn(f'ValueError: {e}')
            elif message[0] == 'FAILED':
                if src in self.failed:
                    self.failed[src] += 1

    def get_failures(self):
        self.update_transfer_state()
        return self.failed

    def get_transferred(self):
        self.update_transfer_state()
        return self.transferred

    def count_transferred(self):
        '''
        Returns the number of transferred items.
        '''

        return len(self.get_transferred())

    def get_transferred_sources(self):
        '''
        Returns a set of paths to source files that were
        successfully transferred.
        '''

        return set(self.get_transferred().keys())

    def get_transferred_destinations(self):
        '''
        Returns a set of paths to where the files were
        successfully transferred.
        '''

        return set(self.get_transferred().values())

    def update_remote(self, new_remote):
        self.remote = new_remote
        self.update_item_list()

    def cancel_transfer(self, src):
        self.items_to_transfer.remove(src)
        self.failed.pop(src)

        pending = self.get_pending_transfers()
        if src in pending:
            self.transferer.cancel_pending_transfers([(src, pending[src])])
            info(f'canceled {src}...')
        else:
            info(f"didn't cancel: {src} no longer in queue.")

    def check_failures(self, max_attempts=5):
        '''
        Checks failure state of current transfers and removes them if
        they've failed more than max_attempts times.
        '''

        self.update_transfer_state()
        current_failures = {k:v for k, v in self.failed.items() if v>0}
        debug(f'Current failures: {current_failures}')
        for src, failures in self.failed.copy().items():
            if failures >= max_attempts:
                info(f"Transfer of '{src}' failed {failures} times, "
                     f'canceling transfer...')
                self.cancel_transfer(src)


    def check(self, max_attempts=5):
        '''
        Checks the local cache. If the number of items
        is less than self.min_size, fetch the number of items to get to
        self.size.

        Returns the number of untransferred items (Note that this
        includes files that are currently being transferred and have not
        completed).
        '''

        self.check_failures(max_attempts)

        n_to_transfer = len(self.items_to_transfer)
        if n_to_transfer == 0:
            return 0

        n_transferred = self.count_transferred()
        n_to_fetch = min(n_to_transfer, self.size-n_transferred)

        info(f'{n_transferred} in cache, '
             f'{n_to_transfer} in queue, '
             f'{len(self.remote_paths)} at remote location ')

        if n_transferred < self.min_size:
            info(f'Asking for {n_to_fetch} items')
            self.fetch(n_to_fetch)
        else:
            info(f'Not fetching: items transferred ({n_transferred}) '
                 f'>= min cache size ({self.min_size}).')

        return n_to_transfer

    def remove_all_transferred_files(self):
        '''
        Removes all transferred files from disk and
        clears the transferred dict.
        '''

        for file in self.get_transferred_destinations():
            self.remove_transferred_file(file)

    def remove_transferred_file(self, path):
        '''
        Removes a file from the local cache and from the set of
        transferred files.
        '''

        try:
            os.remove(path)
        except FileNotFoundError:
            warnings.warn(f'File {path} not found.')

        del self.transferred[self.create_remote_path_from_local_name(path)]

    def copy(self):
        '''
        Create a copy. All items will be the same, except
        for the transferer object and the regex object.
        '''

        new_cacher = Cacher(size=self.size,
                            min_size=self.min_size,
                            local_path=self.local_path,
                            remote=self.remote,
                            pattern=self.pattern)

        new_cacher.remote_paths = self.remote_paths.copy()
        new_cacher.items_to_transfer = self.items_to_transfer.copy()
        new_cacher.transferred = self.transferred.copy()

        return new_cacher

    def __eq__(self, other):
        '''
        Equality is defined as all attributes being equal, except
        the self.transfer and self.regex objects.
        '''

        self_dict = self.__dict__.copy()
        other_dict = other.__dict__.copy()

        for k in Cacher.object_attributes:
            self_dict.pop(k, None)
            other_dict.pop(k, None)

        return self_dict == other_dict

    def save(self, path):
        '''
        Saves the current object to a json file.
        Does not write the transfer or regex objects.
        '''

        self.get_transferred()
        save_dict = {}
        for k,v in self.__dict__.items():
            if isinstance(v, set):
                save_dict[k] = list(v)
            elif k in Cacher.object_attributes:
                continue
            else:
                save_dict[k] = v

        with open(path, 'w') as fp:
            json.dump(save_dict, fp)

    @staticmethod
    def load(path):
        '''
        Loads a saved Cacher object.
        '''

        load_dict = {}

        with open(path, 'r') as fp:
            load_dict = json.load(fp)

        new_cacher = Cacher(size=load_dict['size'],
                            min_size=load_dict['min_size'],
                            local_path=load_dict['local_path'],
                            remote=load_dict['remote'],
                            pattern=load_dict['pattern'])

        new_cacher.remote_paths = set(load_dict['remote_paths'])
        new_cacher.items_to_transfer = load_dict['items_to_transfer']
        new_cacher.transferred = load_dict['transferred']
        new_cacher.failed = load_dict['failed']

        return new_cacher
