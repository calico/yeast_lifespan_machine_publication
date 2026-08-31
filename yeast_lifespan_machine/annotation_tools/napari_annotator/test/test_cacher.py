import multiprocessing as mp
import shutil
import unittest
import time
import os
import re
import copy
from pathlib import Path
import random
import logging

from yeast_lifespan_machine.annotation_tools.napari_annotator.cacher import Cacher


logger = mp.log_to_stderr()
#logger.setLevel(logging.INFO)
log = mp.get_logger()
info = log.info
debug = log.debug

def _full_path_listdir(path):
    return [os.path.join(path, x) for x in os.listdir(path)]

class TestCacher(unittest.TestCase):
    test_folder = 'test'
    json_path = os.path.join(test_folder, 'cacher.json')
    cache_path = os.path.join(test_folder, 'local_path')
    remote_path = os.path.join(test_folder, 'remote_path')
    remote_size = 30
    cache_size = remote_size//3
    min_cache_size = cache_size//2

    @classmethod
    def setUpClass(cls):
        cls.test_tifs = ['Pos{}_x{}_y{}.tif'.format(random.randint(0, 10),
                                                random.randint(0, 1000),
                                                random.randint(0, 1000))
                        for i in range(cls.remote_size)]
        cls.remote_paths = [os.path.join(cls.remote_path, x)
                            for x in cls.test_tifs]
        cls.remote_size = len(cls.remote_paths)

        if not os.path.exists(cls.remote_path):
            os.mkdir(cls.remote_path)

        for tif in cls.test_tifs:
            Path(os.path.join(cls.remote_path, tif)).touch()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.remote_path)

    def setUp(self):

        if not os.path.exists(TestCacher.cache_path):
            os.mkdir(TestCacher.cache_path)

        self.cacher = Cacher(size=self.cache_size,
                             min_size=self.min_cache_size,
                             local_path=TestCacher.cache_path,
                             remote=TestCacher.remote_path,
                             pattern='Pos\d+_x\d+_y\d+.tif')

        self.cacher_list = Cacher(size=self.cache_size,
                min_size=self.min_cache_size,
                local_path=TestCacher.cache_path,
                remote=TestCacher.remote_paths)

        self.cachers = [self.cacher, self.cacher_list]

    def tearDown(self):
        try:
            shutil.rmtree(TestCacher.cache_path)
        except Exception as e:
            print(f'Could not remove test image folder: {e}')

        # Call close() on all cacher objects.
        for cacher in self.cachers:
            cacher.close()

    def test_count_cacher_list(self):
        self.assertEqual(self.cacher_list.count_transferred(), 0)
        self.assertEqual(len(self.cacher_list.remote_paths),
                TestCacher.remote_size)

    def test_init(self):
        self.assertEqual(sorted(self.cacher.items_to_transfer),
                         sorted(self.cacher_list.items_to_transfer))

    def test_inversion_of_paths_and_names(self):
        names = [self.cacher.create_unique_name(x)
                    for x in self.remote_paths]
        paths = [self.cacher.create_path_from_name(x) for x in names]
        self.assertEqual(self.remote_paths, paths)

    def test_cleanup(self):
        n_to_fetch = 5
        n_to_add = 3
        self.cacher.fetch(n_to_fetch)
        self._block()

        good_files = _full_path_listdir(TestCacher.cache_path)

        # Add some files that are not in the right type.
        bad_files = []
        for _ in range(n_to_add):
            bad_file = os.path.join(TestCacher.cache_path,
                                    'bad{}.tif'.format(_))
            bad_file = os.path.join(TestCacher.cache_path,
                                    'bad{}.txt'.format(_))
            bad_file = os.path.join(TestCacher.cache_path,
                                    '.bad{}'.format(_))
            Path(bad_file).touch()
            bad_files.append(bad_file)

        # Prove the bad files are on disk
        all_files = _full_path_listdir(TestCacher.cache_path)
        for bad_file in bad_files:
            self.assertIn(bad_file, all_files)

        self.cacher.cleanup()
        all_files = _full_path_listdir(TestCacher.cache_path)
        self.assertEqual(sorted(self.cacher.get_transferred_destinations()),
                         sorted(all_files))


    def test_update_item_list(self):
        n_to_fetch = 2

        self.assertEqual(len(self.cacher.items_to_transfer),
                         TestCacher.remote_size)

        self.cacher.fetch(n_to_fetch)
        self._block()
        transferred = os.listdir(TestCacher.cache_path)

        # Set the remote to the cache and update the list.
        # It should now contain the two files moved there.
        self.cacher.update_remote(TestCacher.cache_path)

        self.assertEqual(sorted(transferred),
                         sorted([os.path.basename(x)
                             for x in self.cacher.items_to_transfer]))

    def test_update_excludes_transferred(self):
        n_to_fetch = 2

        self.cacher.fetch(n_to_fetch)
        self._block()
        transferred = set([self.cacher.create_path_from_name(x)
                            for x in os.listdir(TestCacher.cache_path)])

        expect_in_list = list(set(TestCacher.remote_paths) - transferred)

        self.cacher.update_remote(TestCacher.remote_path)

        self.assertEqual(sorted(self.cacher.items_to_transfer),
                         sorted(expect_in_list))

    def test_count(self):
        self.assertEqual(self.cacher.count_transferred(), 0)

    def test_fetch(self):
        n_to_fetch = TestCacher.remote_size

        self.cacher.fetch(n_to_fetch)
        self._block()

        self.assertEqual(self.cacher.count_transferred(), n_to_fetch)

    def test_update_transferred(self):
        n_to_fetch = 2

        self.assertEqual(len(self.cacher.get_transferred()), 0)

        self.cacher.fetch(n_to_fetch)
        self._block()

        self.assertEqual(len(self.cacher.get_transferred()), n_to_fetch)

        transferred = [x for x in os.listdir(TestCacher.cache_path)
                if re.search('\.tif', x)]

        self.assertEqual(sorted(transferred),
                         sorted([self.cacher.create_unique_name(x)
                             for x in self.cacher.get_transferred()]))

    def test_fetch_twice(self):
        n_to_fetch = TestCacher.cache_size
        self.cacher.fetch(n_to_fetch)
        self.cacher.fetch(n_to_fetch)
        self._block()

        self.assertEqual(self.cacher.count_transferred(), n_to_fetch)

    def test_fetch_entire_queue(self):
        n_to_fetch = len(self.cacher.items_to_transfer)
        self.cacher.fetch(n_to_fetch)
        self._block()

        self.assertEqual(self.cacher.count_transferred(), n_to_fetch)

    def test_fetch_too_many(self):
        n_to_fetch = len(self.cacher.items_to_transfer)+1

        with self.assertRaises(ValueError) as cm:
            self.cacher.fetch(n_to_fetch)

    def test_remove_transferred_file(self):
        # Noting in the cache at this point, so should fetch
        # cache_size items.
        self.cacher.check()
        self._block()
        before = self.cacher.get_transferred().copy()

        local_files = [os.path.join(TestCacher.cache_path, x)
                for x in os.listdir(TestCacher.cache_path)]

        n_remove = 2
        for _ in range(n_remove):
            self.cacher.remove_transferred_file(local_files[_])

        after = self.cacher.get_transferred()

        self.assertNotEqual(before, after)

    def test_remove_all_transferred_files(self):
        self.cacher.check()
        self._block()
        before = self.cacher.get_transferred().copy()

        self.assertNotEqual(len(os.listdir(TestCacher.cache_path)), 0)
        self.assertNotEqual(self.cacher.count_transferred(), 0)
        self.cacher.remove_all_transferred_files()

        self.assertEqual(len(os.listdir(TestCacher.cache_path)), 0)
        self.assertEqual(self.cacher.count_transferred(), 0)

    def test_check(self):

        # Noting in the cache at this point, so should fetch
        # cache_size items.
        self.cacher.check()
        self._block()

        # Keep track of how many should be in the set to be transferred.
        n_remaining = len(self.cacher.remote_paths)-self.cacher.size

        self.assertEqual(self.cacher.count_transferred(), self.cacher.size)
        self.assertEqual(len(self.cacher.items_to_transfer), n_remaining)

        # Remove enough to make the cache contain min_cache_size
        # so nothing should be done here.
        n_remove = self.cacher.size - self.cacher.min_size
        local_files = _full_path_listdir(TestCacher.cache_path)
        for _ in range(n_remove):
            self.cacher.remove_transferred_file(local_files[_])

        self.cacher.check()
        self._block()

        self.assertEqual(self.cacher.count_transferred(),
                         self.min_cache_size)
        self.assertEqual(len(self.cacher.items_to_transfer), n_remaining)

        # Removing one more should trigger Cacher to fetch files to
        # get to cache_size.
        n_remove = 1
        n_remaining -= self.cache_size - self.cacher.min_size + n_remove
        local_files = _full_path_listdir(TestCacher.cache_path)
        for _ in range(n_remove):
            self.cacher.remove_transferred_file(local_files[_])

        self.cacher.check()
        self._block()

        self.assertEqual(self.cacher.count_transferred(), self.cacher.size)
        self.assertEqual(len(self.cacher.items_to_transfer), n_remaining)

        # Check until the items in the cacher queue run out.
        while n_remaining > 0:
            n_remove = self.cacher.size - self.cacher.min_size + 1
            #print(f'n_remaining {n_remaining}')
            #print(f'n_remove {n_remove}')

            n_remaining -= n_remove
            if n_remaining < 0:
                expected_in_cache = self.cacher.size+n_remaining
                n_remaining = 0
            else:
                expected_in_cache = self.cacher.size

            #print(f'n_remaining {n_remaining}')

            local_files = _full_path_listdir(TestCacher.cache_path)
            for _ in range(n_remove):
                self.cacher.remove_transferred_file(local_files[_])

            self.cacher.check()
            self._block()

            self.assertEqual(self.cacher.count_transferred(),
                             expected_in_cache)
            self.assertEqual(len(self.cacher.items_to_transfer),
                             n_remaining)

    def test_check_when_empty(self):
        n_to_fetch = len(self.cacher.items_to_transfer)
        self.cacher.fetch(n_to_fetch)
        self._block()

        self.assertEqual(self.cacher.check(), 0)

    def test_copy(self):
        cacher2 = self.cacher.copy()
        cacher_dict = self.cacher.__dict__
        cacher2_dict = cacher2.__dict__

        keys_to_skip = ('transferer', 'regex')
        for k,v in cacher_dict.items():
            if k not in keys_to_skip:
                self.assertEqual(cacher_dict[k], cacher2_dict[k])
                if not isinstance(v, (str, int)):
                    self.assertIsNot(cacher_dict[k], cacher2_dict[k])

        cacher2.close()

    def test_equality(self):
        cacher2 = self.cacher.copy()

        self.assertEqual(self.cacher, cacher2)
        self.assertIsNot(self.cacher, cacher2)

        cacher2.close()

    def test_save_and_load(self):
        self.cacher.save(TestCacher.json_path)
        saved = Cacher.load(TestCacher.json_path)

        self.assertTrue(isinstance(saved, Cacher))
        self.assertEqual(self.cacher, saved)

        saved.close()
        os.remove(TestCacher.json_path)

    def test_transfer_save_and_load(self):
        self.cacher.check()
        self._block()

        self.cacher.save(TestCacher.json_path)
        saved = Cacher.load(TestCacher.json_path)

        self.assertTrue(isinstance(saved, Cacher))
        self.assertEqual(self.cacher, saved)

        saved.close()
        os.remove(TestCacher.json_path)

    def test_wrong_cache_size(self):
        with self.assertRaises(ValueError):
            cacher = Cacher(size=2, min_size=3,
                            local_path=TestCacher.cache_path)

    def test_no_file_gives_warning(self):
        self.cacher.check()
        self._block()

        local_files = _full_path_listdir(TestCacher.cache_path)

        os.remove(local_files[0])

        with self.assertWarns(UserWarning):
            self.cacher.remove_all_transferred_files()

    def test_nonexistant_files_in_queue(self):
        junk_paths = ['a', 'b', 'c', 'd']
        self.cacher.update_remote(junk_paths)

        while self.cacher.check_failures(max_attempts=1):
            #time.sleep(0.1)
            continue

    def _block(self):
        t = self.cacher.get_pending_transfers()
        while t:
            t = self.cacher.get_pending_transfers()
        time.sleep(0.5)
