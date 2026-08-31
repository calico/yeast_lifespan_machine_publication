import time
import unittest

import numpy as np

from yeast_lifespan_machine.annotation_tools.napari_annotator.annotation_loader import *


class TestAnnotatorLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.loader = AnnotationLoader()

    def test_preload_annotation_threaded_function(self):
        catcher = ylm.db.models.ProcessedCatcher.objects.filter(
            experiment__name__icontains='ppm1').first()
        th_id = 0
        self.loader._preload_annotation(catcher.id, thread_id=th_id)
        th, a = self.loader.results.get(timeout=10)
        assert th == th_id
        assert a.catcher_id == catcher.id
        assert isinstance(a.img, np.ndarray)

    def test_preload_annotation_in_a_thread(self):
        catcher = ylm.db.models.ProcessedCatcher.objects.filter(
            experiment__name__icontains='ppm1').first()
        self.loader.preload_annotation(catcher.id)
        a = self.loader.get_next(timeout=10)
        assert a.catcher_id == catcher.id
        assert isinstance(a.img, np.ndarray)

    def test_preload_annotation_series(self):
        ''' Make sure it is faster to get the second image '''
        catchers = ylm.db.models.ProcessedCatcher.objects.filter(
            experiment__name__icontains='ppm1')[:4]
        catcher_ids = [c.id for c in catchers]
        t0 = time.perf_counter()
        self.loader.fill_catcher_queue(catcher_ids)
        times = [time.perf_counter()]
        for i in range(len(catcher_ids)):
            self.loader.get_next(timeout=10)
            times.append(time.perf_counter())
        times = np.diff(np.asarray(times))[:self.loader.num_workers]
        assert np.argmax(times) == 0, f'Slowest should be first: {times}'

    def test_restart_queue(self):
        catchers = ylm.db.models.ProcessedCatcher.objects.filter(
            experiment__name__icontains='ppm1')[:6]
        catcher_ids = [c.id for c in catchers]
        first = catcher_ids[:2]
        second = catcher_ids[-2:]
        self.loader.restart_queue(first)
        assert self.loader.get_next(timeout=10).catcher_id in first
        self.loader.restart_queue(second)
        assert self.loader.get_next(timeout=10).catcher_id in second

    def test_restart_queue2(self):
        for i in range(3):
            catchers = ylm.db.models.ProcessedCatcher.objects.filter(
                experiment__name__icontains='ppm1')[:100]
            catcher_ids = [c.id for c in catchers]
            random.shuffle(catcher_ids)
            first = catcher_ids[:50]
            second = catcher_ids[-50:]
            self.loader.restart_queue(first)
            # assert self.loader.get_next(timeout=20).catcher_id in first
            self.loader.restart_queue(second)
            loaded_id = self.loader.get_next(timeout=20).catcher_id
            self.assertNotIn(loaded_id, first)
            self.assertNotIn(loaded_id, second[5:])
            self.assertIn(loaded_id, second[:5])

    def test_flagged_count(self):
        catchers = ylm.db.models.ProcessedCatcher.objects.filter(
            flagforannotation__annotator__name='adamw').distinct()
        catcher_ids = [c.id for c in catchers]
        self.loader.restart_queue(catcher_ids)
        catcher_count = self.loader.catcher_queue.qsize()
        self.loader.get_next()
        self.assertEqual(self.loader.catcher_queue.qsize(),
                         catcher_count-1)
if __name__ == '__main__':
    unittest.TestLoader.sortTestMethodsUsing = None
    unittest.main(failfast=True, )