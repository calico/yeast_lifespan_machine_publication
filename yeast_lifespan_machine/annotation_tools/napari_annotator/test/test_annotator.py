import unittest
import time

import dask
import dask.array as da
import os
from yeast_lifespan_machine.utils import tifffile

from yeast_lifespan_machine.annotation_tools.napari_annotator.annotator import Annotator

class TestAnnotator(unittest.TestCase):
    test_data_path = os.path.join(os.path.dirname(__file__), 'test_data')
    test_session_path = os.path.join(test_data_path, 'session.json')
    annotator = None

    def setUp(self):
        try:
            os.remove(TestAnnotator.test_session_path)
        except OSError:
            pass

        self.annotator = Annotator(
                data_path=self.test_data_path,
                save_at_exit=False,
                auto_unmount=False)
        TestAnnotator.annotator = self.annotator

    def tearDown(self):
        os.remove(TestAnnotator.test_session_path)

    @classmethod
    def tearDownClass(cls):
        cls.annotator.loader.close()
        time.sleep(1)
        os.rmdir(TestAnnotator.test_data_path)

    def test_get_available_experiment_names(self):
        self.annotator.get_available_experiment_names()

    def test_get_next(self):
        self.annotator.get_next()

    def test_get_selected_experiment_metadata(self):
        self.annotator.get_selected_experiment_metadata()

    def test_reset_annotated_events(self):
        self.annotator.reset_annotated_events()

    def test_reset_annotated_phenotypes(self):
        self.annotator.reset_annotated_phenotypes()

    def test_set_channels_to_annotate(self):
        self.annotator.set_channels_to_annotate()

    def test_set_selected_experiment(self):
        self.annotator.set_selected_experiment('Test')

    def test_enter_annotation(self):
        self.annotator.enter_annotation_into_database()

    def test_save_load_altered_session(self):
        self.assertFalse(os.path.exists(self.test_session_path))

        session = Annotator.SESSION_DEFAULTS
        session['selected_annotation_type'] = 'FOO'
        session['montage'] = False
        session['excluded_channels'] = [1,2,3,4,5]

        for attr, val in session.items():
            setattr(self.annotator, attr, val)

        self.annotator.save_session(TestAnnotator.test_session_path)
        self.assertTrue(os.path.exists(TestAnnotator.test_session_path))

        new_annotator = Annotator(
                data_path=TestAnnotator.test_data_path,
                save_at_exit=False,
                auto_unmount=False)

        for attr, val in session.items():
            self.assertEqual(getattr(new_annotator, attr), val)
