import unittest
import copy
import os

from yeast_lifespan_machine.annotation_tools.napari_annotator.annotation import Annotation

class TestAnnotation(unittest.TestCase):

    def setUp(self):
        # Assumes tests are run from project folder level.
        self.path = 'test/annotations.json'
        self.image_name = 'Pos0_x1474_y1480.tif'
        self.annotations = Annotation.load_annotations_from_file(self.path)
        # Annotation w/ phenotype & budding_events
        self.annotation = self.annotations[0]
        self.empty_annotation = Annotation(length=10)

    def test_copy_and_equality(self):
        ann_copy = self.annotation.copy()
        self.assertFalse(ann_copy is self.annotation)
        self.assertEqual(ann_copy, self.annotation)

        ann_copy.image_name = 'x'
        self.assertNotEqual(ann_copy, self.annotation)

    def test_image_name_creation(self):
        new_annotation = Annotation(image_path='a/test/path/image.tif')
        self.assertEqual(new_annotation.image_name, 'image.tif')

    def test_image_name_creation_after_copy(self):
        new_annotation = Annotation(image_path='a/test/path/image.tif')
        new_copy = new_annotation.copy()
        self.assertEqual(new_copy.image_name, 'image.tif')

    def test_write_json(self):
        out_file = 'test_out.json'

        self.annotation.write_json(out_file)
        single = Annotation.load_annotations_from_file(out_file)
        self.assertEqual(single[0], self.annotation)
        os.unlink(out_file)

        Annotation.write_all_json(self.annotations, out_file)
        written = Annotation.load_annotations_from_file(out_file)

        self.assertFalse(all([x is y for x,y in zip(written,
                                                    self.annotations)]))
        self.assertTrue(all([x == y for x,y in zip(written,
                                                   self.annotations)]))
        os.unlink(out_file)

    def test_empty_annotation(self):
        size = 10
        ann = Annotation(length=size)
        self.assertEqual(len(ann.budding_events), size)
        self.assertEqual(len(ann.phenotypes), size)

    def test_isEmpty(self):
        self.assertTrue(Annotation().isEmpty())
        self.assertTrue(self.empty_annotation.isEmpty())
        self.assertFalse(self.annotation.isEmpty())

    def test_set_length(self):
        self.assertRaises(PermissionError, self.annotation.set_length, 10)

        self.assertEqual(len(self.empty_annotation), 10)
        self.empty_annotation.set_length(5)
        self.assertEqual(len(self.empty_annotation), 5)

    def test_loading(self):
        with open(self.path, 'r') as fh:
            annotations_text = fh.read()

        n_entries = annotations_text.count('scorer')

        # should be a dict
        self.assertIsInstance(self.annotations, list)

        # values should be instances of class Annotator.
        self.assertIsInstance(self.annotations[0], Annotation)

        self.assertEqual(len(self.annotations), n_entries)

    def test_length(self):
        self.assertEqual(len(self.annotation),
                         len(self.annotation.budding_events))
        self.assertEqual(len(self.annotation),
                         len(self.annotation.phenotypes))

    def test_reset(self):
        ann_copy = copy.deepcopy(self.annotation)

        self.assertFalse(all(x == '' for x in ann_copy.budding_events))
        self.assertFalse(all(x == '' for x in ann_copy.phenotypes))

        n_annotations = len(ann_copy)
        self.assertGreater(n_annotations, 0)

        with self.assertRaises(PermissionError):
            ann_copy.reset()

        ann_copy.complete = False
        ann_copy.reset()
        self.assertEqual(len(ann_copy), n_annotations)
        self.assertEqual(len(ann_copy.budding_events), n_annotations)
        self.assertEqual(len(ann_copy.phenotypes), n_annotations)

        self.assertTrue(all(x == '' for x in ann_copy.budding_events))
        self.assertTrue(all(x == '' for x in ann_copy.phenotypes))

    def test_set_budding_event(self):
        idx = 0
        self.empty_annotation.set_budding_event(idx, 'w')
        self.assertEqual(self.empty_annotation.budding_events[idx], 'w')


    def test_clear_budding_event(self):
        idx = 0
        self.empty_annotation.set_budding_event(idx, 'w')
        self.empty_annotation.clear_budding_event(idx)
        self.assertEqual(self.empty_annotation.budding_events[idx], '')

    def test_set_phenotype(self):
        idx = 0
        self.assertRaises(ValueError,
                          self.empty_annotation.set_phenotype, idx, 'x')

        self.empty_annotation.set_phenotype(idx, '1')
        self.assertEqual(self.empty_annotation.phenotypes[idx], '1')

        self.empty_annotation.set_phenotype(idx, '1')
        self.assertEqual(self.empty_annotation.phenotypes[idx], '1')

        self.empty_annotation.set_phenotype(idx, '2')
        self.assertEqual(self.empty_annotation.phenotypes[idx], '12')

    def test_clear_phenotype(self):
        idx = 0
        self.empty_annotation.set_phenotype(idx, '1')
        self.empty_annotation.clear_phenotype(idx)
        self.assertEqual(self.empty_annotation.phenotypes[idx], '')

    def test_complete(self):
        idx = 0
        self.annotation.complete = True

        self.assertRaises(PermissionError, self.annotation.reset)
        self.assertRaises(PermissionError,
                          self.annotation.set_budding_event, idx, 'w')
        self.assertRaises(PermissionError,
                          self.annotation.set_phenotype, idx, '2')
        self.assertRaises(PermissionError,
                          self.annotation.clear_budding_event, idx)
        self.assertRaises(PermissionError,
                          self.annotation.clear_phenotype, idx)

if __name__ == '__main__':
    unittest.main()
