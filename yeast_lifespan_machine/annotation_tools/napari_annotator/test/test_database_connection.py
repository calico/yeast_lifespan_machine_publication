import unittest

from yeast_lifespan_machine.annotation_tools.napari_annotator.database_connection import *

class TestAnnotator(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseConnection()

    def tearDown(self):
        pass

    def test_get_metadata_table(self):
        experiment_name = '20200306_MmpLifespans'
        md_table = self.db.get_experiment_conditions(experiment_name)
        ## Test general shape of returned table
        assert md_table.shape == (24, 4), md_table.shape
        ## Test columns returned
        columns = md_table.columns.tolist()
        assert columns == ['channel_number', 'strain', 'genotype', 'media'], \
            print(f'Columns ({columns}) were not what we expected')


    def test_get_experiment_names(self):
        ## Get all experiment_names
        all_names = self.db.get_experiment_names(limit=None)
        ## Test get only 5
        five_names = self.db.get_experiment_names(limit=5)
        ## Get random set of experiments
        random_names = self.db.get_experiment_names(order_by='?', limit=5)
        assert set(five_names) != set(random_names), \
            f'{five_names} == {random_names}'

        ## Test other kwargs, dont have a good test that these are doing
        ## what they are supposed to right now.
        self.db.get_experiment_names(only_acquired=False)
        self.db.get_experiment_names(only_processed=False)


    def test_get_catcher_ids(self):
        experiment_name = '20200306_MmpLifespans'
        filters = dict(
                experiment__name=experiment_name,
                failed=False)
        c_ids = self.db.get_catcher_ids(filters=filters)
        assert len(c_ids) > 0, 'No catchers were returned'
        c = ylm.db.models.ProcessedCatcher.objects.get(id=c_ids[0])
        assert c.experiment.name == experiment_name
        assert c.failed == False
        assert self.db.get_catcher_ids(filters=filters) != c_ids,\
            'Same set returned! It is not giving a random set'
        ## Test excludes
        ch = 24
        excludes = dict(channel__channel_number=ch)
        c_ids = self.db.get_catcher_ids(filters=filters, excludes=excludes)
        q = ylm.db.models.ProcessedCatcher.objects.filter(id__in=c_ids)
        q = q.annotate(channel_number=F('channel__channel_number'))
        channels = q.values_list('channel_number', flat=True)
        assert ch not in list(q.values_list('channel_number', flat=True))

    def test_get_segmentation_types(self):
        s = self.db.get_segmentation_types()
        assert isinstance(s, list)
        assert isinstance(s[0], str)

    def test_get_categories(self):
        s = self.db.get_categories()
        assert isinstance(s, list)
        assert isinstance(s[0], str)

    def test_get_annotation_types(self):
        s = self.db.get_annotation_types()
        assert isinstance(s, list)
        assert isinstance(s[0], str)

    def test_get_allowed_scorers(self):
        s = self.db.get_annotation_types()
        assert isinstance(s, list)
        assert isinstance(s[0], str)

    # def test_get_enter_annotation(self):
    #     self.db.enter_annotation() ## TODO come up with a test for this...

    def test_enter_rois(self):
        test_roi_data = {'Test': {(0, 0, 0, 256, 256): np.zeros((1, 100)),
                                  (0, 1, 1, 256, 256): np.zeros((1, 100)),}}
        dummy_id = ylm.db.models.ManualAnnotation.objects.filter(
            annotator__name='demo_user').first().id
        self.assertEqual(len(self.db.enter_rois(test_roi_data, dummy_id)), 2)
        ## Cleanup
        ylm.db.models.ManualSegmentation.objects.filter(
            type__name='Test').delete()

    def test_profific_counter(self):
        name, count = self.db.get_highest_annotator('LifespanAnnotation_v1')
        self.assertIsInstance(name, str)
        self.assertIsInstance(count, int)
        self.assertGreater(count, 0)

    def test_get_alltime_count(self):
        count = self.db.get_alltime_count('nate', 'LifespanAnnotation_v1')
        self.assertIsInstance(count, int)

    def test_get_count_of_set(self):
        ''' This is probably not the best test.

        I am relying on id 1, 2 not being annotated.

        and other catchers not being annotated by other people...'''
        self.assertEqual(
            self.db.get_annotated_count_of_set([1, 2]),
            0)
        self.assertEqual(
            self.db.get_annotated_count_of_set([43673]),
            1)
        self.assertEqual(
            self.db.get_annotated_count_of_set(
                [43673], 'manuel'),
            1)
        self.assertEqual(
            self.db.get_annotated_count_of_set(
                [43673], 'adamw'),
            0)

    def test_get_annotated_set(self):
        experiment_name = '20200306_MmpLifespans'
        filters = dict(
                experiment__name=experiment_name,
                failed=False)
        count = self.db.get_catcher_counts(filters=filters)
        self.assertGreater(count, 0)

        anyone_counts = self.db.get_catcher_annotated_counts(filters=filters)
        adams_counts = self.db.get_catcher_annotated_counts(annotator='adamw',
                                                            filters=filters)
        self.assertLess(adams_counts, anyone_counts)









if __name__ == '__main__':
    unittest.main(failfast=True)

