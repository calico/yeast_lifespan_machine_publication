import unittest
import pandas as pd
import datetime

import os
import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import metadata_entry
from yeast_lifespan_machine.utils.metadata_entry import enter_experiment_table

class TestCheckMetadata(unittest.TestCase):

    def test_check_metadata(self):
        experiment_name = 'YYYYMMDD_YLM5TestExperiment'
        md_table = metadata_entry.check_metadata(experiment_name)
        expected_columns = {
            'strain',
            'media',
            'culture_id',
            'culture_media',
            'culture_od',
            'culture_notes'
        }
        self.assertSetEqual(expected_columns, set(md_table.columns))
        expected_num_channels = len(ylm.db.models.ChannelLayout.objects.filter(
            device_layout__experiment__name=experiment_name
        ))
        self.assertEqual(len(md_table), expected_num_channels)

class TestEnterMetadata(unittest.TestCase):
    experiment_name = 'YYYYMMDD_YLM5TestExperiment'
    
    def setUp(self):
        self.md_table = create_mock_md()
        
    def test_enter_metadata1(self):
        #  Missing a column
        with self.assertRaises(AssertionError):
            enter_experiment_table(
                self.md_table.drop('channel', axis=1),
                TestEnterMetadata.experiment_name
            )
    def test_enter_metadata2(self):
        self.md_table['media_recipe_name'] = 'blahblahblah'
        with self.assertRaises(UserWarning):
            enter_experiment_table(self.md_table, TestEnterMetadata.experiment_name)

    def test_enter_metadata3(self): 
        enter_experiment_table(self.md_table, TestEnterMetadata.experiment_name)

    def test_enter_metadata4(self):
        self.md_table['Genotype'] = f'blah{str(datetime.datetime.now())}'
        enter_experiment_table(self.md_table, TestEnterMetadata.experiment_name, True)
        s = ylm.db.models.ChannelLayout.objects.get(
            channel_number=1,
            device_layout__experiment__name=TestEnterMetadata.experiment_name
        ).strain
        self.assertEqual(s.genotype_string, self.md_table.iloc[0].Genotype)



def create_mock_md():
    df = pd.DataFrame([{"channel": c} for c in range(1, 25)])
    df['strain'] = "Test"
    df['Genotype'] = 'blah'
    df['media_recipe_name'] = 'TEST'
    df['media_date_made'] = datetime.datetime.today()
    df['media_creators_initials'] = 'test'
    df['media_measured_pH'] = 4.5
    df['loaded_od'] = 99
    df['pregrowth_format'] = 'blah'
    return df

if __name__ == '__main__':
    unittest.main(failfast=True, verbosity=4)
