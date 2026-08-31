## TODO move this test file
import unittest

from yeast_lifespan_machine.analysis.media_utils import *


class TestMediaUtils(unittest.TestCase):
    def test_get_channel_media_state(self):
        experiment_name = '20200306_MmpLifespans'
        channel_number = 24
        expected_media = 'SC_YNB_NH4_GLUCOSE_MMP_pH4.5'

        channel = ylm.db.models.ChannelLayout.objects.get(
            device_layout__experiment__name=experiment_name,
            channel_number=channel_number)
        retreived_media = get_media_from_channel(channel)
        self.assertEqual(retreived_media, expected_media)

    def test_get_channel_media_state2(self):
        experiment_name = '20191220_switching'
        channel_number = 1
        expected_media = 'YNB_NH4_GLUCOSE_pH4.5 >@1800min>  >@2400min> YNB_NH4_GLUCOSE_pH4.5 >@3000min>'
        channel = ylm.db.models.ChannelLayout.objects.get(
            device_layout__experiment__name=experiment_name,
            channel_number=channel_number)
        retreived_media = get_media_from_channel(channel)
        self.assertEqual(retreived_media, expected_media)


if __name__ == '__main__':
    unittest.main()