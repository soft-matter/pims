# Tests for cine.py

import os
from datetime import datetime
import unittest
import numpy as np
import pims
import pims.cine

tests_path, _ = os.path.split(os.path.abspath(__file__))

class _common_cine_sample_tests(object):
    """Test the .cine reader on a sample file."""
    def setUp(self):
        self.cin = pims.open(self.sample_filename, **self.options)

    def tearDown(self):
        self.cin.close()

    def test_type(self):
        assert isinstance(self.cin, pims.cine.Cine)

    def test_metadata_smoke(self):
        assert len(self.cin)
        assert self.cin.frame_rate
        assert len(self.cin.frame_shape) == 2

    def test_epoch_trigger_time(self):
        self.cin.header_dict['trigger_time'] = 0
        frame = self.cin[0]
        assert 'time_to_trigger' in frame.metadata['frame_time']
        assert (frame.metadata['frame_time']['time_to_trigger']
                == self.cin.get_time_to_trigger(0))

        self.cin.frame_time_stamps[0] = (datetime.fromtimestamp(0), 0.25)
        assert self.cin.get_time_to_trigger(0) == 0.25


class test_legacy_cine_sample(_common_cine_sample_tests, unittest.TestCase):
    # File made by Nathan Keim in December 2008, using Phantom Camera Control
    def setUp(self):
        self.sample_filename = os.path.join(tests_path, 'data',
                                            'cine_legacy.cine')
        if not os.path.exists(self.sample_filename):
            raise unittest.SkipTest('Legacy sample cine file not found. '
                                    'Skipping.')

        self.options = {}
        super(test_legacy_cine_sample, self).setUp()

    def test_length(self):
        assert len(self.cin) == 97


class test_new_cine_sample(_common_cine_sample_tests, unittest.TestCase):
    # File made by Baptiste Neel in Feb. 2019, using Phantom Camera Control v3.3.781.0
    # Recording fps 90,000, with decimation 10 at saving (actual fps 9,000)
    """Tests for the newer format only"""
    def setUp(self):
        self.sample_filename = os.path.join(tests_path, 'data',
                                            'cine_781.cine')
        if not os.path.exists(self.sample_filename):
            raise unittest.SkipTest('Newer sample cine file not found. '
                                    'Skipping.')
        self.options = {}
        super(test_new_cine_sample, self).setUp()

    def test_new_file_info(self):
        """Tests based on the specific file in the repo."""
        c = self.cin
        pass
