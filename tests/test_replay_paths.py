import numpy as np

from hdeirl.replay_paths import contrasts


def test_factorial_contrasts_preserve_interaction_and_reconstruct_each_paired_total():
    cells = {k: np.array(v) for k, v in dict(II=[2.,4.],IJ=[5.,6.],JI=[3.,1.],JJ=[9.,-2.]).items()}
    result = contrasts(cells)
    np.testing.assert_array_equal(result["total"],result["data_average"] + result["learner_average"])
    np.testing.assert_array_equal(result["interaction"],result["learner_joint"] - result["learner_native"])
    np.testing.assert_array_equal(result["interaction"],result["data_joint"] - result["data_native"])
