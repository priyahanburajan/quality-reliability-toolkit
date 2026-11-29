"""qrtoolkit — acceptance sampling, truncated life-test plans and reliability.

Author: Dr. Priyah Anburajan (ORCID 0000-0002-2797-5321)
"""
from qrtoolkit.lifetests import (DISTRIBUTIONS, failure_prob, quality_value, format_table, life_test_table, min_ratio,
                                 min_sample_size, oc_life)
from qrtoolkit.reliability import (hazard, k_out_of_n, k_out_of_n_general, mttf, parallel,
                                   reliability, series)
from qrtoolkit.sampling import (SamplingPlan, aoq, aoql, asn_double, ati, design_single_plan,
                                oc_curve, prob_accept, prob_accept_double)

__version__ = "0.2.0"
__all__ = [
    "prob_accept", "oc_curve", "aoq", "aoql", "ati", "design_single_plan", "SamplingPlan",
    "prob_accept_double", "asn_double",
    "DISTRIBUTIONS", "quality_value", "failure_prob", "min_sample_size", "life_test_table", "format_table", "oc_life", "min_ratio",
    "reliability", "hazard", "mttf", "series", "parallel", "k_out_of_n", "k_out_of_n_general",
]
