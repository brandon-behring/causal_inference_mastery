"""
IV estimators and weak-instrument statistics against independent implementations.

The references are linearmodels (estimators, Sargan and Hansen tests) and the F test of nested
regressions in statsmodels (first stage, Anderson-Rubin).

The data are deterministic and the same as in julia/test/iv/test_reference_values.jl. The outcome
and the treatment have nonzero means and the errors are heteroskedastic, so that an estimator that
leaves out the intercept or the covariate fails here.
"""

import numpy as np
import pytest
import statsmodels.api as sm
from linearmodels.iv import IV2SLS, IVGMM, IVLIML

from src.causal_inference.iv import (
    GMM,
    LIML,
    Fuller,
    TwoStageLeastSquares,
    anderson_rubin_test,
    cragg_donald_statistic,
)

i = np.arange(1, 201.0)
Z = np.column_stack([np.sin(i), np.cos(2.3 * i)])
X = np.sin(0.7 * i + 1)[:, None]
E = np.cos(1.9 * i + 0.5) + 0.3 * np.sin(5.1 * i)
V = np.sin(3.1 * i + 2)
D = 2 + Z @ [0.5, 0.3] + 0.4 * X[:, 0] + 0.6 * E + 0.5 * V
Y = 5 + 2 * D - 1.5 * X[:, 0] + E * (1 + 0.5 * X[:, 0]) + 0.1 * Z[:, 1]

DESIGNS = {
    "covariate": (Z, X),
    "no covariates": (Z, None),
    "one instrument": (Z[:, :1], None),
}


@pytest.fixture(params=list(DESIGNS))
def design(request):
    """Instruments, controls, and the controls with the constant."""
    instruments, controls = DESIGNS[request.param]
    return instruments, controls, exogenous(controls)


def exogenous(controls):
    constant = np.ones((len(i), 1))
    return constant if controls is None else np.column_stack([constant, controls])


def f_test(outcome, instruments, exog):
    """F test of the instruments in the regression of the outcome on them and exog."""
    full = sm.OLS(outcome, np.column_stack([exog, instruments])).fit()
    statistic, p_value, _ = full.compare_f_test(sm.OLS(outcome, exog).fit())
    return statistic, p_value


class TestEstimators:
    """Estimates and standard errors equal those of linearmodels.

    The standard errors of LIML and Fuller are an exception. They use the covariance of 2SLS,
    linearmodels that of the k-class estimator, and the two differ by the order of k - 1.
    """

    @pytest.mark.parametrize(
        ("inference", "reference"),
        [
            ("standard", {"cov_type": "unadjusted", "debiased": True}),
            ("robust", {"cov_type": "robust", "debiased": False}),
        ],
    )
    @pytest.mark.parametrize("estimator", ["2SLS", "LIML", "Fuller"])
    def test_k_class(self, design, estimator, inference, reference):
        instruments, controls, exog = design
        ours, theirs = {
            "2SLS": (TwoStageLeastSquares, IV2SLS(Y, exog, D, instruments)),
            "LIML": (LIML, IVLIML(Y, exog, D, instruments)),
            "Fuller": (Fuller, IVLIML(Y, exog, D, instruments, fuller=1)),
        }[estimator]

        ours = ours(inference=inference).fit(Y, D, instruments, controls)
        theirs = theirs.fit(**reference)

        # linearmodels puts the endogenous variable last
        assert ours.coef_[0] == pytest.approx(theirs.params.iloc[-1], rel=1e-8)
        tolerance = 1e-8 if estimator == "2SLS" else 0.02
        assert ours.se_[0] == pytest.approx(theirs.std_errors.iloc[-1], rel=tolerance)

    def test_two_step_gmm(self, design):
        instruments, controls, exog = design
        ours = GMM(steps="two").fit(Y, D, instruments, controls)
        theirs = IVGMM(Y, exog, D, instruments).fit(cov_type="robust")

        assert ours.coef_[0] == pytest.approx(theirs.params.iloc[-1], rel=1e-8)
        assert ours.se_[0] == pytest.approx(theirs.std_errors.iloc[-1], rel=1e-8)


class TestOveridentification:
    """The J statistic is Hansen's with the optimal weights, and Sargan's in one step."""

    @pytest.mark.parametrize("controls", [X, None], ids=["covariate", "no covariates"])
    def test_statistic(self, controls):
        exog = exogenous(controls)
        hansen = IVGMM(Y, exog, D, Z).fit(cov_type="robust").j_stat
        sargan = IV2SLS(Y, exog, D, Z).fit().sargan

        for steps, reference in (("two", hansen), ("one", sargan)):
            ours = GMM(steps=steps).fit(Y, D, Z, controls)
            assert ours.j_statistic_ == pytest.approx(reference.stat, rel=1e-8)
            assert ours.j_pvalue_ == pytest.approx(reference.pval, rel=1e-8)

    @pytest.mark.parametrize("steps", ["one", "two"])
    def test_does_not_depend_on_the_unit_of_the_outcome(self, steps):
        original = GMM(steps=steps).fit(Y, D, Z, X)
        rescaled = GMM(steps=steps).fit(1000 * Y, D, Z, X)
        assert rescaled.j_statistic_ == pytest.approx(original.j_statistic_, rel=1e-6)


class TestCraggDonald:
    def test_one_endogenous_variable(self, design):
        """The statistic is the F statistic of the first stage."""
        instruments, controls, exog = design
        ours = cragg_donald_statistic(Y, D, instruments, controls)
        assert ours == pytest.approx(f_test(D, instruments, exog)[0], rel=1e-8)

    def test_two_endogenous_variables(self):
        """The statistic is the smallest F statistic among all combinations of the two."""
        instruments = np.column_stack([Z, np.sin(4.3 * i)])
        second = 1 + instruments @ [0.2, -0.4, 0.3] + 0.5 * E - 0.3 * V
        ours = cragg_donald_statistic(Y, np.column_stack([D, second]), instruments, X)

        angles = np.linspace(0, np.pi, 2001)
        f_statistics = [
            f_test(np.cos(a) * D + np.sin(a) * second, instruments, exogenous(X))[0] for a in angles
        ]
        assert ours == pytest.approx(min(f_statistics), rel=1e-4)
        assert ours <= min(f_statistics)

    @pytest.mark.parametrize("noise", [1, 1e-6, 1e-10])
    def test_first_stage_with_little_noise(self, noise):
        """With orthogonal columns the statistic is a ratio of two known lengths."""
        columns = np.column_stack([np.ones(len(i)), Z, np.sin(4.3 * i), np.cos(5.7 * i)])
        first, second, u, v = np.linalg.qr(columns)[0][:, 1:].T
        instruments = np.column_stack([first, second])
        weaker = second + 2 * noise * v
        df = len(i) - 2 - 1

        one = cragg_donald_statistic(Y, weaker, instruments)
        two = cragg_donald_statistic(Y, np.column_stack([first + noise * u, weaker]), instruments)
        assert [one, two] == pytest.approx([(1 / 2) / ((2 * noise) ** 2 / df)] * 2, rel=1e-6)

    @pytest.mark.parametrize("distance", [1e-4, 1e-8, 1e-11])
    def test_nearly_collinear_endogenous_variables(self, distance):
        """The statistic depends only on the space of the endogenous variables."""
        instruments = np.column_stack([Z, np.sin(4.3 * i)])
        second = 1 + instruments @ [0.2, -0.4, 0.3] + 0.5 * E - 0.3 * V
        reference = cragg_donald_statistic(Y, np.column_stack([D, second]), instruments, X)

        nearly = np.column_stack([D, D + distance * second])
        ours = cragg_donald_statistic(Y, nearly, instruments, X)
        assert ours == pytest.approx(reference, rel=1e-3)

    def test_collinear_endogenous_variables(self):
        with pytest.raises(ValueError, match="endogenous variables are collinear"):
            cragg_donald_statistic(Y, np.column_stack([D, 3 - 2 * D + X[:, 0]]), Z, X)


class TestAndersonRubin:
    def test_statistic(self, design):
        """At β = 0, the statistic and its p-value are those of the F test on Y."""
        instruments, controls, exog = design
        statistic, p_value, _ = anderson_rubin_test(Y, D, instruments, controls)
        assert (statistic, p_value) == pytest.approx(f_test(Y, instruments, exog), rel=1e-8)

    @pytest.mark.parametrize("alpha", [0.05, 0.2])
    def test_interval(self, design, alpha):
        """At both ends of the interval, the F test on Y - βD has the p-value alpha."""
        instruments, controls, exog = design
        _, _, (lower, upper) = anderson_rubin_test(Y, D, instruments, controls, alpha=alpha)

        for end in (lower, upper):
            assert f_test(Y - end * D, instruments, exog)[1] == pytest.approx(alpha, rel=1e-6)
        assert f_test(Y - (lower + upper) / 2 * D, instruments, exog)[1] > alpha

    def test_does_not_depend_on_the_means(self):
        original = anderson_rubin_test(Y, D, Z)
        shifted = anderson_rubin_test(Y + 100, D, Z + 7)
        assert shifted[0] == pytest.approx(original[0], rel=1e-6)
        assert shifted[2] == pytest.approx(original[2], rel=1e-6)

    @pytest.mark.parametrize("noise", [0, 1e-12, 1e-9, 1e-7])
    def test_first_stage_without_noise(self, noise):
        """With full compliance, the interval is that of the regression of Y on D."""
        treatment = 2 + 3 * Z[:, 0] + noise * V
        outcome = 5 + 2 * treatment + E
        statistic, p_value, interval = anderson_rubin_test(outcome, treatment, Z[:, :1])

        regression = sm.OLS(outcome, sm.add_constant(treatment)).fit()
        assert interval == pytest.approx(tuple(regression.conf_int()[1]), rel=1e-6)
        assert statistic == pytest.approx(regression.fvalue, rel=1e-6)
        assert p_value == pytest.approx(regression.f_pvalue, rel=1e-4)
        assert cragg_donald_statistic(outcome, treatment, Z[:, :1]) > 1e10

    def test_outcome_without_noise(self):
        """If Y is a linear function of D, up to rounding, the confidence set is one point."""
        for slope in np.linspace(0.1, 10, 100):
            _, p_value, interval = anderson_rubin_test(5 + slope * D, D, Z)
            assert p_value < 1e-10
            assert interval == pytest.approx((slope, slope), rel=1e-10)

    def test_unbounded_with_irrelevant_instruments(self):
        irrelevant = np.column_stack([np.sin(4.3 * i), np.cos(5.7 * i)])
        assert f_test(D, irrelevant, exogenous(None))[1] > 0.05
        assert anderson_rubin_test(Y, D, irrelevant)[2] == (-np.inf, np.inf)

    def test_empty_with_invalid_instruments(self):
        """The instruments act on Y directly, in a way that no effect of D reproduces."""
        _, _, interval = anderson_rubin_test(Y + Z @ [3, -5], D, Z)
        assert np.isnan(interval).all()

    def test_unbounded_set_with_a_hole(self):
        """The set can be every β outside an interval. It is reported as (-inf, inf)."""
        rng = np.random.default_rng(0)
        instrument = rng.normal(size=100)
        treatment = 0.05 * instrument + rng.normal(size=100)
        outcome = 0.5 * instrument + rng.normal(size=100)

        _, p_value, interval = anderson_rubin_test(outcome, treatment, instrument)

        assert p_value < 0.05  # 0 is not in the set
        assert interval == (-np.inf, np.inf)


@pytest.mark.parametrize("statistic", [anderson_rubin_test, cragg_donald_statistic])
class TestInvalidInputs:
    def test_missing_value(self, statistic):
        with pytest.raises(ValueError, match="non-finite"):
            statistic(Y, D, np.where(Z > 0.99, np.nan, Z))

    def test_unequal_lengths(self, statistic):
        with pytest.raises(ValueError, match="length"):
            statistic(Y, D[:-1], Z)

    @pytest.mark.parametrize(
        "instruments, controls",
        [
            (np.column_stack([Z, Z[:, 0] - 3 * Z[:, 1]]), None),
            (np.column_stack([Z, 5 + 2 * X[:, 0]]), X),
        ],
        ids=["with each other", "with the control"],
    )
    def test_collinear_instruments(self, statistic, instruments, controls):
        with pytest.raises(ValueError, match="collinear"):
            statistic(Y, D, instruments, controls)

    def test_too_few_observations(self, statistic):
        with pytest.raises(ValueError, match="too few"):
            statistic(Y[:3], D[:3], Z[:3])


@pytest.mark.parametrize(
    "controls",
    [
        1.7e12 + 1e6 * X,  # some minutes of time stamps in milliseconds
        1e17 * X,
        np.column_stack([X, 3 - 2 * X, np.ones(len(X))]),  # two redundant columns
    ],
    ids=["large offset", "large unit", "redundant"],
)
def test_only_the_space_of_the_controls_matters(controls):
    ours, original = (anderson_rubin_test(Y, D, Z, x) for x in (controls, X))
    assert ours[:2] == pytest.approx(original[:2], rel=1e-6)
    assert ours[2] == pytest.approx(original[2], rel=1e-6)
    assert cragg_donald_statistic(Y, D, Z, controls) == pytest.approx(
        cragg_donald_statistic(Y, D, Z, X), rel=1e-6
    )


def test_controls_with_a_large_mean():
    """Time stamps in milliseconds, alone and together with the same time in days."""
    time = 1.7e12 + 1e6 * X[:, :1]
    reference = anderson_rubin_test(Y, D, Z, X[:, :1])
    for controls in (time, np.column_stack([time, time / 86_400_000])):
        statistic, p_value, interval = anderson_rubin_test(Y, D, Z, controls)
        assert (statistic, p_value) == pytest.approx(reference[:2], rel=1e-6)
        assert interval == pytest.approx(reference[2], rel=1e-6)


def test_the_number_of_rows_does_not_decide_whether_a_control_counts():
    row = np.arange(100_000)
    instrument, control = np.cos(1.3 * row), np.cos(row)
    treatment = instrument + 0.5 * control + np.sin(1.7 * row)
    outcome = treatment + control + np.cos(2.1 * row)
    ours, reference = (
        anderson_rubin_test(outcome, treatment, instrument, controls)
        for controls in (1.7e9 + 0.01 * control, control)
    )
    assert ours[2] == pytest.approx(reference[2], rel=1e-3)


def test_the_units_of_the_instruments_do_not_matter():
    dollars_and_shares = Z * [1e9, 1e-12]
    ours, original = (anderson_rubin_test(Y, D, z) for z in (dollars_and_shares, Z))
    assert ours[:2] == pytest.approx(original[:2], rel=1e-8)
    assert ours[2] == pytest.approx(original[2], rel=1e-8)


def test_no_controls():
    """An array without columns counts as no controls."""
    empty = np.empty((len(Y), 0))
    assert anderson_rubin_test(Y, D, Z, empty) == anderson_rubin_test(Y, D, Z)
    assert cragg_donald_statistic(Y, D, Z, empty) == cragg_donald_statistic(Y, D, Z)


@pytest.mark.parametrize("statistic", [anderson_rubin_test, cragg_donald_statistic])
def test_treatment_that_the_controls_determine(statistic):
    with pytest.raises(ValueError, match="does not vary"):
        statistic(Y, 3 - 2 * X[:, 0], Z, X)


@pytest.mark.parametrize("alpha", [0, 1, 5, -0.05, np.nan])
def test_anderson_rubin_level_out_of_range(alpha):
    with pytest.raises(ValueError, match="alpha"):
        anderson_rubin_test(Y, D, Z, alpha=alpha)


def test_anderson_rubin_takes_one_endogenous_variable():
    with pytest.raises(ValueError, match="One endogenous variable"):
        anderson_rubin_test(Y, np.column_stack([D, V]), Z)


def test_control_with_one_dimension():
    """A single control can be a vector."""
    vector, matrix = X[:, 0], X
    with_vector, with_matrix = (TwoStageLeastSquares().fit(Y, D, Z, x) for x in (vector, matrix))
    np.testing.assert_array_equal(with_vector.coef_, with_matrix.coef_)
    np.testing.assert_array_equal(with_vector.se_, with_matrix.se_)
    assert anderson_rubin_test(Y, D, Z, vector) == anderson_rubin_test(Y, D, Z, matrix)
    assert cragg_donald_statistic(Y, D, Z, vector) == cragg_donald_statistic(Y, D, Z, matrix)
