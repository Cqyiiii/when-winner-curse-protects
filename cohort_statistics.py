"""Pure finite-cohort and conditional-T inference, no outcome/file access."""
import math
import numpy as np
from scipy.stats import beta,t
ALPHA=.05
GLOBAL_CONTRASTS=4
T_ROWS=2048

def tail_summary(estimate, standard_error, degrees_freedom):
    """Return finite JSON even for a zero-variance cohort contrast."""
    if standard_error == 0:
        zero = estimate == 0
        return {"estimate": estimate, "standard_error": 0.0,
                "degrees_freedom": degrees_freedom, "ci95": [estimate, estimate],
                "p_one_sided_greater": 1.0 if zero else None,
                "p_two_sided": 1.0 if zero else None, "degenerate_variance": True,
                "inference_note": "All observed within-stratum variation is zero; nonzero-mean tests are unresolved, not assigned p=0."}
    statistic = estimate / standard_error
    radius = float(t.ppf(.975, degrees_freedom)) * standard_error
    return {"estimate": estimate, "standard_error": standard_error,
            "degrees_freedom": degrees_freedom, "ci95": [estimate-radius, estimate+radius],
            "t_statistic": statistic, "p_one_sided_greater": float(t.sf(statistic, degrees_freedom)),
            "p_two_sided": float(2*t.sf(abs(statistic), degrees_freedom)), "degenerate_variance": False}


def cohort_t(values):
    values = np.asarray(values, dtype=float)
    assert len(values) > 1 and np.isfinite(values).all()
    result = tail_summary(float(values.mean()), float(values.std(ddof=1)/math.sqrt(len(values))), len(values)-1)
    result.update(n=len(values), interpretation="Primary ordinary cohort-level paired t, as prospectively requested; approximate under fixed family/regime allocation.")
    return result


def stratified_t(values, strata):
    values = np.asarray(values, dtype=float)
    assert len(values) == len(strata) and np.isfinite(values).all()
    strata = np.asarray(strata)
    components = []
    for label in sorted(set(strata.tolist())):
        group = values[strata == label]
        assert len(group) >= 2, (label, len(group))
        weight = len(group)/len(values)
        variance_component = weight**2 * float(group.var(ddof=1)) / len(group)
        components.append({"stratum": label, "n": len(group), "weight": weight,
                           "mean": float(group.mean()), "variance_component": variance_component})
    variance = sum(row["variance_component"] for row in components)
    denominator = sum(row["variance_component"]**2/(row["n"]-1) for row in components)
    degrees_freedom = variance**2/denominator if denominator > 0 else None
    result = tail_summary(float(values.mean()), math.sqrt(variance), degrees_freedom)
    result.update(n=len(values), strata=components,
                  interpretation="Approximate fixed-allocation stratified t; allocation-count weights and Welch-Satterthwaite df.")
    return result


def conditional_hoeffding(values, action_differences, family_size=GLOBAL_CONTRASTS):
    values, difference = np.asarray(values, float), np.asarray(action_differences, int)
    assert len(values) == len(difference) and np.isin(difference, (-1, 0, 1)).all()
    n, active = len(values), int(np.abs(difference).sum())
    radius = math.sqrt(2*active*math.log(2*family_size/ALPHA)/(n*n*T_ROWS))
    estimate, bound = float(values.mean()), active/n
    return {"estimate": estimate, "active_cohorts": active, "radius_before_clipping": radius,
            "simultaneous_ci95": [max(-bound, estimate-radius), min(bound, estimate+radius)],
            "simultaneous_family_size": family_size, "T_rows_per_cohort": T_ROWS,
            "formula": "sqrt(2 * sum(action_difference^2) * log(2*family_size/0.05) / (N^2*2048)); clip to +/- sum(abs(action_difference))/N",
            "interpretation": "Conditional on fixed fitted models and all actions; independent T draws only."}


def holm(p_values):
    """Undefined tests consume a multiplicity slot with p=1."""
    numeric = np.asarray([1.0 if value is None else value for value in p_values])
    assert np.isfinite(numeric).all() and ((0 <= numeric) & (numeric <= 1)).all()
    order = np.argsort(numeric, kind="stable")
    adjusted = np.empty(len(order))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order)-rank)*float(numeric[index])))
        adjusted[index] = running
    return adjusted.tolist()


def rate_record(accepted, selected):
    selected = np.asarray(selected, dtype=bool)
    n = int(selected.sum())
    k = int(np.asarray(accepted, dtype=bool)[selected].sum())
    interval = ([float(beta.ppf(ALPHA/2, k, n-k+1)) if k else 0.0,
                 float(beta.ppf(1-ALPHA/2, k+1, n-k)) if k < n else 1.0] if n else None)
    return {"accepted": k, "denominator": n, "rate": k/n if n else None,
            "binomial_reference_cp95": interval,
            "interpretation": "Diagnostic binomial reference interval; not confirmatory evidence of Type-I control under fixed heterogeneous allocation."}


