"""Evaluate hidden positions only; inputs must already be in degrees Celsius."""
import math


def hidden_errors(truth, prediction, hidden):
    if not (len(truth) == len(prediction) == len(hidden)):
        raise ValueError("inputs must have equal length")
    errors = [float(p) - float(y) for y, p, h in zip(truth, prediction, hidden) if h]
    if not errors or not all(math.isfinite(e) for e in errors):
        raise ValueError("need at least one finite hidden error and no invalid hidden values")
    return {"mae": sum(abs(e) for e in errors) / len(errors),
            "rmse": math.sqrt(sum(e * e for e in errors) / len(errors)),
            "n_hidden": len(errors)}


def complete_record(observed, prediction, hidden):
    if not (len(observed) == len(prediction) == len(hidden)):
        raise ValueError("inputs must have equal length")
    return [p if h else y for y, p, h in zip(observed, prediction, hidden)]
