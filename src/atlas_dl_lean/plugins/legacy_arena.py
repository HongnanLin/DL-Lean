"""Only for byte-exact @1 certificate replay. New templates never select this policy."""


def apply(metric, values, errors):
    if metric == "headroom_pp":
        if values[0][1] + 1e-10 < 2:
            errors.append("less than 2 pp headroom")
    elif metric == "fire_rate":
        errors.extend("unseen template activation below 70%: " + label
                      for label, rate in values if rate is not None and rate < .70)
