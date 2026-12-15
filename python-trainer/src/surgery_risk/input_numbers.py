"""Inference-only numeric guards; never change training/preparation policy."""
from decimal import Decimal, DecimalException
import math
from surgery_risk.real_data_spec import FLOAT32_MAX, FLOAT32_MIN_SUBNORMAL


def checked_number(value, field):
    """Validate BEFORE float32 conversion; retain Decimal's lexical nonzero flag.

    Python floats that already became zero upstream cannot be recovered. JSON
    entry points must therefore use the dedicated Decimal-preserving reader.
    """
    if type(value) not in (int, float, Decimal):
        raise ValueError(f"Numerical feature '{field}' must be a JSON number or null")
    try:
        number=float(value)
        nonzero=(not value.is_zero()) if isinstance(value,Decimal) else value!=0
        finite=value.is_finite() if isinstance(value,Decimal) else math.isfinite(number)
    except (OverflowError,ValueError,DecimalException):
        raise ValueError(f"Numerical feature '{field}' must be finite and fit float32") from None
    if not finite or not math.isfinite(number) or abs(number)>FLOAT32_MAX:
        raise ValueError(f"Numerical feature '{field}' must be finite and fit float32")
    if nonzero and (number==0 or abs(number)<FLOAT32_MIN_SUBNORMAL):
        raise ValueError(f"Numerical feature '{field}' is nonzero but below the supported float32 range")
    return number


def checked_text_number(text, field):
    try:
        value=Decimal(text.strip())
    except (DecimalException,ValueError,TypeError,AttributeError):
        # No source value is included in a user-facing exception.
        raise ValueError(f"Numerical feature '{field}' must be numeric") from None
    return checked_number(value,field)
