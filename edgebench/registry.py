"""Registration boundary for trusted local extensions."""

import importlib
import re


def parts(value, n=1):
    names = value.split("/")
    if len(names) != n or any(not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in names):
        raise ValueError(
            f"Expected {n} slash-separated identifiers using letters, numbers, '_' or '-'"
        )
    return names


def resolve(value):
    module, attr = value.split(":")
    return getattr(importlib.import_module(module), attr)
