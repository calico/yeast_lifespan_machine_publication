from contextlib import redirect_stdout
import io
import os
import json
import inspect

import yeast_lifespan_machine as ylm

import logging

from yeast_lifespan_machine.process._logging import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


def quiet_conntect():
    """Function to connect to the database without printing anything to the console."""
    f = io.StringIO()
    with redirect_stdout(f):
        ylm.db.connect()


def expand_json(string):
    """Function to expand various forms of a json string into a python object."""
    if isinstance(string, dict):
        return string  # already expanded
    elif isinstance(string, str) & os.path.exists(string):
        with open(string, "r") as f:
            string = json.load(f)
    elif isinstance(string, str):
        string = json.loads(string)
    else:
        raise ValueError("Unable to parse this into a json object")
    return string


def get_function_args(func):
    """Get the required and optional arguments for a function."""
    signature = inspect.signature(func)

    required_args = []
    optional_args = []

    for param in signature.parameters.values():
        if param.default == inspect.Parameter.empty:
            if param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                required_args.append(param.name)
        else:
            optional_args.append(param.name)

    return tuple(required_args), tuple(optional_args)
