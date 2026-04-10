#!/bin/bash

# Run Flask app with correct Python path
cd "$(dirname "$0")"
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
python app.py "$@"
