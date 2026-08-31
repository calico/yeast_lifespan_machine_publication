#!/bin/bash
## This script will start look for experiment monitor scripts that need to be (re)launched. 
## It is intended to be run periodically on a machine that has access to the ylm database. 

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
CODE_DIR=`dirname $SCRIPT_DIR`
WD="${CODE_DIR}/yeast_lifespan_machine"
DBPYTHON=`jq -r '.MONITOR_PYTHON_BIN'  $CODE_DIR/config.json`

export DJANGO_ALLOW_ASYNC_UNSAFE=TRUE
export PYTHONPATH=$CODE_DIR:$PYTHONPATH

umask 002
cd $WD
$DBPYTHON -m yeast_lifespan_machine.utils.experiment_monitor_launcher

