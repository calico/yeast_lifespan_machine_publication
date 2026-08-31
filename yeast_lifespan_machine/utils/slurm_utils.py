import subprocess
from io import StringIO
import time
import os

import pandas as pd
import re
import argparse

def squeue(*args):
    """
        This is just a wrapper around `sacct` command that parses
        it's output into a pandas dataframe.


    """
    cmd = ['squeue'] + [f"{i}" for i in args] + [r"--format=%all"]
    resp_str = _run_command(cmd)
    table = pd.read_csv(StringIO(resp_str), sep='|')
    if table.empty and '-j' in cmd:
        raise ValueError(f"JobId: {cmd[cmd.index('-j')+1]}) not in queue")
    return table


def sacct(*args):
    """
        This is just a wrapper around `sacct` command that parses
        it's output into a pandas dataframe.
    """
    cmd = ["sacct"] + [f"{i}" for i in args] + ['--parsable2']
    resp_str = _run_command(cmd)
    table = pd.read_csv(StringIO(resp_str), sep='|')
    if table.empty:
        raise ValueError(f'No accounting info for: {" ".join(cmd[1:-1])}')
    return table


def get_job_accounting_info(job_id, *args):
    """ Pass a job id to sacct command
    """
    return sacct('-j', job_id, *args)

def get_job_details(job_id):
    """ Get the details of a job's run returned as a dictionary.

        Note that this will only work for ~5 minutes after a job has completed.
        After this, these details are not tracked by slurm anymore.
    """
    cmd = [
        "scontrol",
        'show',
        f'jobid={job_id}',
    ]
    resp_str = _run_command(cmd)
    return {
        kv.split('=')[0]: "=".join(kv.split('=')[1:]) for kv in resp_str.split()
    }

def check_if_completed(job_id, ignore_failure=True):
    """ Check if all parts of a jobs have completed.

        Returns `True` is the dob has completed.

        Raises ValueError if there is no information on this job.

        If `ignore_failure=False` will raise UserWarning if any parts of the
        job had failed.
    """
    try:
        queue_table = squeue('-j', job_id)
    except ValueError:
        pass # Not in squeue
    else:
        return False # In squeue table, so still pending/running
    acct_table = get_job_accounting_info(job_id)
    if ignore_failure:
        return True
    else:
        if "FAILED" in acct_table.State.values or "TIMEOUT" in acct_table.State.values:
            raise UserWarning('Some parts of this job FAILED!')
        else:
            return True

def check_if_failed(job_id):
    """ Check if any part of a job has failed.

        Returns True if there are some failures, False if no failures (yet).

        Will return True even if not all parts of a job/array have finished.

        Raises ValueError if there is no information on this job.
    """
    check_if_completed(job_id) # ValueError if bad jobid
    try:
        acct_table = get_job_accounting_info(job_id)
    except ValueError:
        return False # all parts of jobs must still be pending
    else:
        return "FAILED" in acct_table.State.values


def get_out_of_memory_tasks(job_id):
    """ From an array job, return the array tasks that ran out of memory """
    table = get_job_accounting_info(job_id)
    table = table[table.JobID.str.match('^[0-9]+_[0-9]+$')]
    table = table[table.ExitCode=='7:0']
    if table.empty:
        return []
    return table.JobID.str.extract(
        '_([0-9]+)' # parse slurm_array_task_id
    )[
        0 # We want the first group returned by `extract`
    ].tolist()

def get_timed_out_tasks(job_id):
    """ From an array job, return the array tasks that timed out """
    table = get_job_accounting_info(job_id)
    table = table[table.JobID.str.match('[0-9]+_[0-9]+')]
    table = table[table.State=='TIMEOUT']
    if table.empty:
        return []
    return table.JobID.str.extract(
        '_([0-9]+)' # parse slurm_array_task_id
    )[
        0 # We want the first group returned by `extract`
    ].unique().tolist()

def get_unexpected_exit_code_tasks(job_id, expected_exit_codes=('0:0',)):
    """ Get a table of job tasks that did not exit as expected. """
    table = get_job_accounting_info(job_id)
    table = table[~table.ExitCode.isin(expected_exit_codes)]
    table = table[table.JobID.str.match('[0-9]+_[0-9]+')]
    table['TaskID'] = table.JobID.str.extract(
        '_([0-9]+)' # parse slurm_array_task_id
    )[
        0 # We want the first group returned by `extract`
    ].astype(int)
    table = table.sort_values('JobID')
    table = table.drop_duplicates(subset='TaskID')
    table = table.sort_values('TaskID')
    return table[
        ['JobID', 'State', 'ExitCode', 'TaskID']
    ].reset_index(drop=True)

def update_dependency(
    stuck_job_id,
    new_dependency_job_id='',
    dependency='afterok'
):
    """ Update the dependency of a job."""
    cmd = [
        "scontrol",
        'update',
        f'jobid={stuck_job_id:d}',
    ]
    if new_dependency_job_id:
        cmd.append(f'dependency={dependency}:{new_dependency_job_id}')
    else:
        cmd.append(f'dependency=')
    _run_command(cmd)

def read_job_stdout(job_id):
    """ Read the StdOut of a running or recently completed job."""
    details = get_job_details(job_id)
    with open(details['StdOut'], 'r') as fin:
        stdout = fin.read()
    return stdout

def read_job_stderr(job_id):
    """ Read the StdErr of a running or recently completed job."""
    details = get_job_details(job_id)
    with open(details['StdErr'], 'r') as fin:
        stderr = fin.read()
    return stderr

def wait_on_job(job_id, how='to_succeed', failfast=True, cmd=None, interval=1):
    """ Wait for a job to finish (or start to fail)

        args:
            job_id -- job_id to wait on
            how -- 'to_suceed', 'to_fail', 'any'.
            failfast -- If True, will return as soon as a job has begun to fail
            cmd -- bash command to execute once you are done waiting.
            interval -- seconds to wait between each poll.
    """
    assert how in ['to_succeed', 'to_fail', 'any']
    condition_met = _wait_on_job(
        job_id, how=how, failfast=failfast, interval=interval
    )
    if condition_met and cmd is not None:
        _run_command(cmd)
    return condition_met


def _wait_on_job(job_id, how, failfast, interval):
    if how == 'any':
        passed, failed = True, True
    elif how == 'to_fail':
        passed, failed = False, True
    elif how == 'to_succeed':
        passed, failed = True, False
    else:
        raise ValueError('Bad value for `how`')
    while True:
        ## The server has issues around midnight, 
        ## if between 00:00 and 00:10, just sleep for 60 seconds
        current_time = time.localtime()
        if current_time.tm_hour == 0 and current_time.tm_min < 10:
            time.sleep(60)
            continue
        if failfast:
            if check_if_failed(job_id):
                return failed
        try:
            completed = check_if_completed(job_id, ignore_failure=False)
        except UserWarning:
            return failed
        else:
            if not completed:
                time.sleep(interval)
            else:
                return passed

def _run_command(cmd):
    sub = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    _check_response(sub)
    return sub.stdout.decode('ascii')


def _check_response(completed_process):
    try:
        completed_process.check_returncode()
    except:
        stderr = completed_process.stderr.decode('ascii')
        if "Invalid job" in stderr:
            raise ValueError(
                'Invalid job id specified\n',
                f"Command: {' '.join(completed_process.args)}\n"
                f"{stderr}"
            )
        else:
            raise UserWarning(
                f"Command: {' '.join(completed_process.args)}\n"
                f"{stderr}"
            )
    else:
        return None

DEFAULT_SBATCH_OPTIONS = [
    "-p standard",
    "--job-name=test",
    "--ntasks=1",
    "--cpus-per-task=1",
    "-t 0-1:00 # time (D-HH:MM)",
    "--mem=1mb ",
]

def build_sbatch_header(options=None):
    if options is None:
        options = list(DEFAULT_SBATCH_OPTIONS)
    header_lines = ['#!/bin/bash']
    for o in options:
        header_lines.append('#SBATCH '+o)
    return "\n".join(header_lines)+'\n\n'

def sbatch(sbatch_path, *args):
    """ submit a job with sbatch.
        args:
            *sbatch_path <str> | Can be either:
                -path to sbatch file on disk
                -full sbatch script text (starting with #!/blah)
                -bash text (DEFAULT_SBATCH_OPTIONS is used to build header)
            *any other valid sbatch args

        returns: job_id <int> that was submitted

    """
    TMP_PATH = ".tmp.sbatch"
    if sbatch_path.startswith('#!/bin/bash'): # sbatch script as string
        with open(".tmp.sbatch", 'w') as fout:
            fout.write(sbatch_path)
        sbatch_path = TMP_PATH
    elif os.path.exists(sbatch_path):
        pass
    else: #" assume it is a set of commands..."
        sbatch_path = build_sbatch_header() + sbatch_path
        with open(".tmp.sbatch", 'w') as fout:
            fout.write(sbatch_path)
        sbatch_path = TMP_PATH
    cmd = ['sbatch', '--parsable'] + list(args) + [sbatch_path]
    resp = _run_command(cmd)
    if os.path.exists(TMP_PATH):
        os.remove(TMP_PATH)
    return int(resp)


def get_failed_task_ids(job_id):
    """ Get the task ids of failed tasks in a job.
    
    Returns a list of strings of slurm array task ids.
    """
    jobs = get_job_accounting_info(job_id)
    jobs = jobs[jobs.JobName != 'batch']
    jobs['task'] = jobs.JobID.str.extract('_([0-9]+)')
    failed = jobs[jobs.State != 'COMPLETED']
    return failed.task.values.astype(str).tolist()

def parse_jobs_to_df(job_text):
    """ Parse the output of `scontrol show` into a dataframe."""
    jobs = job_text.strip().split('\n\n')  # Split jobs by blank line
    data = []
    for job in jobs:
        lines = job.split('\n')
        job_data = {}
        for line in lines:
            pairs = line.split()  # Split line into key-value pairs
            for pair in pairs:
                if '=' in pair:
                    key, value = pair.split('=', 1)  # Split each pair into key and value
                    job_data[key] = value
        data.append(job_data)
    df = pd.DataFrame(data)
    return df

def scontrol_show_job(job_id):
    """ Get the details of a job's run returned as a dataframe.

        Returns a pandas dataframe with one row per job/task.

        Note that this will only work for ~5 minutes after a job has completed.
        After this, these details are not tracked by slurm anymore.
    """
    text = _run_command(['scontrol', 'show', 'job', str(job_id)])
    return parse_jobs_to_df(text)

def scancel(*args):
    """ Cancel a job with scancel.

        args:
            *args -- any valid scancel args
    """
    cmd = ['scancel'] + [f"{i}" for i in args]
    _run_command(cmd)

argparse = argparse.ArgumentParser()
argparse.add_argument(
    '--job_id', type=int, help='Job ID to wait on'
)
argparse.add_argument(
    '--how', type=str, help='How to wait on job', default='to_succeed'
)
argparse.add_argument(
    '--cmd', type=str, help='Command to run after job completes'
)
argparse.add_argument(
    '--failfast', type=bool, help='Return as soon as job starts to fail'
)
argparse.add_argument(
    '--interval', type=int, help='Seconds to wait between polls', default=60
)

def main_wait():
    args = argparse.parse_args()
    wait_on_job(
        args.job_id, 
        how=args.how, 
        cmd=args.cmd, 
        failfast=args.failfast, 
        interval=args.interval
    )

if __name__ == '__main__':
    main_wait()