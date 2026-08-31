import os

from django.utils import timezone
from datetime import timedelta

import yeast_lifespan_machine as ylm


EXPERIMENT_START_THRESHOLD = timedelta(days=4)

def start_initial_monitoring_scripts():
    ''' Launch the initial set of monitoring scripts for a recently launched experiments.
    
    The logic to find these experiments is:
        - experiments that have been started within `EXPERIMENT_START_THRESHOLD` (currently 4 days)
        - experiments that do not have a message posted with the database that these scripts have been launched.
    '''

    # Get message from experiments that have been started recently 
    messages_of_recently_started_experiments = ylm.db.models.ExperimentStatusUpdate.objects.filter(
        message__icontains='Timepoint 0 STARTED',
        timestamp__gte=timezone.now() - EXPERIMENT_START_THRESHOLD
    )

    recently_started_experiments = ylm.db.models.ExperimentConfig.objects.filter(
        # Get experiment objects from the messages query 
        experimentstatusupdate__in=messages_of_recently_started_experiments
    ).exclude(
        experimentstatusupdate__message__icontains='monitoring'
    ).exclude(
        experimentstatusupdate__message__contains='STOP MONITORING'
    )
    
    print(f'Found {len(recently_started_experiments)} experiments to start monitoring...')

    for e in recently_started_experiments:
        # Launch the monitoring scripts
        pids = e.start_experiment_monitor()
        
        # Post message with database that these have been launched. 
        # This will prevent these from being launched again. 
        # These scripts will post messages to chat threads themselves.
        esu, created = e.experimentstatusupdate_set.get_or_create(
                status='',
                timestamp=timezone.now(),
                message=f"Message monitoring script launched: {pids.get('message_monitor_pid')}",
                last_file_written='',
        )
        if created:
            esu.save()
            
        esu, created = e.experimentstatusupdate_set.get_or_create(
                status='',
                timestamp=timezone.now(),
                message=f"File monitoring script launched: {pids.get('file_monitor_pid')}",
                last_file_written='',
        )
        if created:
            esu.save()

def get_recently_started_experiments():
    ''' Get experiments that have been started within the last 4 days. '''
    messages_of_recently_started_experiments = ylm.db.models.ExperimentStatusUpdate.objects.filter(
        message__icontains='Timepoint 0 STARTED',
        timestamp__gte=timezone.now() - EXPERIMENT_START_THRESHOLD
    )
    return ylm.db.models.ExperimentConfig.objects.filter(
        # Get experiment objects from the messages query 
        experimentstatusupdate__in=messages_of_recently_started_experiments
    ).exclude(
        experimentstatusupdate__message__contains='STOP MONITORING'
    )
            
def restart_monitoring_scripts():
    ''' Restart monitoring scripts for recently launched experiments.
    
    The logic to find these experiments/scripts to restart is:
        - experiments that have been started within `EXPERIMENT_START_THRESHOLD` (currently 4 days)
        - experiments that do have started monitoring scripts.
        - scripts were the PID no longer are running.

    If a script is restarted, a message should be logged to the database updating the PID for this 
    and a chat message should be posted by the monitor script itself starting. 
    '''
    recently_started_experiments = get_recently_started_experiments()
    for e in recently_started_experiments:
        check_need_to_restart_message_monitoring_script(e)
        check_need_to_restart_file_monitoring_script(e)
        
          
def check_pid(pid):        
    """ Check For the existence of a unix pid. """
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    else:
        return True

def check_need_to_restart_message_monitoring_script(e):
    _check_monitoring_script(e, 'message')
    
def check_need_to_restart_file_monitoring_script(e):
    _check_monitoring_script(e, 'file')
        
def _check_monitoring_script(e, script_type):
    assert script_type in ['message', 'file']
    last_monitoring_message_of_type = e.experimentstatusupdate_set.filter(
        message__icontains=f'{script_type} monitoring script launched'
    ).last()
    if last_monitoring_message_of_type is None:
        # These were never started
        return
    pid = int(last_monitoring_message_of_type.message.split(':')[-1].strip())
    if check_pid(pid):
        # This process is still running, no need to do anything
        return 
    # Relaunch the monitoring script
    if script_type == 'message':
        pids = e.start_experiment_monitor(message_monitor=True, file_monitor=False)
    elif script_type == 'file':
        pids = e.start_experiment_monitor(file_monitor=True, message_monitor=False)
    # Post message with database that these have been launched. 
    # This will prevent these from being launched again. 
    # These scripts will post messages to chat threads themselves.
    esu, created = e.experimentstatusupdate_set.get_or_create(
            status='',
            timestamp=timezone.now(),
            message=f"{script_type.capitalize()} monitoring script launched: {pids.get(f'{script_type}_monitor_pid')}",
            last_file_written='',
    )
    if created:
        esu.save()
            

if __name__ == '__main__':
    ylm.db.connect()
    start_initial_monitoring_scripts()
    restart_monitoring_scripts()
