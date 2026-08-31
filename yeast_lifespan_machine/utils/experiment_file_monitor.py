import argparse
import sys
import time
import atexit

import numpy as np
from django import db

import yeast_lifespan_machine as ylm

from yeast_lifespan_machine.utils import experiment_utils

def alert_user(experiment_name, message, mention="all"):
    db.close_old_connections()
    exp_config = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    exp_config.post_chat_message(
        message, 
        account='experiment_monitor',
        mention=mention
    )


def monitor_experiment_files(experiment_name, expected_update_frequency=15, mention='all'):
    i = 0 
    while True:
        i += 1
        try:
            latest_timepoint_age = experiment_utils.get_latest_timepoint_file_age(experiment_name)
        except FileNotFoundError:
            images_found = False
            latest_timepoint_age = np.inf
        else:
            images_found = True
        try:
            lastest_position_age = experiment_utils.get_latest_position_file_age(experiment_name)
        except FileNotFoundError:
            position_images_found = False
            lastest_position_age = np.inf
        else:
            position_images_found = True
        if not images_found and not position_images_found:
            if i > 0:
                message = (
                    f"Warning! We haven't found any images for this experiment on the network yet!"
                )
                alert_user(experiment_name, message, mention=mention)
            else:
                print("Have not found any images yet, but maybe the experiment hasn't started")
                time.sleep(60)
                sys.stdout.flush()
                continue
        most_recent_file = min(latest_timepoint_age, lastest_position_age)    
        if most_recent_file > expected_update_frequency:
            message = (
                f"{experiment_name} -- "
                f"Warning! Last file was added to network {most_recent_file} minutes ago."
                f"Was expecting images every {expected_update_frequency} minutes."
            )
            alert_user(experiment_name, message, mention=mention)
            break
        print(f"Image found that was added {most_recent_file} minutes ago. Sleeping for 60sec")
        sys.stdout.flush()
        time.sleep(60)
        

arg_parser = argparse.ArgumentParser(description="")
arg_parser.add_argument(
    "-experiment_name",
    type=str,
    default=None,
    help="Used to specify a specific experiment",
)
arg_parser.add_argument(
    "-expected_update_frequency",
    type=int,
    default=15,
    help="Time window in minutes when we expect to see updates",
)

arg_parser.add_argument(
    "-mention_user",
    type=str,
    default='all',
    help="The user to alert",
)


if __name__ == "__main__":
    ylm.db.connect()
    args = arg_parser.parse_args()
    print(
        f"Starting monitoring {args.experiment_name} files. "
        f"Expecting new images every {args.expected_update_frequency} minutes."
    )
    alert_user(
        args.experiment_name,
        mention=None,
        message=(
            f"Experiment file monitor for {args.experiment_name} is now running. "
            f"If no files are added to network within "
            f"{args.expected_update_frequency} minutes, will post a message here."
        )
    )
    atexit.register(
        alert_user, 
        args.experiment_name, 
        message=f"Experiment file monitor for {args.experiment_name} no longer running.",
        mention=args.mention_user
    )
    monitor_experiment_files(
        args.experiment_name,
        expected_update_frequency=args.expected_update_frequency,
        mention=args.mention_user
    )    
    