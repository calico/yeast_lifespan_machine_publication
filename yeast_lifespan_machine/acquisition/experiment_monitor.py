import argparse
import json
import sys
import time
import atexit

from django import db
from django.utils import timezone

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.acquisition import message_posting


def get_message_age(update):
    """get message age in minutes
    args:
        - update < ylm.db.models.ExperimentStatusUpdate >
    """

    time_delta = timezone.now() - update.timestamp
    time_delta_minutes = time_delta.days * 24 * 60 + time_delta.seconds // 60
    return time_delta_minutes


def alert_user(experiment_name, message, mention="all"):
    db.close_old_connections()
    exp_config = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    exp_config.post_chat_message(
        message, 
        account='experiment_monitor',
        mention=mention
    )


def monitor_experiment(experiment_name, expected_update_frequency=15, mention='all'):
    db.close_old_connections()
    acquired = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name).acquired
    while acquired == False:
        updates = ylm.db.models.ExperimentStatusUpdate.objects.filter(
            experiment__name=experiment_name
        )
        if len(updates) < 10:
            print("No updates needed. Experiment has not started yet")
            time.sleep(60)
            sys.stdout.flush()
            continue
            # to do: screen for "timepoint 0 started" in messages
        newest_message = min(updates, key=get_message_age)
        if get_message_age(newest_message) > expected_update_frequency:
            message = (
                f"{experiment_name} -- "
                f"Warning! Last message recieved {get_message_age(newest_message)} minutes ago."
                f"Was expecting update every {expected_update_frequency} minutes."
            )
            alert_user(experiment_name, message, mention=mention)
            break
        print("No updates needed. Sleeping for 60sec")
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
        f"Starting monitoring {args.experiment_name}. Expecting update every {args.expected_update_frequency}"
    )
    alert_user(
        args.experiment_name,
        mention=None,
        message=(
            f"Experiment monitor is now running for {args.experiment_name}. "
            f"If no messages are posted to database within "
            f"{args.expected_update_frequency} minutes, will post a message here."
        )
    )
    atexit.register(
        alert_user, 
        args.experiment_name, 
        message=f"Experiment monitor no longer running for {args.experiment_name}.",
        mention=args.mention_user
    )
    monitor_experiment(
        args.experiment_name, 
        expected_update_frequency=args.expected_update_frequency,
        mention=args.mention_user
    )
    
    