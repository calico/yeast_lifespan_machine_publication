import argparse
import json
import random
import string

import httplib2
from yeast_lifespan_machine.utils import config as _config

USERS_IDS = {
    ## To find a user's user_id, see https://stackoverflow.com/a/58923385
    ## user_name: user_id
}

def create_a_random_string(length=24):
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))

class ExperimentMessagePoster(object):
    MESSAGE_HEADERS = { 'Content-Type': 'application/json; charset=UTF-8'}
    # Bound every chat request. Without this httplib2 blocks indefinitely on an
    # unreachable/slow webhook host; because broadcast() posts run on threads
    # that finish_scope_tasks() later joins on the run thread, a hung POST would
    # otherwise wedge the whole timelapse. On timeout .request() raises, which
    # broadcast()'s _broadcast_to_chat catches and logs.
    REQUEST_TIMEOUT_SECONDS = 15
    def __init__(self, webhook_url=None, thread_name=None):
        if webhook_url is None:
            docs = 'https://developers.google.com/hangouts/chat/how-tos/webhooks'
            msg = ("Please configure with a webhook url for the google "
                   f"chatroom where you'd like to post. See {docs}"
                   " for more infomration.")
            raise ValueError(msg)
        self.webhook_url = webhook_url
        self.webhook_url += '&messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD'
        self.thread_name = thread_name

    def start_thread(self, msg=''):
        print('Attempting to start thread with message:')
        message = {'text': f'Starting thread for: {msg}'}
        message.update(
            thread={
                "threadKey": create_a_random_string(24)
            }
        )
        print(json.dumps(message, indent=2))
        http_obj = httplib2.Http(timeout=ExperimentMessagePoster.REQUEST_TIMEOUT_SECONDS)
        response = http_obj.request(
            uri=self.webhook_url,
            method='POST',
            headers=ExperimentMessagePoster.MESSAGE_HEADERS,
            body=json.dumps(message))
        self.check_response(response)
        self.thread_name = json.loads(response[1].decode())['thread']
        print('Thread started successfully! Thread name:', self.thread_name)
        return response

    def post(self, msg, mention=None):
        """ Post a message to the Google Chat Room.

            msg<str> | Message to be posted.

            mention <str>/<int>| "Mention" (notify) a/all user of this message.
                Defaults to no (mention='') notification.

                * `'all'` will notify all users in the chat room.
                * if `mention` is in `USERS_IDS`, the user_id will be pulled
                  from there.
                * if `mention` is an <int>, it will be used as is.

            To find a user's user_id, follow these instructions:
                https://stackoverflow.com/a/58923385
        """
        if self.thread_name is None:
            raise ValueError('Please start thread of provide thread info'
                             ' before posting')
        if mention == 'all':
            dashboard_url = _config.CONFIG.get('DASHBOARD_URL', '')
            if dashboard_url:
                msg = f'{msg}\n🔗 Dashboard: {dashboard_url}'
        if mention == 'all':
            mention = '<users/all> :'
        elif isinstance(mention, int):
            mention = f'<users/{mention:d}> :'
        elif isinstance(mention, str):
            if mention.lower() in USERS_IDS:
                mention = f'<users/{USERS_IDS.get(mention.lower()):d}>'
            else:
                mention = f'<users/{mention}> :'
        else:
            mention = ''
        msg = self.check_message_length(msg)
        message = {'text': f'{mention}{msg}'}
        message.update(
            thread={
                # "threadKey": self.thread_name.get('threadKey')
                "name": self.thread_name.get('name')
            }
        )
        print('Attempting to post message:')
        print(json.dumps(message, indent=2))
        http_obj = httplib2.Http(timeout=ExperimentMessagePoster.REQUEST_TIMEOUT_SECONDS)
        response = http_obj.request(
            uri=self.webhook_url,
            method='POST',
            headers=ExperimentMessagePoster.MESSAGE_HEADERS,
            body=json.dumps(message))
        self.check_response(response)
        return response

    def check_response(self, response):
        if not response[0]['status'].startswith('2'):
            raise ValueError(response[1])

    def check_message_length(self, msg):
        max_length = 4096
        extra = "Message was truncated!"
        if msg.endswith('```\n'): #TODO this could be a lot better
            extra = '```\n' + extra
        if len(msg) > max_length:
            msg = msg[:max_length-len(extra)-30] + extra
        return msg

opts = argparse.ArgumentParser(
    description='CL tool for posting messsages to chat'
)

opts.add_argument('-experiment_name',
                  type=str,
                  default=None,
                  help='Experiment Name')


opts.add_argument('-message',
                  type=str,
                  default='',
                  help='Message to post')

opts.add_argument('-alert',
                  type=str,
                  default=None,
                  help='Send an alert to a user.')

opts.add_argument('-account',
                  type=str,
                  default=None,
                  help='Use defualt account, or notify as acquistion scope.')

def main():
    # Delayed imports...
    import yeast_lifespan_machine as ylm
    from yeast_lifespan_machine.utils import config
    config_defaults = config.CONFIG
    args = opts.parse_args()
    ylm.db.connect()
    assert args.experiment_name is not None, 'You must provide an experiment name'
    webhook_url = config_defaults.get('PROCESSOR_CHAT_WEBHOOK')
    e = ylm.db.models.ExperimentConfig.objects.get(name=args.experiment_name)
    e.post_chat_message(args.message, mention=args.alert, account=args.account)
    print('Messaged posted successfully!')

if __name__ == '__main__':
    main()
