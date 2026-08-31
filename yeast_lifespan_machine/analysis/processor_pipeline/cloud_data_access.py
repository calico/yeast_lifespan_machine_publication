from pathlib import Path
import os
import warnings

from google.api_core import exceptions
from google.cloud import storage

from yeast_lifespan_machine.utils import config


defaults = config.CONFIG

err_msg = (
    "Unable to load authentication token from "
    "GOOGLE_APPLICATION_CREDENTIALS environment variable. You will not have"
    "access to the GCS buckets if this is not set."
)
creds = os.environ.get(
    'YLM_GCS_RO_CREDENTIALS',
    defaults.get('YLM_GCS_RO_CREDENTIALS', None)
)

try:
    client = storage.Client(credentials=creds)
except exceptions.DefaultCredentialsError:
    warnings.warn(err_msg, UserWarning)
    client = None


def check_bucket_for_file(file_name, bucket_id):
    """Check a bucket for a file..."""
    if client is None:
        raise UserWarning(err_msg)
    try:
        bucket = client.get_bucket(bucket_id)
    except exceptions.NotFound as e:
        raise exceptions.NotFound(f'Bucket {bucket_id} not found!') from e
    blob = storage.Blob(bucket=bucket, name=file_name)
    return blob.exists(client)


def check_ylm_buckets(file_name):
    """Check all our buckets for a file... """
    for bucket_id in defaults.get('GCS_BACKUP_BUCKETS', []):
        if check_bucket_for_file(file_name, bucket_id):
            return bucket_id
    raise FileNotFoundError(
        f'Unable to find file -- {file_name} -- in any of our buckets!'
    )

def download_from_ylm_bucket(file_name, bucket_id, dest):
    # touch the file to make sure we have permissions here
    # This will also make sure that other ansync processes wont download this
    # file twice. (TODO is this true enough?)
    if client is None:
        raise UserWarning(err_msg)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    Path(dest).touch(exist_ok=False)
    try:
        bucket = client.get_bucket(bucket_id)
    except exceptions.NotFound as e:
        raise exceptions.NotFound(f'Bucket {bucket_id} not found!') from e
    try:
        blob = storage.Blob(bucket=bucket, name=file_name)
    except exceptions.NotFound as e:
        raise exceptions.NotFound(f'File {file_name} not found in bucket {bucket_id}!') from e
    with open(dest, "wb") as file_obj:
        blob.download_to_file(file_obj)