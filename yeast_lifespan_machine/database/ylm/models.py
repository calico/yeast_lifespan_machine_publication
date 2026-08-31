import base64
from io import BytesIO
import json
import os
import warnings
import subprocess

import numpy as np
from yeast_lifespan_machine.utils import tifffile

from django.db import models
from django import db
from django.core import validators
from django.utils import timezone

from yeast_lifespan_machine.utils import hyperstack_compression
from yeast_lifespan_machine.utils import stack_utils
from yeast_lifespan_machine.utils import cloud_storage

from yeast_lifespan_machine.utils import config
defaults = config.CONFIG

def array_to_string(array):
    """ Save a numpy array into a compressed ascii string"""
    buffer = BytesIO()
    np.savez_compressed(buffer, array)
    return base64.encodebytes(buffer.getbuffer()).decode("ascii")


def string_to_array(byte_string):
    """ Read a compressed ascii string into a numpy array"""
    for k, v in np.load(
        BytesIO(base64.decodebytes(byte_string.encode("ascii")))
    ).items():
        return v


class ExperimentConfig(models.Model):
    """
    Experiment configuration: One should be created for each new experiment.
    Stores imaging set up information and other experimental parameters

    == DB Fields ==
    id <int> | database id
    img_to_bool <str> | np.savez_compressed bytes encoded as ascii. See the
        string_to_array and array_to_string method on how to read these.
        This is a 4-D array (n_positions x
                             n_z_planes x
                             n_imaging_channels x
                             n_timepoints).
        Values in this array are [True|False] on whether this image to be
        taken or not.
    img_to_z_offset <str> | Similar to img_to_bool, but values in this array
        are floats on z positions (µm relative to optimal focus) for each image.
    img_to_time_offset <str> | Similar to img_to_bool, but values in this array
        are ints representing the time from the beginning of the experiment that
        this image should be taken.
    img_to_time_offset_actual <str> | When the images were actually taken.
    microfluidic_chip <int> | ForeignKey to MicrofluidicChip table. This is the
        chip used in this experiment.
    scope <int> | ForeignKey to to the Scopes table. This is the config for the
        scope used for this experiment.
    owner_email <str> | Email of the persoon that should care about this
        experiment.
    name <str> | Name of the experiment. This should follow the
        YYYYMMDD_ExperimentName format.
    description <str> | Natural language description of the experiment.
        Expecting this to be 1-2 sentences.
    output_directory <str> | Relative path for where data will end up. Appended
        onto Scope.local_storage_path, Scope.remote_data_folder,
        /data/yeast_lifespan_machine/raw/. This is usually
        {experiment_name}/data. This results in the data ending up at:
        /data/yeast_lifespan_machine/raw/{experiment_name}/data
    version <int> | Version of the experiment. This field is trying to future
        proof. No experiments are > version 1 right now.
    acquired <Bool> | True/False if the experiment has been acquired.
    processed <Bool> | True/False if the data has been processed.
    qc_performed <Bool> | True/False if qc has been performed on the experiment
        data/results. Results from experiments that are False should be used
        extremely carefully and no guarantees are made any part of the
        experiment.
    interrupted_but_process_anyway <Bool> | True/False if the experiment was
        interrupted but should still be processed. Default is False.
    force_process <Bool> | True/False to force processing of the experiment
        regardless of other checks. Default is False.
    event_thread <str> | JSON string containing thread name information for
        google chat thread.

    == Magic Django atributes == These attributes are automatically generated.

    devicelayout | Returns object in DeviceLayout table that
        references this experiment as a OneToOne relationship.
    experimentstatusupdates_set | Returns a query object that references
        ExperimentStatusUpdate objects that reference this experiment.
    interventions_set | Returns a query object that references
        Intervention objects that reference this experiment.
    experimentimagingchannel_set | Returns a query object that references
        all ExperimentImagingChannel objects for this experiment.

    """

    id = models.AutoField(primary_key=True)
    img_to_bool = models.TextField(max_length=4000000)
    img_to_z_offset = models.TextField(max_length=4000000)
    img_to_time_offset = models.TextField(max_length=4000000)
    img_to_time_offset_actual = models.TextField(
        max_length=4000000, default=""
    )

    num_positions = models.IntegerField(default=0)
    num_z_planes = models.IntegerField(default=0)
    num_channels = models.IntegerField(default=0)
    num_timepoints = models.IntegerField(default=0)

    microfluidic_chip = models.ForeignKey(
        "MicrofluidicChip", blank=True, null=True, on_delete=models.SET_NULL
    )
    scope = models.ForeignKey(
        "Scope", blank=True, null=True, on_delete=models.SET_NULL
    )
    owner_email = models.CharField(max_length=2048)
    name = models.CharField(
        max_length=255, unique=True, default="YYYYMMDD_ExperimentName"
    )
    description = models.TextField()
    output_directory = models.CharField(max_length=2048)
    version = models.IntegerField()
    acquired = models.BooleanField(default=False)
    processed = models.BooleanField(default=False)
    qc_performed = models.BooleanField(default=False)
    interrupted_but_process_anyway = models.BooleanField(default=False)
    force_process = models.BooleanField(default=False)
    event_thread = models.CharField(max_length=255, default="", null=True)

    def __str__(self):
        return "%s" % self.name

    @staticmethod
    def array_to_string(array):
        """ Save a numpy array into a compressed ascii string"""
        buffer = BytesIO()
        np.savez_compressed(buffer, array)
        return base64.encodebytes(buffer.getbuffer()).decode("ascii")

    @staticmethod
    def string_to_array(byte_string):
        """ Read a compressed ascii string into a numpy array"""
        for k, v in np.load(
            BytesIO(base64.decodebytes(byte_string.encode("ascii")))
        ).items():
            return v

    def get_img_to_bool(self):
        """ Getter for accessing img_to_bool attribute as an array"""
        return self.string_to_array(self.img_to_bool)

    def get_img_to_z_offset(self):
        """ Getter for accessing img_to_z_offset attribute as an array"""
        return self.string_to_array(self.img_to_z_offset)

    def get_img_to_time_offset(self):
        """ Getter for accessing img_to_time_offset attribute as an array"""
        return self.string_to_array(self.img_to_time_offset)

    def get_img_to_time_offset_actual(self):
        if self.img_to_time_offset_actual == "":
            return self.string_to_array(self.img_to_time_offset)
        else:
            return self.string_to_array(self.img_to_time_offset_actual)

    def get_img_names(self):
        """
        Returns a list of (c_index, ImagingChannel.name)
        """
        db.close_old_connections()
        # Use select_related to pre-fetch the imaging_channel in the same query.
        # This avoids a separate database query for each channel.
        channels = self.experimentimagingchannel_set.select_related('imaging_channel').all()
        return [
            (c.c_index, getattr(c.imaging_channel, "name", None))
            for c in channels
        ]

    @property
    def img_types(self):
        """ Get `img_types` as a list of ImagingChannel.names. """
        try:
            self._img_types_found = [
                c[1] for c in sorted(self.get_img_names(), key=lambda x: x[0])
            ]
            return self._img_types_found
        except:  ## Incase the database isn't currently available.
            print("Something went wrong accessing the database!")
            print("   Will return the img_types we found last time")
            return getattr(self, "_img_types_found", None)

    def post_chat_message(self, message, account=None, mention=''):
        """ Post a message to this experiment's thread.

            If a thread does not already exist, one will be created.

            args:
                msg <str> | message to be posted
            kwargs:
                account <str>/<None> | The account/webhook hook that will be
                    used to post the message. If None, defaults to what is set
                    as `PROCESSOR_CHAT_WEBHOOK` in the config.json file.
                mention <str>|<int> | Add a notification? See additional docs in
                    ylm.acquistion.message_posting.ExperimentMessagePoster.post.

        """
        if not self.event_thread:
            mp = self.start_chat_thread(account)
        else:
            mp = self._create_message_poster(account)
            mp.thread_name = json.loads(self.event_thread)
        return mp.post(message, mention=mention)

    def start_chat_thread(self, account=None):
        """ Start a thread for this experiment.

            account -- The account/webhook hook that will be used to post the
                message. If None, defaults to what is set as
                `PROCESSOR_CHAT_WEBHOOK` in the config.json file.

        """
        if self.event_thread:
            raise ValueError(
                'Thread already exists for this experiment!\n'
                'Reset `event_thread` atrribute if you want to start a new'
                ' thread'
            )
        mp = self._create_message_poster(account)
        mp.start_thread(msg=f"{self.name}")
        self.event_thread = json.dumps(mp.thread_name)
        self.save()
        return mp

    def _get_webhook(self, account=None):
        from yeast_lifespan_machine.utils import config # delayed import
        config_defaults = config.CONFIG
        if account is None:
            return config_defaults.get('PROCESSOR_CHAT_WEBHOOK')
        elif account == 'scope':
            return self.scope.webhook_url
        elif account == 'experiment_monitor':
            return config_defaults.get('MONITOR_CHAT_WEBHOOK')
        else: # assume this is a url, TODO should we check it?
            return account

    def _create_message_poster(self, account=None):
        """ Help function to create message poster object"""
        from yeast_lifespan_machine.acquisition import message_posting
        webhook = self._get_webhook(account)
        mp = message_posting.ExperimentMessagePoster(
            webhook_url=webhook,
            thread_name=None
        )
        return mp

    def schedule_valve_change(self, time_minutes, valve_state_name):
        # Check if state is known...
        allowed_valve_state_names = json.loads(
            self.scope.microfluidicscontrollerconfig.valve_named_states
        )
        assert valve_state_name in allowed_valve_state_names
        
        intervention, created = Intervention.objects.get_or_create(
            experiment=self,
            update_type=InterventionType.objects.get(
                name='change_valve',
            ),
            data=json.dumps([
                time_minutes, # time in minutes
                valve_state_name
            ])
        )
        if created:
            intervention.save()
        else:
            warnings.warn("Intervention like this already exists!")

    def pause_acquisition(self, extra_data=None):
        payload = {'action': 'pause'}
        if extra_data:
            payload.update(extra_data)
        intervention = Intervention.objects.create(
            experiment=self,
            update_type=InterventionType.objects.get(
                name='remote_acquisition_control',
            ),
            data=json.dumps(payload),
        )
        return intervention

    def resume_acquisition(self, extra_data=None):
        payload = {'action': 'resume'}
        if extra_data:
            payload.update(extra_data)
        intervention = Intervention.objects.create(
            experiment=self,
            update_type=InterventionType.objects.get(
                name='remote_acquisition_control',
            ),
            data=json.dumps(payload),
        )
        return intervention

    def safety_fault_acquisition(self, extra_data=None):
        payload = {'action': 'safety-fault'}
        if extra_data:
            payload.update(extra_data)
        intervention = Intervention.objects.create(
            experiment=self,
            update_type=InterventionType.objects.get(
                name='remote_acquisition_control',
            ),
            data=json.dumps(payload),
        )
        return intervention

    def clear_safety_fault(self, extra_data=None):
        """Clear a safety fault condition.

        This should only be called after the underlying issue has been
        investigated and resolved.  The experiment script will still need
        to be restarted manually — this simply resets the remote state so
        the dashboard no longer shows the fault.
        """
        payload = {'action': 'clear-safety-fault'}
        if extra_data:
            payload.update(extra_data)
        intervention = Intervention.objects.create(
            experiment=self,
            update_type=InterventionType.objects.get(
                name='remote_acquisition_control',
            ),
            data=json.dumps(payload),
        )
        return intervention

    def is_safety_faulted(self):
        """Check if there is an uncleared safety fault.

        Scans remote_acquisition_control interventions in reverse order.
        A ``safety-fault`` is only considered cleared by a
        ``clear-safety-fault`` action — other actions like ``resume`` or
        ``pause`` do not clear it.
        """
        db.close_old_connections()
        interventions = (
            Intervention.objects
            .filter(
                experiment=self,
                update_type__name='remote_acquisition_control',
            )
            .order_by('-id')
        )
        for intervention in interventions:
            try:
                action = json.loads(intervention.data).get('action')
            except (json.JSONDecodeError, AttributeError):
                continue
            if action == 'safety-fault':
                return True
            if action == 'clear-safety-fault':
                return False
        return False

    def schedule_pressure_change(self, time_minutes, regulator_idx, pressure_psi):
        # Check if regulator_idx is valid
        assert regulator_idx in range(
            self.scope.microfluidicscontrollerconfig.regulator_n_channels
        )
        # Check if pressure_psi is valid
        assert 0 <= pressure_psi <= (
            self.scope.microfluidicscontrollerconfig.regulator_max_psi
        )
        intervention, created = Intervention.objects.get_or_create(
            experiment=self,
            update_type=InterventionType.objects.get(
                name='change_pressure',
            ),
            data=json.dumps([
                time_minutes, # time in minutes
                regulator_idx,
                pressure_psi
            ])
        )
        if created:
            intervention.save()
        else:
            warnings.warn("Intervention like this already exists!")


    def start_experiment_monitor(
            self, 
            expected_update_frequency=None,
            message_monitor=True,
            file_monitor=True,
            mention='all',
        ):
        from yeast_lifespan_machine.utils import config # delayed import
        config_defaults = config.CONFIG
        
        # Create folders/get path for log
        experiment_dir = os.path.join(
            config_defaults.get('PROCESSOR_PIPELINE_RESULTS_DIR'),
            self.name
        )
        os.makedirs(experiment_dir, exist_ok=True)
        log_path = os.path.join(experiment_dir, 'monitor.log')
        if expected_update_frequency is None:
            max_interval = np.diff(self.get_img_to_time_offset()[0, 0, 0]).max()
            expected_update_frequency = max_interval

        # The monitor subprocesses inherit this process's environment (incl.
        # PYTHONPATH), so the package is already importable — no path munging.
        current_env = os.environ.copy()

        # Launch script is a subprocess
        cmd = [
            config_defaults.get('MONITOR_PYTHON_BIN'),
            '-m',
            'yeast_lifespan_machine.acquisition.experiment_monitor',
            '-experiment_name',
            self.name,
            '-expected_update_frequency',
            f'{expected_update_frequency}',
            '-mention_user',
            mention
        ]
        if message_monitor:
            p = subprocess.Popen(
                cmd,
                stdout=open(log_path, 'a'),
                stderr=open(log_path, 'a'),
                preexec_fn=os.setpgrp,
                env=current_env
            )
            print(f'Experiment message monitor started! Output is being written to `{log_path}`')
            message_monitor_pid = p.pid
        else:
            message_monitor_pid = None
        file_log_path = os.path.join(experiment_dir, 'file_monitor.log')
        # Launch script is a subprocess
        cmd = [
            config_defaults.get('MONITOR_PYTHON_BIN'),
            '-m',
            'yeast_lifespan_machine.utils.experiment_file_monitor',
            '-experiment_name',
            self.name,
            '-expected_update_frequency',
            f'{expected_update_frequency}',
            '-mention_user',
            mention
        ]
        if file_monitor:
            p = subprocess.Popen(
                cmd,
                stdout=open(file_log_path, 'a'),
                stderr=open(file_log_path, 'a'),
                preexec_fn=os.setpgrp,
                env=current_env
            )
            print(f'Experiment file monitor started! Output is being written to `{file_log_path}`')
            file_monitor_pid = p.pid
        else:
            file_monitor_pid = None
        return {
            'message_monitor_pid': message_monitor_pid,
            'file_monitor_pid': file_monitor_pid
        }

    def stop_monitoring(self):
        """ Stop monitoring this experiment. 
        
        This will prevent the experiment monitor from relaunching. 
        """
        esu, created = self.experimentstatusupdate_set.get_or_create(
                status='',
                timestamp=timezone.now(),
                message='STOP MONITORING',
                last_file_written='',
        )
        if created:
            esu.save()

class ExperimentImagingChannel(models.Model):
    """
    Links a particular imaging channel to an experiment.

    == DB Fields ==
    id <int> | database id
    c_index <int> | Used to index in to c dimension ExperimentConfig.img_to_*
        arrays.
    imaging_channel <ForeignKey> | link to ImagingChannel object. This defines
        the image to take.
    experiment <ForeignKey> | Link to a ExperimentConfig object.

    """

    id = models.AutoField(primary_key=True)
    c_index = models.IntegerField()
    imaging_channel = models.ForeignKey(
        "ImagingChannel", on_delete=models.SET_NULL, null=True, blank=True
    )
    experiment = models.ForeignKey(ExperimentConfig, on_delete=models.CASCADE)

    class Meta:
        """ Only one c_index of a given number should exist in each experiment."""

        unique_together = ("experiment", "c_index")

    def __str__(self):
        try:
            return "%s_c%d%s" % (
                self.experiment.name,
                self.c_index,
                self.imaging_channel.name,
            )
        except AttributeError:
            return "%s_c%d%s" % (self.experiment.name, self.c_index, "null")


class MicrofluidicChip(models.Model):
    """
    Identifies a particular microfluidic device.

    TODO(nhthayer) Add additional fields for device description.
    TODO(nhthayer) Change wafer to be foreign key.

    == DB Fields ==
    id <int> | database id
    name <str> | name of microfluidic chip. Tends to match YYYYMMDD.WaferID
        format. However this name format is not enforced.
    date_made <DateField> | Date that the chip was made.
    wafer <str> | Name of wafer that was used to make this device. This will
        likely eventually be a key in another table that descibes other
        properties of the wafer.
    n_channels <int> | Number of channels that this device has. If `wafer` ever
        becomes it's own table, this should probably be pulled from there.
    position <str> | Wafers tend to have 3 positions. This field describes
        which position on the wafer that this device came from.
    notes <str> | Any additional notes that should accompany this device. (e.g
        noted defects, warnings, etc.) These are meant to be read by a human.

    == Magic django attributes ==

    experimentconfigs_set | Returns object in ExperimentConfig table that
        references this chips as a ForeignKey. Use this to identify all
        experiments that used this microfluidic chip.

    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=255, unique=True)
    date_made = models.DateField(auto_now=False, auto_now_add=False)
    wafer = models.CharField(max_length=2048)
    n_channels = models.IntegerField(default=24, blank=True)
    position = models.CharField(max_length=2048)
    notes = models.TextField(max_length=4000000)

    def __str__(self):
        return "%s" % self.name


class Ingredient(models.Model):
    """
    Represents a particular media ingredient

    == DB Fields ==

    name <str> | Name of the ingredient.
    pubchem_id <int> | The pubchem id of this chemical.

    == Magic django attributes ==
    recipeingredient__set <Query> | Query object containing every
        RecipeIngredient object that refers to this ingedient.

        Used like:
            Get a list/query of recipes that use glucose as a carbon source:
            ```
            i = Ingredient.objects.get(pubchem_id=5793)
            ri_q = i.recipeingredient__set.filter(category__contains='carbon')
            recipes = Recipes.objects.filter(recipeingredient__in=ri_q)
            ```
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(
        max_length=255, default="", blank=True, unique=True
    )
    pubchem_id = models.IntegerField(null=True, blank=True, unique=True)

    def __str__(self):
        return f"{self.name} <{self.pubchem_id}>"


class RecipeIngredient(models.Model):
    """
    Represents an ingredient that is part of a recipe.

    == DB Fields ==
    recipe <ForiegnKey> | Link to the recipe object that this ingredient
        was added to.
    ingredient <ForiegnKey> | Link to the ingredient that was added.
    category <str> | Reason this ingredient was added. See available choices:
            -'primary_carbon_source'
            -'alternative_carbon_source'
            -'primary_nitrogen_source'
            -'alternative_nitrogen_source'
            -'amino_acid'
            -'vitamin'
            -'misc.'
    concentration <Float> | Concentration of this ingredient.
    units <str> | Units of the concentration. Please try to use molar!
    """

    id = models.AutoField(primary_key=True)
    ingredient = models.ForeignKey(
        "Ingredient", blank=False, null=False, on_delete=models.CASCADE
    )
    recipe = models.ForeignKey(
        "Recipe", blank=False, null=False, on_delete=models.CASCADE
    )
    category = models.CharField(
        blank=False,
        null=False,
        max_length=32,
        choices=(
            ("primary_carbon_source", "Primary Carbon Source"),
            ("alternative_carbon_source", "Alternative Carbon Source"),
            ("primary_nitrogen_source", "Primary Nitrogen Source"),
            ("alternative_nitrogen_source", "Primary Nitrogen Source"),
            ("amino_acid", "Amino Acid"),
            ("vitamin", "Vitamin"),
            ("drug", "Drug"),
            ("misc.", "Misc."),
        ),
        default="misc.",
    )
    concentration = models.FloatField(null=True, blank=True)
    units = models.CharField(
        max_length=32, default="M", blank=True, null=False
    )

    def __str__(self):
        return f"{self.ingredient.name}-{self.recipe.name}"


class Recipe(models.Model):
    """
    Represents a particular combination of ingredients to use as a media.

    == DB Fields ==

    name <str> | Name of the media recipe. Attempt to follow the following convention:
        {BaseMix (e.g. YNB)}+{AminoAcids (SC|TRP|LEU)}+{carbon_source ('Glucose')}+{drugs (e.g. G418)}-{pH}
    pH <float> | Specified pH of the media recipe.

    == Magic django attributes ==

    recipeingredient__set <query> | Query object that contains all of the recipe
        ingredients that are part of this recipe.

    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=255, blank=True, null=True)
    pH = models.FloatField(blank=True, null=True)

    def __str__(self):
        return f"{self.name}"


class Media(models.Model):
    """
    Represents a particular lot of media.

    == DB Fields ==

    date_made <DateTime> | Date the the media was made.
    recipe <ForiegnKey> | Link to the recipe object that was used for this media
    creators_initials <str> | Initials of whovever made the media.
    creators_notes <str> | Human readadble/parsable notes from creator of media.
    measured_pH <float> | pH of the media (measured when made)
    alias <str> | Lot alias, an alternative id field if user wants to create a series or batch of medias.

    """

    id = models.AutoField(primary_key=True)
    date_made = models.DateField(null=True, blank=True)
    recipe = models.ForeignKey(
        "Recipe", blank=False, null=False, on_delete=models.CASCADE
    )
    creators_initials = models.CharField(max_length=8, default="", blank=True)
    creators_notes = models.TextField(max_length=2048, blank=True, default="")
    measured_pH = models.FloatField(blank=True, null=True)
    alias = models.CharField(max_length=64, default="", blank=True)

    def __str__(self):
        return f"{self.recipe.name}-{self.date_made}"


class DeviceLayout(models.Model):
    """
    Represents the layout of media and strains used in an experiment.
    Each channel used in the experiment should have a ChannelLayout entry
    that references an object of this class.

    == DB Fields ===
    id <int> | unique db id
    experiment <OneToOne> | Link to ExperimentConfig object.

    == Magic django attributes ==
    channellayout_set | Returns a query object that references all
        ChannelLayout objects that reference this DeviceLayout.
    """

    id = models.AutoField(primary_key=True)
    experiment = models.OneToOneField(
        ExperimentConfig, on_delete=models.CASCADE
    )

    def __str__(self):
        try:
            return "%s_medialayout" % self.experiment.name
        except AttributeError:
            return "DeviceLayout<%d>" % self.id

    def empty_channels(self):
        """
        Returns a list of channels with no media/strain
        specified for this experiment.
        """
        connected_channels = self.loaded_channels()
        n_channels = self.experiment.microfluidic_chip.n_channels
        all_channels = set(range(1, n_channels + 1))
        return sorted(list(all_channels - set(connected_channels)))

    def loaded_channels(self):
        """
        Returns a list of channels that have media/strain layouts specified.
        """
        connected_channels = [
            c.channel_number for c in self.channellayout_set.all()
        ]
        return connected_channels


class ChannelLayout(models.Model):
    """
    Represents media/strains connected to a channel on a micofluidic device.

    == DB Fields ===
    id <int> | unique db id
    channel_number <int> | Channel of microfluidic device.
    device_layout <ForeignKey> | Link to a parent DeviceLayout object.
    strain <ForeignKey> | Link to the Strain object loaded into this channel.
    culture <ForeignKey> | Link to a Culture object with details about the
        culture that was loaded into this channel.

    == Magic django attributes ==
    mediaport_set | Returns a query object that references all
        MediaPort objects that reference this ChannelLayout.
    """

    id = models.AutoField(primary_key=True)
    channel_number = models.IntegerField()
    device_layout = models.ForeignKey(DeviceLayout, on_delete=models.CASCADE)
    strain = models.ForeignKey(
        "Strain", blank=True, null=True, on_delete=models.SET_NULL
    )
    failed = models.BooleanField(blank=True, default=False)
    ## TODO<nhthayer> Probably do not need strain attribute anymore.
    ## Existing entries should be migrated to use `culture` object (which
    ## itself has a link to a strain object)
    culture = models.ForeignKey(
        "Culture", blank=True, null=True, on_delete=models.SET_NULL
    )

    class Meta:
        """ Only one channel of a given number should exist on each device layout."""

        unique_together = ("device_layout", "channel_number")

    def __str__(self):
        try:
            return "%s_channel%d" % (
                self.device_layout.experiment.name,
                self.channel_number,
            )
        except AttributeError:
            return "ChannelLayout<%d>" % self.id

    def mark_failed(self, failed=True):
        self.failed = failed
        self.save()
        self.processedcatcher_set.update(failed=failed)

class Culture(models.Model):
    """
    Represents a culture that was loaded into a microfluidic channel.

    == DB Fields ==

    id <int> | unique db id
    strain <ForeignKey> | Link to a Strain object.
    od600 <float> | OD600 at the time of loading.
    notes <json string> | Exta information about the culture:
        e.g. {'culture_method': 'flask' | '24-well U Bottom Plate' | 'tube',
              'coulter_counter': volume <float>}

    channellayout_set | Returns a query object that references all channels
        that were loaded with this culture.

    """

    id = models.AutoField(primary_key=True)
    strain = models.ForeignKey(
        "Strain", blank=True, null=True, on_delete=models.SET_NULL
    )
    od600 = models.FloatField(null=True, blank=True)
    media = models.ForeignKey(
        "Media", null=True, blank=True, on_delete=models.SET_NULL
    )
    notes = models.TextField(max_length=2048, blank=True, default="")


class MediaPort(models.Model):
    """
    Represents media connected to a specific port of microfluidic channel.

    == DB Fields ===
    id <int> | unique db id
    port_letter <str> | Port letter of microfluidic channel ['A'|'B'|'C'].
    channel_layout | Link to a parent ChannelMediaLayout object.
    """

    id = models.AutoField(primary_key=True)
    port_letter = models.CharField(max_length=1)
    media = models.ForeignKey(
        "Media", blank=True, null=True, on_delete=models.SET_NULL
    )
    channel_layout = models.ForeignKey(ChannelLayout, on_delete=models.CASCADE)

    def __str__(self):
        try:
            return "%s_channel%d_port%s" % (
                self.channel_layout.device_layout.experiment.name,
                self.channel_layout.channel_number,
                self.port_letter,
            )
        except AttributeError:
            return "ConnectedMedia<%d>" % self.id


class Strain(models.Model):
    """
    Identifies a particular strain of yeast.
    NOTE(exue,nhthayer) Implement pulling of strains from each lab's google sheet database
    https://docs.google.com/spreadsheets/d/1V17tCIhxkKpVrjahBjWHymMFZBniVLJLZotHVeQAOyE/edit#gid=799224843

    For now, we should just add strains here as they are run and ensure that
    `name` is somehow a identifier in one of these other databases.

    == DB Fields ===
    id <int> | unique db id
    name <str> | Strain name
    genotype_string <str> | Genotype using accepted yeast nomenclature.
        https://wiki.yeastgenome.org/images/8/8f/Cherry_1995_PMID_7660459.pdf

    == Magic django attributes ==
    channellayout_set | Returns a query object that references
        ChannelStrainLoaded objects that reference this Strain. Can be used
        to trace back to which experiments used this Strain.
    strainmutation_set | Returns a query object that references all
        StrainMutation objects that reference this strain. Can be used to
        find all mutations that this strain has.
    strainfluorescentmarker_set | Returns a query object that references all
        StrainFluorescentMarker objects that reference this strain. Can be used
        to find all FluorescentMarker that this strain has.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=255, unique=True)
    genotype_string = models.TextField(max_length=1024, blank=True, default="")
    notes = models.TextField(
        max_length=1024, blank=True, default=json.dumps({})
    )

    def __str__(self):
        return "ID:%d-Strain:%s" % (self.id, self.name)


class StrainMutation(models.Model):
    """ Table to connect Mutations to a particular strain"""

    id = models.AutoField(primary_key=True)
    strain = models.ForeignKey(Strain, on_delete=models.CASCADE)
    mutation = models.ForeignKey("Mutation", on_delete=models.CASCADE)


class StrainFluorescentMaker(models.Model):
    """ Table to connect FluorescentMarkers to a particular strain"""

    id = models.AutoField(primary_key=True)
    strain = models.ForeignKey(Strain, on_delete=models.CASCADE)
    fluorescentmarker = models.ForeignKey(
        "FluorescentMarker", on_delete=models.CASCADE
    )


class Mutation(models.Model):
    """
    Identfies a mutation in a yeast strain.

    == DB Fields ===
    id <int> | unique db id
    gene <str> | Gene that this mutation affects
    description <str> | Natural language description of the allele.
    allele_type <str> | 'null', 'overexpression', 'loss_of_function',
        'inducible_by_{reagent}'. <TODO? enforce this list?>
    """

    id = models.AutoField(primary_key=True)
    gene = models.CharField(max_length=256)
    description = models.TextField(max_length=1024, blank=True, default="")
    allele_type = models.CharField(max_length=256)

    def __str__(self):
        return "%s<%s>" % (self.gene, self.allele_type)


class FluorescentMarker(models.Model):
    """
    Identfies a fluorescent marker in a yeast strains

    id <int> | unique db id
    description <str> | Natural language description of the allele.
    locus <str> | locus description in accepted yeast nomenclature.
        https://wiki.yeastgenome.org/images/8/8f/Cherry_1995_PMID_7660459.pdf
    fluorescent_protein <str> | The name of the fluorescent protein (
        gfp, rfp, mNeonGreen, etc)
    protein_tagged <str> | The name of the protein tagged.
    structure_visualized <str> | Name of the organelle that is visualized with
        this marker. Add complications to the 'description' field (e.g
            "relocalizes under stress", etc. )
    imaged_by <ManyToManyField> | Links to the ImagingChannelType objects that
        can be used to visualize this marker.
    """

    id = models.AutoField(primary_key=True)
    description = models.TextField(max_length=1024, blank=True, default="")
    locus = models.CharField(max_length=256, blank=True, default="")
    fluorescent_protein = models.CharField(
        max_length=256, blank=True, default=""
    )
    protein_tagged = models.CharField(max_length=256, null=True, default="")
    structure_visualized = models.CharField(
        max_length=256, blank=True, default=True
    )
    imaged_by = models.ManyToManyField("ImagingChannelType", blank=True)

    def __str__(self):
        return "%s" % self.locus


class InterventionType(models.Model):
    """
    Identifies and describes a type of intervention for a microfluidic experiment.

    TODO(nhthayer) -- Each scope can link to allowed interventions? So that we
    can easily indentify which scopes have which capability.

    Currently implemented
        `reschedule` -- Recreate the imaging schedule. This should be called
            if anything has changed in ExperimentConfig.img_to_bool,
            ExperimentStatusUpdate.img_to_z_offset or
            ExperimentConfig.img_to_time_offset. This Intervention does not
            need any information inlcuded in Intervention.data
        `change_valve` -- Change valve state. Intervention.data for this type
            should be a json string containing a 2-tuple:
            (`when<int>`, `state<str>`). This information is then provided to
            experiment.YlmExperiment.schedule_valve_change.

    == DB Fields ==
    id <int> | unique db id
    name <str> | Intervention name. Short, identifiable name. Experiment code
        will use this name to react accordingly.
    description <str> | Description of this intervention and what is supposed
        to occur when this is called. Meant to be read by a human, not parsed
        by code.

    == Magic Django Attributes ==
    intervention_set | Creates a query object that links out to all Intervention
        objects of this InterventionType. Create a list of objects by calling
        `InterventionType.intervention_set.all()`.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=2048)
    description = models.TextField(max_length=2048, blank=True, default="")

    def __str__(self):
        return "ID:%d-Name:%s" % (self.id, self.name)


class ExperimentStatusUpdate(models.Model):
    """
    Identifies a event that the microscope/experiment logged to the database.
    This is usually done with the experiment.YlmExperiment.broadcast method.

    == DB Fields ==
    id <int> | Database id/primary_key
    experiment | Link to a ExperimentConfig object.
    status <str> | Word describing ['Initializing', 'DELAYED', 'OK', 'QUIT']
        the status of the experiment. These can be monitored by researcher or
        used to identify if an intervention is required.
    timestamp <DateTimeField> | Timestamp when status was logged with server.
    message <str> | Message that may contain more information about the status.
    last_file_written <str> | The name of the last image that was taken prior
        to logging the status.
    """

    id = models.AutoField(primary_key=True)
    experiment = models.ForeignKey(
        "ExperimentConfig", on_delete=models.CASCADE
    )
    status = models.CharField(max_length=2048)
    timestamp = models.DateTimeField()
    message = models.CharField(max_length=2048)
    last_file_written = models.CharField(max_length=2048)

    def __str__(self):
        try:
            return "%s_update%d" % (self.experiment.name, self.id)
        except AttributeError:
            return "ExperimentStatusUpdate<%d>" % self.id


class Intervention(models.Model):
    """
    Identifies a requested intervention event. experiment.YlmExperiment
    will monitor this table of new events that relate to its experiment. If
    the Intervention is of InterventionType that the experiment is capable of
    handling, the experiment will attempt to act on these interventionsself.

    See documentation for InterventionType for currently implemented types.

    == DB Fields ==
    id <int> | Database id/primary_key
    experiment | Link to ExperimentConfig object.
    update_type | Link to InterventionType object.
    data <str> | JSON string that includes any additional data that the
        YlmExperiment may need to act on this Intervention. See documentation
        for InterventionType for addtional information.
    """

    id = models.AutoField(primary_key=True)
    experiment = models.ForeignKey(
        "ExperimentConfig", on_delete=models.CASCADE
    )
    update_type = models.ForeignKey(
        InterventionType, null=True, default=True, on_delete=models.SET_NULL
    )
    data = models.TextField()

    def __str__(self):
        try:
            return "%s_intervention%d" % (self.experiment.name, self.id)
        except:
            return "Intervention<%d>" % self.id


class Scope(models.Model):
    """
    Describes a microscope configuration. One entry should exist for each
    lifespan machine instrument. The information in this table should be
    sufficient to describe all configuration variable for each instrument.

    == DB Fields ==
    id <int> | DB id/primary_key
    name <str> | Name of each instrument. These should match the instrument's
        computer name and is used by each instrument to identify itself in the
        database.
    com_ports_asi <str> | COM port that the ASI MS2000 is connected to. (`COM3`)
    idp_num_buffers <int> | Number of buffers image_data_pipeline will use.
        This is affected by how much memory is available on each instrument. See
        documentation for image_data_pipeline.py for more infomration.
    idp_buffer_shape <str> | `,` list of integers that descripe the shape of
        each image_data_pipeline buffer. This affects the final shape of the
        saved tif (z, y, x).
    idp_camera_child_process <str> | Name of the camera_child_process that
        image_data_pipeline will run. pco_camera_child_process and
        dummy_camera_child_process are the only values we currently support.
    idp_exposure_time_microsecond <float> | microscope seconds that the camera
        will expose for. We try to set a single exposure for the entire
        experiment and modulate intensity by varying light_on_time and/or light
        intensity. exposure_time - camera rolling time must be > than
        light_on_time for any planned image.
    idp_display_flip_lr <bool> | True | False is the image should be flipped
        before diplaying to screen. Does not affect the data that lands on disk.
    ao_card_name <str> | Name of the analog out card attached to this
        instrument. Provided to ni.AnalogOut. See ni.py for addtional
        documentation.
    ao_card_type <str> | Type of the analog out card attached to this
        instrument. Provided to ni.AnalogOut. See ni.py for addtional
        documentation.
    ao_card_rate <float> | Rate of the analog out card attached to this
        instrument. Provided to ni.AnalogOut. See ni.py for addtional
        documentation.
    do_card_name <str> | Name of the digital out card attached to this
        instrument. Provided to ni.AnalogOut. See ni.py for addtional
        documentation.
    do_card_type <str> | Type of the digital out card attached to this
        instrument. Provided to ni.AnalogOut. See ni.py for addtional
        documentation.
    do_card_rate <float> | Rate of the analog out card attached to this
        instrument. Provided to ni.AnalogOut. See ni.py for addtional
        documentation.
    do_card_clock_name <str>| Name of the digital out cards clock. Provided to
        ni.AnalogOut. See ni.py for addtional documentation.
    tl_ttl <str> | Describes the channel used trigger the transmitted light.
        "['do'|'ao'],[0-9+]".
    camera_ttl <str> | Describes the channel used trigger the camera.
        "['do'|'ao'],[0-9+]".
    verbose <bool> | Should the scope object print a lot of stuff to the
        terminal?
    pixel_size <float> | The size each pixel in microns (in the image)
    mag <int> | Total magnification of the system.
    local_storage_path <str> | The directory that the microscope will first
        save images to. For speed, this should be a physical drive attached to
        the instrument.
    network_storage_mount_point <str> | The drive letter / path  where the
        yeast_lifespan_machine-raw-rw share is mounted.
    log_path <str> | Where the logs should be stored. This should be a physical
        drive on the instrument to be robust against network outages.
    camera_rotation <int>  | Degrees that the camera is rotated.
    ip_address <str> | IP address of the insturment on the calico network.
    additional_configuration <str> | JSON formatted string to contain additional
        configuration parameters. If the same information is stored in this
        field for multiples scopes, we should consider moving it to its
        dedicated field.
    webhook_url <str> | URL for scope to post to yeast_lifespan_machine events
        google chat group.

    == Magic Django Attributes ==
    imagingchannel_set | returns a query object that relates to all
        ImagingChannels linked to this scope object.

    experimentconfig_set | returns a query object that relates to all
        ExperimentConfig objects linke to this scope.

    microfluidicscontrollerconfig | returns a MicrofluidicsControllerConfig if
        one is associated with this scope through a OneToOne field. Raises
        AttributeError is one does not existself.

    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=128, default="~", unique=True)
    com_ports_asi = models.CharField(max_length=2048, blank=True, default="")
    idp_num_buffers = models.IntegerField()
    idp_buffer_shape = models.CharField(
        validators=[validators.validate_comma_separated_integer_list],
        max_length=2048,
    )
    idp_camera_child_process = models.CharField(max_length=2048)
    idp_exposure_time_microsecond = models.FloatField()
    idp_display_flip_lr = models.BooleanField()
    ao_card_name = models.CharField(max_length=2048, default="", blank=True)
    ao_card_type = models.CharField(max_length=2048, default="", blank=True)
    ao_card_rate = models.FloatField(default=0, blank=True)
    do_card_name = models.CharField(max_length=2048, default="", blank=True)
    do_card_type = models.CharField(max_length=2048, default="", blank=True)
    do_card_rate = models.FloatField(default=0, blank=True)
    do_card_clock_name = models.CharField(
        max_length=2048, default="", blank=True
    )
    tl_ttl = models.CharField(max_length=2048, default="", blank=True)
    camera_ttl = models.CharField(max_length=2048, default="", blank=True)
    verbose = models.BooleanField()
    pixel_size = models.FloatField(default=0.16125, blank=True)
    mag = models.IntegerField(default=40, blank=True)
    local_storage_path = models.CharField(max_length=1024, default="")
    network_storage_mount_point = models.CharField(
        max_length=1024, default="Z:"
    )
    log_path = models.CharField(max_length=1024, default="D:")
    camera_rotation = models.IntegerField(default=0, blank=True)
    ip_address = models.CharField(max_length=32, blank=True, default="")
    additional_configuration = models.TextField(
        max_length=2048, blank=True, default=""
    )
    webhook_url = models.CharField(max_length=255, default="", blank=True)

    def __str__(self):
        return self.name


class ImagingChannelType(models.Model):
    """
    Defines a type of ImagingChannel. e.g. BrightField, fluor(488, 535).

    == DB Fields ==
    id <int> | database id (autogenerated)
    name <str> | human readable name e.g. GFP, BF, etc
    type <str> | 'BrightField', 'Fluorescent', etc. Try to minimize the number
        of different values we use here. <TODO? Represent these in yet another
        table?>
    excitation_wavelength <int> | Wavelength of excitiation light for
        fluorescent a fluorescent channel. Leave null if this does not apply.
    emission_wavelength <int> | | Wavelength of emmission filter.

    == Magic Django Fields ==
    fluorescentmarker_set | Returns a query to all FluorescentMarker objets
        that can be imaged with the type of imaging.
    imagingchannel_set | Returns  a query object to ImagingChannel objects
        that are of this type. This can be used to identify all scopes that
        are capable to taking this type of image.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=128, default="~", unique=True)
    type = models.CharField(max_length=128, default="~", blank=True, null=True)
    excitation_wavelength = models.IntegerField(blank=True, null=True)
    emission_wavelength = models.IntegerField(blank=True, null=True)

    def __str__(self):
        return self.name


class ImagingChannel(models.Model):
    """
    Defines an imaging channel that has been configured on a particular
    microscope.

    == DB Fields ==
    id <int> | db entry id (auto generated)
    name <str> | human readable name e.g. GFP, BF, etc
    scope <int> | ForeignKey to associate this with scope
    description <str> | Natural language describing what this is for
    type <ForeignKey> | Link to ImagingChannelType table. Used to group multiple
        types of related ImagingChannels across scopes.
    settings <str> | JSON string with settings to apply to microscope
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=128, default="~")
    scope = models.ForeignKey(Scope, on_delete=models.CASCADE)
    description = models.TextField(max_length=4096, default="")
    type = models.ForeignKey(
        ImagingChannelType, on_delete=models.SET_NULL, blank=True, null=True
    )
    settings = models.TextField(max_length=4096, default="")

    class Meta:
        """ Only one channel of a given name should exist on each scope."""

        unique_together = ("scope", "name")

    def __str__(self):
        if self.scope is not None:
            scope_name = self.scope.name
        else:
            scope_name = "<Unknown>"
        return "%s:%s" % (scope_name, self.name)


class MicrofluidicsControllerConfig(models.Model):
    """Identfies a particular configuration of a microfluidics controller.

    == DB Fields ==
    id | uniques db id
    type <str> | `calico` or `elveflow` for the two types of controllers we use
    valve_controller_port <str> | com port of katara box or elveflow box name
    valve_names <str> | json string w/ {'ValveName'<str>: valve_id<int>}
    valve_named_states <str> | json string w/
        {'NameState'<str>:{'ValveName'<str>: "OPEN"|"CLOSED", ...}}
    regulator_named_states <str> | json string pressures of regulators in PSI.
        values do not update currently set pressures: 
        {'NameState'<str>:[0.0 <float|null>, null<float|null}
    regulator_port <str> | ni card name of regulator controller
    regulator_max_psi <float> | max psi of regulator
    regulator_n_channels <int> | number of channels on regulator
    additional_configuration <str> | JSON formatted string to contain additional
        configuration parameters. If the same information is stored in this
        field for multiples scopes, we should consider moving it to its
        dedicated field.
    """

    id = models.AutoField(primary_key=True)
    scope = models.OneToOneField(
        "Scope", on_delete=models.CASCADE, unique=True
    )
    type = models.CharField(max_length=128, default="calico")
    valve_controller_port = models.CharField(max_length=128, default="")
    valve_names = models.TextField(max_length=4096, default="{}", blank=True)
    valve_named_states = models.TextField(
        max_length=4096, default="{}", blank=True
    )
    regulator_named_states = models.TextField(
        max_length=4096, default="{}", blank=True
    )
    regulator_port = models.CharField(max_length=128, blank=True, default="")
    regulator_max_psi = models.FloatField(blank=True, default=30.0)
    regulator_n_channels = models.IntegerField(blank=True, default=2)
    additional_configuration = models.TextField(
        max_length=2048, blank=True, default=""
    )

    def __str__(self):
        try:
            return "%s-MicrofluidicsControllerConfig(%s)" % (
                self.scope.name,
                self.type,
            )
        except:
            return "MicrofluidicsControllerConfig<%d>" % self.id


##
## Analysis Tables, these are just simple outlines of what the tables may end up
## like. They shouldnt do much right now.
##


class ProcessedCatcher(models.Model):
    """
    This identifies a particular catcher
    == DB Fields ==
    id | uniques db id

    processed_tif <str> | name/path of processed 5D hyperstack tif
    name <str> | Name of the catcher (eg. {experiment.name}_Pos%d_x%d_y%d)
    experiment <ForeignKey> | Link to ExperimentConfig object that this catcher
        is from.
    channel <ForeignKey? | Link to ChannelLayout object that this catcher is from.

    position_number <int> | Used to reference into img_to_* arrays. Can be used
        to identify which images are there and what they are.

    processor_version <ForgeigKey> | Key to signify the version/arguments that
        were used to create this catcher. It is possible that there will be
        two processed versions of the same catcher in the database. Links to the
        `CatcherProcessingVersion` table.

    date_created <DateField> | Date that this catcher was processed.

    failed <bool> | Did this catcher/position fail? Failed catchers
        will be excluded from interactive plots.

    == Magic Django Fields ==

    jpgmontage_set | query object that relates to all JPGMontage
        objects related to this catcher.

    lifespanprediction_set | query object that relates to all LifespanPrediction
        objects related to this catcher.

    buddingevents
    death_washout_predictions

    manualannotations_set
    measurements_set
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=256)
    processed_tif = models.CharField(max_length=1024, default="", blank=True)
    processed_jpg = models.CharField(max_length=1024, default="", blank=True)
    experiment = models.ForeignKey(
        ## Allowing this to be set to null because we can find all objects
        ## were this is null and use it to delete the actual tifs.
        ExperimentConfig,
        on_delete=models.SET_NULL,
        blank=True,
        null=True,
    )
    channel = models.ForeignKey(
        ## Allowing this to be set to null for reasons stated above.
        ChannelLayout,
        on_delete=models.SET_NULL,
        blank=True,
        null=True,
    )
    position_number = models.IntegerField(null=True, blank=True)
    version = models.CharField(default="", blank=True, max_length=128)
    date_created = models.DateField(null=True, blank=True)
    failed = models.BooleanField(blank=True, default=False)
    processor_version = models.ForeignKey(
        # Allowing this to be null because there are already a lot of catchers
        # in the database that do not have this set yet. Eventually, we should
        # creat a row in this table for every experiment and associate
        # catchers with this field null to those new row, but that would be
        # difficult to do on the migration where this field is created.
        "CatcherProcessingVersion",
        on_delete=models.SET_NULL,
        blank=True,
        null=True,
    )
    processor_data = models.ForeignKey(
        "CatcherProcessingData",
        on_delete=models.SET_NULL,
        blank=True,
        null=True,
    )


    def __str__(self):
        if self.experiment is not None:
            return "{}-{}".format(self.experiment.name, self.name)
        else:
            return "{}-{}".format("UnknownExperiment", self.name)
        return self.name

    def flag_for_annotation(self, annotator=None):
        if annotator is None:
            annotator = Annotator.objects.get(name="demo_user")
        flag = FlagForAnnotation(catcher=self, annotator=annotator)
        flag.save()

    @property
    def tif(self):
        return stack_utils.to_tzcyx(
            tifffile.imread(cloud_storage.localize(self.processed_tif))
        )

    @property
    def jpg(self):
        # Imports are delayed so that the server does not need to install
        # these dependencies.
        from yeast_lifespan_machine.utils import hyperstack_compression
        return hyperstack_compression.load_tiled_jpg_as_hyperstack(
            cloud_storage.localize(self.processed_jpg)
        )

    def load(self, tif=True, credentials=None):
        """ Load an image stack for this catcher.

        The file is fetched through :func:`cloud_storage.localize`, which
        transparently handles local, gs://, and legacy sci-backups paths
        (downloading and caching from the cloud as needed).

        args:
            -tif <bool> | If True, load the tif file. If False, load the jpg.
            -credentials <str> | Optional path to a service-account JSON used to
                authenticate cloud downloads.
        """
        # Imports are delayed so that the server does not need to install
        # these dependencies.
        from yeast_lifespan_machine.utils import hyperstack_compression
        path = self.processed_tif if tif else self.processed_jpg
        local = cloud_storage.localize(path, credentials=credentials)
        if tif:
            return stack_utils.to_tzcyx(tifffile.imread(local))
        return hyperstack_compression.load_tiled_jpg_as_hyperstack(local)

    def display(self, html_method='to_html5_video', verbose=True, credentials=None):
        ''' Display animation in a jupyter notebook.
            html methods: 'to_html5_video' | 'to_jshtml'
        '''
        # Imports are delayed so that the server does not need to install
        # these dependencies.
        from yeast_lifespan_machine.utils import stack_utils
        from yeast_lifespan_machine.utils import jupyter_utils
        if verbose: print('Loading images...', end='')
        stack = self.load(tif=False, credentials=credentials)
        if verbose: print('Done!')
        stack = stack_utils.montage_stack(stack)
        if verbose: print('Creating animation...', end='')
        anim = jupyter_utils.display_animation(stack, html_method=html_method)
        if verbose: print('Done!')
        return anim

    def get_imaged_frames(self):
        """ Get an array of booleans of which images were collected for this
        catcher. 
        """
        try:
            limit_t =  json.loads(self.processor_data.version.arguments).get('limit_t', None)
        except:
            limit_t = None
        return self.experiment.get_img_to_bool()[self.position_number, :, :, slice(None, limit_t)]


    def get_imaged_indices(self, ch_idx=None):
        """ Get the indices that were images for this catchers. 
        
        args:
            -ch_idx <int>|<slice> Index of imaging channels to consider. Consult
                ProcessedCatcher.experiment.get_img_names() for information about which 
                channel was which. 

                If ch_idx is an integer this will be a 1d array of the timepoints that
                were imaged for this channel. Result array be used to index in catcher stack:
                        catcher.tif[catcher.get_imaged_indices(ch_idx=1)] 

                If ch_idx is a <slice>/<list>, this will return a Nx2 array of all the c_idx, t_idx
                that were imaged, subsetted on the channels specified. These indices will match
                the channel index for the entire experiment, not just your subset.

        Note: the current version of this does not tolerate if z-planes were imaged
        differently at each timepoint and will raise an AssertionError. 
        """
        if ch_idx is None:
            ch_idx = slice(None)
        a = self.get_imaged_frames()
        assert np.allclose(a.max(axis=0), a.min(axis=0)), 'Z-planes were imaged differently!'
        if isinstance(ch_idx, int):
            a = a.max(axis=0)[ch_idx]
            return np.where(a)[0]
        ch_idx = np.asarray([c[0] for c in self.experiment.get_img_names()])[ch_idx]
        a = a.max(axis=0)
        a = np.where(a)
        a = np.asarray(list(zip(*a)))
        return a[np.in1d(a[:, 0], ch_idx)]

class JPGMontage(models.Model):
    """
    Identifies a jpg image that is a montage of a single channel and z plane of
    a particular ProcessedCatcher. These montages have proven useful in
    Jun's computer vision pipelines as they are much smaller and faster to load.

    id | uniques db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    path <str> | Path of where this file is
    img_type <ForeignKey> | Link to ImagingChannel object
    z_plane <int> | Can be used to index into ExperimentConfig.img_to_* arrays.
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(
        ProcessedCatcher, on_delete=models.SET_NULL, null=True, blank=True
    )
    path = models.CharField(max_length=1024, default="", blank=True)
    img_type = models.ForeignKey(
        ImagingChannel, blank=True, null=True, on_delete=models.SET_NULL
    )
    z_plane = models.IntegerField(blank=True, null=True)

    def __str__(self):
        if self.catcher is not None:
            return self.catcher.name
        else:
            return self.path


class LifespanPrediction(models.Model):
    """
    Identifies a particular output from Jun's lifespan prediction pipeline.

    id <int> | unique db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    image_used <ForeignKey> | Link to JPGMontage used
    age_at_frame <str> | JSON string that is a dictionary mapping frame_name to
        age. This is similar to the information that used to be found in the
        hdf5 bud_cnt file.

    Other fields should represent some of the columns found in results.csv

    e.g:
    frame_start
    frame_stop
    bud_cnt
    score
    event_type | d/w
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    image_used = models.ForeignKey(
        JPGMontage, on_delete=models.SET_NULL, null=True, blank=True
    )
    frame_start = models.IntegerField(null=True, blank=True)
    frame_stop = models.IntegerField(null=True, blank=True)
    bud_cnt = models.IntegerField(null=True, blank=True)
    score = models.FloatField(null=True, blank=True)
    event_type = models.CharField(max_length=8, default="", blank=True)
    age_at_frame = models.TextField(max_length=4096, default="")
    cv_model_used = models.ForeignKey(
        "ComputerVisionModel", on_delete=models.SET_NULL, null=True, blank=True
    )
    z = models.IntegerField(default=0)
    c = models.IntegerField(default=0)
    ## TODO add other fields after talking with Jun


class Segmentation(models.Model):
    """ Links a catcher to a segmentation filter
    id <int>
    catcher <ForeignKey>
    cv_model_used <ForeignKey>
    path <str> | path to tif file where the data can be loaded from. This file
        will contain a 5D tiff that can be used as a mask.
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    cv_model_used = models.ForeignKey(
        "ComputerVisionModel", on_delete=models.SET_NULL, null=True, blank=True
    )
    path = models.CharField(max_length=1024, default="")

    @staticmethod
    def load_array_from_file(file_name):
        tif = tifffile.TiffFile(file_name)
        if tif.imagej_metadata:
            tif.imagej_metadata.pop('channels', None)
        a = tif.asarray()
        a = stack_utils.to_tzcyx(a)
        return a

    @property
    def mask(self):
        return Segmentation.load_array_from_file(
            cloud_storage.localize(self.path)
        )

    @property
    def name(self):
        return f"{self.catcher.id}.seg{self.id}"

    def load(self, credentials=None):
        """ Load this segmentation mask.

        The file is fetched through :func:`cloud_storage.localize`, which
        transparently handles local, gs://, and legacy sci-backups paths
        (downloading and caching from the cloud as needed).
        """
        return Segmentation.load_array_from_file(
            cloud_storage.localize(self.path, credentials=credentials)
        )

class ComputerVisionModel(models.Model):
    """ Represents a model used to analyze lifespan dataself.

    id <int> | unique db id
    name <str> | Name of the model used
    version <float> | version of CV model eg. 1.1 or actual name
    code_location <json str> | JSON string with a dictionary with these keys:
        env -- path to the python bin setup to run this version of torch
        lib -- path to the folder that contains the model/scripts folders
        script -- relative path (from lib) of the script that makes predictions.
    weights <json str> | JSON string with a dictionary with these keys.
        -model --  relative path (from lib) of the model definition file.
        -weights -- full path to the weights (.pth file) to use.
        (NOTE: This can be a nested dictionary where the key is the model name
        and the values are  a dictionary containing these keys)
    date <DateField> | Date this model/version was created.
    description <str> | Natural language description of intended purpose of this
        analysis.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(default="", max_length=128, blank=True)
    version = models.FloatField(default="0.0", blank=True, max_length=32)
    code_location = models.CharField(default="", max_length=256, blank=True)
    weights = models.TextField(default="", max_length=2048)
    date = models.DateField(auto_now=False, auto_now_add=False)
    description = models.TextField(default="", max_length=2048)

    class Meta:
        """ Only one version of a given model should exist"""
        unique_together = ("name", "version")

    def __str__(self):
        return "%s_v%.2f" % (self.name, self.version)


class CatcherProcessingVersion(models.Model):
    """ Represents how ProcessedCatchers were created.
    id <int> | unique db id
    experiment <foreign key> | Experiment that this is processing
    description <str> | short Natural language description of how these images
        were processed.
    arguments <str> | JSON formmateted string of the options that were used
        to process these catchers.
    """

    id = models.AutoField(primary_key=True)
    experiment = models.ForeignKey(ExperimentConfig, on_delete=models.CASCADE)
    description = models.CharField(default="DEFAULTS", max_length=256)
    arguments = models.CharField(max_length=2048, default="")

    class Meta:
        """ arguments, description are unique within an experiment  """

        unique_together = (
            ("experiment", "description"),
        )

    def __str__(self):
        return f"{self.experiment.name}-v{self.id}: {self.description}"


class CatcherProcessingData(models.Model):
    """ Represents the data generated when processing a position.

    id <int> | unique db id
    version <foreign key> | Experiment that this is processing
    data <str> | JSON string with data from processing.
    """

    id = models.AutoField(primary_key=True)
    version = models.ForeignKey(
        CatcherProcessingVersion, on_delete=models.CASCADE
    )
    position = models.IntegerField()
    data = models.CharField(max_length=16092, default="")

    class Meta:
        """ positions are unique within a version"""

        unique_together = ("version", "position")

    def __str__(self):
        return f"{self.version}: {self.position}"


class BuddingEventPrediction(models.Model):
    """
    Meant to represent the information in bud_cnt.hdf5
    id <int> | unique db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    image_used <ForeignKey> | Link to JPGMontage used
    bud_cnt <str> | JSON string that can be parsed into a list of age at any given frame?
    predicted_by <ForeignKey> | Link to CV model used to make prediction.
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    image_used = models.ForeignKey(JPGMontage, on_delete=models.CASCADE)
    bud_cnt = models.TextField(max_length=8192, default="", blank=True)
    score = models.FloatField(default=0.0)
    count_qc = models.FloatField(default=0.0)
    predicted_by = models.ForeignKey(
        "ComputerVisionModel", on_delete=models.SET_NULL, null=True, blank=True
    )


class DeathWashoutPredictions(models.Model):
    """
    Meant to represent the information in dw_event.pickle
    id <int> | unique db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    image_used <ForeignKey> | Link to JPGMontage used
    x_peaks <str> | JSON string of ints that refer to frames where deaths
        were predicted.
    w_peaks <str> | JSON string of ints that refer to frames where washouts
        were predicted.
    raw_file <str> | Path to pickle file (python3) with serialized dictionary
        containing raw values for each frame.
    predicted_by <ForeignKey> | Link to CV model used to make prediction.
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    image_used = models.ForeignKey(JPGMontage, on_delete=models.CASCADE)
    x_peaks = models.TextField(max_length=1024, default="", blank=True)
    w_peaks = models.TextField(max_length=1024, default="", blank=True)
    raw_file = models.TextField(max_length=1024, default="", blank=True)
    predicted_by = models.ForeignKey(
        "ComputerVisionModel", on_delete=models.SET_NULL, null=True, blank=True
    )


class ManualAnnotationType(models.Model):
    """
    Identifies and describes a type of manual annotation recorded.
    == DB Fields ==
    id <int> | unique db id
    name <str> | AnnotationType name. Short, identifiable name.
    description <str> | Description of the annotation that was recorded. And how
        to use it.

    == Magic Django Attributes ==
    manualannotation_set | Creates a query object that links out to all
        ManualAnnotation objects of this type.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=256)
    description = models.TextField(max_length=1024)


class ManualAnnotation(models.Model):
    """
    Identifies manual annotation made for a particular catcher
    == DB Fields ==
    id <int> | unique db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    type <ForeignKey> | Link to ManualAnnotationType
    data <str> | JSON string containing data for this annotation.
    confidence_scores <str> | JSON string containing score for how confident
        the scorer was in the annotation at each frame (1->9). If 0, scores are
        assumed to start at 9 and/or to have not have changed from previous
        frame.
    time_take <str> | JSON string containing time (seconds) user spent
        annotating each frame.
    frame_counts <str> | JSON string containing the number of the times the
        user flipped to each frame of the movie. It was suggested that we may
        be able to use this as a proxy for how difficult a certain part of the
        movie was to annotate.
    annotator <ForeignKey> | Link to Annotator that made this annotation.
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    type = models.ForeignKey(ManualAnnotationType, on_delete=models.CASCADE)
    data = models.TextField(max_length=8192)
    confidence_scores = models.TextField(max_length=8192, default="")
    time_taken = models.TextField(max_length=8192, default="")
    frame_counts = models.TextField(max_length=8192, default="")
    date = models.DateField(auto_now=False, auto_now_add=False)
    annotator = models.ForeignKey(
        "Annotator", blank=True, null=True, on_delete=models.SET_NULL
    )
    note = models.ForeignKey(
        "AnnotationNote", blank=True, null=True, on_delete=models.SET_NULL
    )


class AnnotationNote(models.Model):
    """
    Identifies a category to place an annotation. These are intened as broad
        classifications of events notice during annotations.
    == DB Fields ==
    id <int> | unique db id
    name <str> | ManualSegmentationType name. Short, identifiable name.
    description <str> | Description of the annotation that was recorded. And how
        to use it.
    == Magic Django Attributes ==
    manualannotation_set | Creates a query object that links out to all
        ManualAnnoation objects of this type.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=256)
    description = models.TextField(max_length=1024)


class ManualSegmentationType(models.Model):
    """
    Identifies and describes a type of manual segmentation recorded.
    == DB Fields ==
    id <int> | unique db id
    name <str> | ManualSegmentationType name. Short, identifiable name.
    description <str> | Description of the annotation that was recorded. And how
        to use it.

    == Magic Django Attributes ==
    manualsegmentation_set | Creates a query object that links out to all
        ManualSegmentation objects of this type.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=256)
    description = models.TextField(max_length=1024)


class ManualSegmentation(models.Model):
    """
    Identifies and describes a type of manual segmentation recorded.
    == DB Fields ==
    id <int> | unique db id
    slice <int> |
    channel <int> |
    frame <int> |
    data <str> | Typically a npz compressed byte string, but see the
        linked ManualSegmentationType's description field on how to read this
        data. This link is in the "type" attribute.
    manualannotation <ForeignKey> | Link to ManualAnnotation object that this
        segmentation was created during.
    type <ForeignKey> | Link to the ManualSegmentationType object that
        describes how to use this annotation.

    """

    id = models.AutoField(primary_key=True)
    slice = models.IntegerField()
    channel = models.IntegerField()
    frame = models.IntegerField()
    data = models.TextField(max_length=8192)
    manualannotation = models.ForeignKey(
        ManualAnnotation, on_delete=models.CASCADE
    )
    type = models.ForeignKey(
        ManualSegmentationType,
        blank=True,
        null=True,
        on_delete=models.SET_NULL,
    )


class Annotator(models.Model):
    """
    Identifies an individual that has been trained to annotate lifespans.
    == DB Fields ==
    id <int> | unique db
    name <str> | Name of person annotating. Please use your calico username (
        email address)
    trusted <bool> | Should we trust this person's annotations?
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=255, unique=True, default="")
    trusted = models.BooleanField(default=False)

    def __str__(self):
        return "%s" % self.name


class MeasurementType(models.Model):
    """
    Identifies and describes a type of manual annotation recorded.
    == DB Fields ==
    id <int> | unique db id
    name <str> | Short, identifiable name.
    description <str> | Description of the measurement that was made. And how
        to use it.

    == Magic Django Attributes ==
    measurement_set | Creates a query object that links out to all
        ManualAnnotation objects of this type.
    """

    id = models.AutoField(primary_key=True)
    name = models.CharField(max_length=256)
    description = models.TextField(max_length=1024)


class Measurement(models.Model):
    """
    Identifies manual annotation made for a particular catcher
    == DB Fields ==
    id <int> | unique db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    type <ForeignKey> | Link to MeasurementType
    data <str> | JSON string containing data for this measurement.
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    type = models.ForeignKey(MeasurementType, on_delete=models.CASCADE)
    data = models.TextField(max_length=8192, null=True, blank=True)


class FlagForAnnotation(models.Model):
    """
    Identifies a flag for an ProcessedCatcher object to be annotated by a
    specific annotator.

    == DB Fields ==
    id <id> | unique db id
    catcher <ForeignKey> | Link to ProcessedCatcher object
    annotator <ForeignKey> | Link to Annotator object
    """

    id = models.AutoField(primary_key=True)
    catcher = models.ForeignKey(ProcessedCatcher, on_delete=models.CASCADE)
    annotator = models.ForeignKey(Annotator, on_delete=models.CASCADE)


class ModeOfDeathPrediction(models.Model):
    """
    Identfies a prediction made for the mode of death.

    == DB Fields ==
    id <id> | unique db id
    lifespanprediction <ForeignKey> | Link to LifespanPrediction object
    cv_model_used <ForeignKey> | Link to ComputerVisionModel object
    mode2_probability <float> | Probability of being a mode "2" -- elongated death.
    predicted_class <str> | Code specifying the category of death modes.
                            An explation of each code and it's feature should
                            be described in the `cv_model_used`'s database
                            entry.
    """

    id = models.AutoField(primary_key=True)
    lifespanprediction = models.ForeignKey(
        "LifespanPrediction", on_delete=models.CASCADE
    )
    cv_model_used = models.ForeignKey(
        "ComputerVisionModel", on_delete=models.SET_NULL, null=True, blank=True
    )
    mode2_probability = models.FloatField(blank=True, null=True)
    predicted_class = models.CharField(max_length=8)


if __name__ == "__main__":
    import django
    import sys, os

    current_dir = os.path.dirname(os.path.realpath(__file__))
    django_path = os.path.join(current_dir, os.pardir)
    sys.path.append(django_path)

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ylm.settings")
    django.setup()
