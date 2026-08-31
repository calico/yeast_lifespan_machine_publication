import datetime
import sys

import json

from django.db.models import F
import numpy as np
import pandas as pd

import logging

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.analysis import media_utils

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    'channel',
    'strain',
    'Genotype',
    'media_recipe_name',
    'media_date_made',
    'media_creators_initials',
    'media_measured_pH',
    ]

def enter_switch_experiment(table, experiment_name, overwrite_genotypes=False):
    '''Quick entry for experiment with media switches.

    Required an experiment to already be created.

    Enters media ports a, b, and c for each channel based on the columns in the table.
        Must have these columns for each media port that was used:
            media_{a, b, c}_recipe_name,
            media_{a, b, c}_date_made,
            media_{a, b, c}_creators_initials,
            media_{a, b, c}_measured_pH
        One media port must be provided per channel at minimum.

    Also enters culture information if provided.
        We assume cells were grown in media A prior to loading, if loaded_od is
        provided and the media for the culture (media_culture_*) is not specified.

    Required columns in table:
        -channel
        -strain
        -Genotype

        -media_{a, b, c}_recipe_name
        -media_{a, b, c}_date_made
        -media_{a, b, c}_creators_initials
        -media_{a, b, c}_measured_pH

        -switch_time_hours

    Optional columns in table:
        -loaded_od
        -pregrowth_format
        -media_culture_recipe_name
        -media_culture_date_made
        -media_culture_creators_initials
        -media_culture_measured_pH

    Kwargs:
        -overwrite_genotypes: Will overwrite existing genotype_string field
            in the database if the strain had previously been entered.

    All other columns will be ignored.

    Returns:
        list[str]: Warning messages (e.g. newly created recipes).
    '''
    warnings = []
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    table = table.reset_index() #sometime channel column is index

    # The deltas below are not equivalent! Keep both!
    table = table.assign(
            Genotype=table.Genotype.str.replace("∆|Δ", "d",regex=True))

    for r, row in table.reset_index().iterrows():
        if row.strain is None:
            continue
        c, created = e.devicelayout.channellayout_set.get_or_create(
            channel_number=row.channel
        )
        if created:
            c.save()
        ## Media port
        mps = {}
        for port_letter in ['a','b','c']:
            try:
                recipe_name = getattr(row, f'media_{port_letter}_recipe_name', None)
            except AttributeError:
                continue
            # Skip this port if recipe_name is not provided
            if not recipe_name:
                continue
            date_made = getattr(row, f'media_{port_letter}_date_made', None)
            creators_initials = getattr(row, f'media_{port_letter}_creators_initials', None)
            measured_pH = getattr(row, f'media_{port_letter}_measured_pH', None)

            # Validate required fields for this media port
            if not date_made or not creators_initials:
                raise ValueError(
                    f"Channel {row.channel}, media port {port_letter.upper()}: "
                    f"date_made and creators_initials are required when recipe is provided"
                )

            mp, created = ylm.db.models.MediaPort.objects.get_or_create(
                port_letter=port_letter,
                channel_layout=c
            )
            if created:
                mp.save()
            mps[port_letter]= mp

            ## Media recipe — auto-create if it doesn't exist
            recipe, recipe_created = ylm.db.models.Recipe.objects.get_or_create(
                name=recipe_name
            )
            if recipe_created:
                msg = f"Created new recipe: '{recipe_name}'"
                logger.warning(msg)
                if msg not in warnings:
                    warnings.append(msg)
            m, created = ylm.db.models.Media.objects.get_or_create(
                recipe=recipe,
                date_made=date_made,
                creators_initials=creators_initials,
                measured_pH=measured_pH
            )
            if created:
                m.save()
            ## Assign to channel
            mp.media = m
            mp.save()
        assert len(mps) > 0, "No media ports found! Please enter at least one media port."

        ## Strain
        s, created = ylm.db.models.Strain.objects.get_or_create(
            name=row.strain,
        )
        if created:
            s.save()
        if s.genotype_string == '' or overwrite_genotypes:
            s.genotype_string = row.Genotype
            s.save()
        ## Culture
        culture = None
        if 'loaded_od' in row:
            try:
                culture_recipe_name = getattr(row, 'media_culture_recipe_name', None)
                date_made = getattr(row, 'media_culture_date_made', None)
                creators_initials = getattr(row, 'media_culture_creators_initials', None)
                measured_pH = getattr(row, 'media_culture_measured_pH', None)
            except AttributeError:
                continue
            # Only create culture media if all required fields are provided
            if culture_recipe_name and date_made and creators_initials:
                culture_recipe, culture_recipe_created = ylm.db.models.Recipe.objects.get_or_create(
                    name=culture_recipe_name
                )
                if culture_recipe_created:
                    msg = f"Created new recipe: '{culture_recipe_name}'"
                    logger.warning(msg)
                    if msg not in warnings:
                        warnings.append(msg)
                m, created = ylm.db.models.Media.objects.get_or_create(
                    recipe=culture_recipe,
                    date_made=date_made,
                    creators_initials=creators_initials,
                    measured_pH=measured_pH
                )
                if created:
                    m.save()
                culture, created = ylm.db.models.Culture.objects.get_or_create(
                    strain=s,
                    media=m,
                    od600=row.loaded_od if not pd.isnull(row.loaded_od) else None,
                    notes = json.dumps(
                        dict(
                            pregrowth_format=row.pregrowth_format,
                        )
                    )
                )
                if created:
                    culture.save()
        c.strain = s
        if culture is not None:
            c.culture = culture
        c.save()

    return warnings


def enter_experiment_table(table, experiment_name, overwrite_genotypes=False):
    '''Quick entry for experiment with only a single media port (a)

    Required an experiment to already be created.

    Required columns in table:
        -channel
        -strain
        -Genotype
        -media_recipe_name
        -media_date_made
        -media_creators_initials
        -media_measured_pH

    Optional columns in table:
        -loaded_od
        -pregrowth_format
        -culture_media_recipe_name
        -culture_media_date_made
        -culture_media_creators_initials
        -culture_media_measured_pH

    Kwargs:
        -overwrite_genotypes: Will overwrite existing genotype_string field
            in the database if the strain had previously been entered.

    All other columns will be ignored.

    Returns:
        list[str]: Warning messages (e.g. newly created recipes).
    '''
    warnings = []
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    table = table.reset_index() #sometime channel column is index
    for c in REQUIRED_COLUMNS:
        assert c in table.columns, f'Missing column in dataframe -- {c}'
    # The deltas below are not equivalent! Keep both!
    table = table.assign(
            Genotype=table.Genotype.str.replace("∆|Δ", "d",regex=True))

    for r, row in table.reset_index().iterrows():
        if row.strain is None:
            continue
        c, created = e.devicelayout.channellayout_set.get_or_create(
            channel_number=row.channel
        )
        if created:
            c.save()
        ## Media port
        mp, created = ylm.db.models.MediaPort.objects.get_or_create(
            port_letter='a',
            channel_layout=c
        )
        if created:
            mp.save()
        ## Media recipe — auto-create if it doesn't exist
        recipe, recipe_created = ylm.db.models.Recipe.objects.get_or_create(
            name=row.media_recipe_name
        )
        if recipe_created:
            msg = f"Created new recipe: '{row.media_recipe_name}'"
            logger.warning(msg)
            if msg not in warnings:
                warnings.append(msg)
        m, created = ylm.db.models.Media.objects.get_or_create(
            recipe=recipe,
            date_made=row.media_date_made,
            creators_initials=row.media_creators_initials,
            measured_pH=row.media_measured_pH
        )
        if created:
            m.save()

        ## Strain
        s, created = ylm.db.models.Strain.objects.get_or_create(
            name=row.strain,
        )
        if created:
            s.save()
        if s.genotype_string == '' or overwrite_genotypes:
            s.genotype_string = row.Genotype
            s.save()
        ## Culture
        culture = None
        if 'loaded_od' in row:
            # Check if culture-specific media columns exist
            culture_media = m  # Default to using the same media as the microfluidic channel
            try:
                culture_recipe_name = getattr(row, 'culture_media_recipe_name', None)
                culture_date_made = getattr(row, 'culture_media_date_made', None)
                culture_creators_initials = getattr(row, 'culture_media_creators_initials', None)
                culture_measured_pH = getattr(row, 'culture_media_measured_pH', None)

                # Only create culture-specific media if all required fields are provided
                if culture_recipe_name and culture_date_made and culture_creators_initials:
                    # Create separate media object for culture — auto-create recipe if needed
                    culture_recipe, culture_recipe_created = ylm.db.models.Recipe.objects.get_or_create(
                        name=culture_recipe_name
                    )
                    if culture_recipe_created:
                        msg = f"Created new recipe: '{culture_recipe_name}'"
                        logger.warning(msg)
                        if msg not in warnings:
                            warnings.append(msg)
                    culture_media, created = ylm.db.models.Media.objects.get_or_create(
                        recipe=culture_recipe,
                        date_made=culture_date_made,
                        creators_initials=culture_creators_initials,
                        measured_pH=culture_measured_pH
                    )
                    if created:
                        culture_media.save()
            except AttributeError:
                # If culture media columns don't exist, use the channel media
                pass

            culture, created = ylm.db.models.Culture.objects.get_or_create(
                strain=s,
                media=culture_media,
                od600=row.loaded_od if not pd.isnull(row.loaded_od) else None,
                notes = json.dumps(
                    dict(
                        pregrowth_format=row.pregrowth_format,
                    )
                )
            )
            if created:
                culture.save()
        ## Assign to channel
        mp.media = m
        mp.save()
        c.strain = s
        if culture is not None:
            c.culture = culture
        c.save()

    return warnings


def check_metadata(experiment_name, channels=None):
    '''
    Returns a table of the metadata currently associated with each channel
    of an experiment.
    '''
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    if channels is None:
        channels = e.devicelayout.channellayout_set.all()
    elif isinstance(channels, int):
        channels = e.devicelayout.channellayout_set.filter(
            channel_number=channels)
    elif isinstance(channels, list):
        channels = e.devicelayout.channellayout_set.filter(
            channel_number__in=channels)
    columns = ['strain', 'media', 'culture_id']
    annotion_fieds = {
        'strain_name': 'strain__name',
        'culture_media': 'culture__media__recipe__name',
        'culture_od': 'culture__od600',
        'culture_notes': 'culture__notes'}
    for k, v in annotion_fieds.items():
        channels = channels.annotate(
            **{k:F(v)})
        if k not in ['strain_name',]:
            columns.append(k)
    df = pd.DataFrame(
        list(
            channels.values(
                'channel_number', 'culture_id',
                *list(annotion_fieds.keys())
            )
        )
    )
    if df.empty:
        raise UserWarning('No metadata entered')
    df = df.set_index('channel_number')
    df = df.rename(columns={'strain_name':'strain'})
    df = df.merge(
        media_utils.parse_media_for_experiment(experiment_name),
        left_index=True,
        right_index=True)
    df = df[columns]
    return df