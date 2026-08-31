import json
import random
import re
import warnings

import django
from django import db
from django.db.models import F, Count, Q
from django.db.transaction import atomic

from django.utils.timezone import datetime #important if using timezones
import numpy as np
import pandas as pd

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.analysis import media_utils

class DatabaseConnection:
    def __init__(self):
        pass

    def get_experiment_labels(self,
                              limit=None,
                              order_by=None,
                              ):
        '''
        Get list of experiment names and processor versions in the database.

        args:
            limit <int> | The maximum number of experiments to return
            ordered_by <tuple> | A tuple of attributes to sort on using
                                 Django syntax.
        '''

        if order_by is None:
            order_by=('-id', '-catcherprocessingversion__id')
        elif not isinstance(order_by, tuple):
            tuple(order_by)

        q = ylm.db.models.ExperimentConfig.objects.filter(
            processed=True
        )

        ex_list = list(q.order_by(*order_by).values_list(
            'name', 'catcherprocessingversion__id'))[:limit]

        return [' '.join((x[0],str(x[1]))) for x in ex_list]

    def get_catcher_ids(self, filters=None, excludes=None):
        filters = {} if filters is None else filters
        excludes = {} if excludes is None else excludes
        catcher_ids = ylm.db.models.ProcessedCatcher.objects.filter(**filters)
        for k, v in excludes.items():
            catcher_ids = catcher_ids.exclude(**{k:v})
        catcher_ids = catcher_ids.distinct()
        catcher_ids = catcher_ids.order_by('?')
        return list(catcher_ids.values_list('id', flat=True))

    def get_catcher_counts(self, filters=None, excludes=None):
        filters = {} if filters is None else filters
        excludes = {} if excludes is None else excludes
        catcher_ids = ylm.db.models.ProcessedCatcher.objects.filter(**filters)
        for k, v in excludes.items():
            catcher_ids = catcher_ids.exclude(**{k:v})
        catcher_ids = catcher_ids.distinct()
        return catcher_ids.count()

    def get_catcher_annotated_counts(
            self, annotator=None, filters=None, excludes=None):
        filters = {} if filters is None else filters
        excludes = {} if excludes is None else excludes
        catcher_ids = ylm.db.models.ProcessedCatcher.objects.filter(**filters)
        if annotator is None:
            catcher_ids = catcher_ids.filter(manualannotation__isnull=False)
        else:
            catcher_ids = catcher_ids.filter(
                manualannotation__annotator__name=annotator)
        for k, v in excludes.items():
            catcher_ids = catcher_ids.exclude(**{k:v})
        catcher_ids = catcher_ids.distinct()
        return catcher_ids.count()

    def get_segmentation_types(self):
        return [i.name for i in ylm.db.models.ManualSegmentationType.objects.all()]

    def get_categories(self):
        return [i.name for i in ylm.db.models.AnnotationNote.objects.all()]

    def get_annotation_types(self):
        return [i.name for i in ylm.db.models.ManualAnnotationType.objects.all()]

    def enter_annotation(self, annotation):
        db.close_old_connections() ## Make sure db is ready
        ## Clean of some fields
        date = getattr(annotation, 'date', None)
        date = date if date is not None else datetime.today()
        note_name = getattr(annotation, 'note', None)
        if note_name:
            note = ylm.db.models.AnnotationNote.objects.get(name=note_name)
        else:
            note = None
        ## Try to enter
        try:
            to_enter = ylm.db.models.ManualAnnotation(
                catcher=ylm.db.models.ProcessedCatcher.objects.get(
                    id=annotation.catcher_id),
                type=ylm.db.models.ManualAnnotationType.objects.get(
                    name=annotation.annotation_type),
                data=json.dumps(annotation.budding_events),
                confidence_scores=json.dumps(annotation.phenotypes),
                date=date,
                note=note,
                annotator=ylm.db.models.Annotator.objects.get(
                    name=annotation.scorer))
            if hasattr(annotation, 'rois'):
                to_enter.save()
                if annotation.rois is not None:
                    parsed_rois = self.parse_rois(annotation)
                    for roi in parsed_rois:
                        roi.manualannotation_id=to_enter.id
                    ylm.db.models.ManualSegmentation.objects.bulk_create(parsed_rois)
            else:
                to_enter.save()

        except django.db.utils.OperationalError:
            db.close_old_connections()
            raise IOError('Lost connection to database')
        return to_enter.pk

    def parse_rois(self, annotation):
        to_create = []
        rois_per_frame = annotation.rois
        segmentation_types = annotation.segmentation_types
        for t, rois in rois_per_frame.items():
            for roi, (c, z), type_index in rois:
                type_name = segmentation_types[type_index]
                type_obj = ylm.db.models.ManualSegmentationType.objects.get(
                    name=type_name)
                data_str = ylm.db.models.array_to_string(roi)
                to_create.append(
                    ylm.db.models.ManualSegmentation(
                        slice=z,
                        channel=c,
                        frame=t,
                        data=data_str,
                        type=type_obj))
        return to_create

    def enter_rois(self, data, annotation_id):
        ''' data: {label_name<str>: {indices<tuple>: contour<np.array>}}'''
        to_create = []
        assert isinstance(data, dict)
        for label, roi_dict in data.items():
            assert isinstance(label, str), type(label)
            assert isinstance(roi_dict, dict), type(roi_dict)
            for index, contour in roi_dict.items():
                assert isinstance(index, tuple), type(index)
                assert isinstance(contour, np.ndarray), type(contour)
                t, z, c, y, x =  index
                to_create.append(
                    ylm.db.models.ManualSegmentation(
                        slice=z, channel=c, frame=t,
                        data=ylm.db.models.array_to_string(contour),
                        type=ylm.db.models.ManualSegmentationType.objects.get(
                            name=label
                            ),
                        manualannotation_id=annotation_id,
                        )
                    )
        return ylm.db.models.ManualSegmentation.objects.bulk_create(to_create)

    def get_experiment_conditions(self, experiment_name):
        media_info = media_utils.parse_media_for_experiment(experiment_name)
        return pd.DataFrame(
            list(
                ylm.db.models.ChannelLayout.objects.filter(
                    device_layout__experiment__name=experiment_name
                ).annotate(
                    strain_name=F('strain__name'),
                    genotype=F('strain__genotype_string')
                )
                .values('channel_number', 'strain_name', 'genotype')
            )
        ).rename(
            columns={'strain_name': 'strain'}
        ).merge(
            media_info.reset_index(),
            on='channel_number'
        )

    def get_allowed_scorers(self):
        names = {scorer.name for scorer in ylm.db.models.Annotator.objects.all()}
        return list(names)

    def get_highest_annotator(self, annotation_type):
        ''' given an annotation type, return who has done the most and their
            current count.
            Args:
                annotation_type<str>: name of the annotation type.
            Returns: (name<str>, count<int>)
            '''
        a = ylm.db.models.Annotator.objects.annotate(
                number_of_annotations=Count(
                    'manualannotation',
                    filter=Q(manualannotation__type__name=annotation_type)
                    )
                ).order_by('-number_of_annotations').first()
        return a.name, a.number_of_annotations

    def get_alltime_count(self, name, annotation_type):
        return ylm.db.models.ManualAnnotation.objects.filter(
            annotator__name=name,
            type__name=annotation_type).count()

    def get_annotated_count_of_set(self, catcher_id_set, name=None):
        catchers = ylm.db.models.ProcessedCatcher.objects.filter(
            id__in=catcher_id_set)
        if name is not None:
            catchers = catchers.filter(manualannotation__annotator__name=name)
        else:
            catchers = catchers.filter(manualannotation__isnull=False)
        catchers = catchers.distinct()
        return catchers.count()

