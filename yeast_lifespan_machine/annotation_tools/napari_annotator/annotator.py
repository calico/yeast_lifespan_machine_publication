import atexit
import argparse
import datetime
import os
import threading
import time
import json

import napari
from yeast_lifespan_machine.utils import tifffile
import numpy as np
from scipy import stats
from qtpy.QtCore import QObject, Signal, Slot, QTimer
from django.db.models import F, Func

import yeast_lifespan_machine as ylm
from . import panels
from .annotation import Annotation
from . import roi_tools
from .annotation_loader import AnnotationLoader
from .database_connection import DatabaseConnection

## TODO
## Save session state.
## Better handling/blocking until first movie is ready.
## Cleanup printing
## Tile z positions (or at least have an option to). Note this will require
##   a change to how rois are handled. <- just make optional
## Handle multi channel images as seperate layers?
## Set min/max widths for docked panels. <- waiting to add progress docked panel
## Adjust layout of labels/boxes/buttons in panels.
## Clicking load movie before setting any experiment causes hang.
## Improved colors of plot <- progress bar, background, etc.


class Annotator:
    ''' Class that represents the current settings of the annotator
    '''
    DATA_PATH = os.path.join(os.path.dirname(__file__), '.data')
    SESSION_DEFAULTS = {
            'annotator_name': os.getenv('USER'),
            'selected_annotation_type': 'LifespanAnnotation_v1',
            'selected_experiment': 'Flagged For Me',
            'annotate_not_yet_anyone': True,
            'annotate_not_yet_me': True,
            'exclude_failed_catchers': True,
            'show_predictions': True,
            'focus_stack': False,
            'jump_to_event': False,
            'montage': True,
            'excluded_channels': [],
            }

    def __init__(self,
                 annotation=None,
                 annotator_name=None,
                 experiment_name=None,
                 processor_version=None,
                 annotation_type=None,
                 data_path=DATA_PATH,
                 auto_unmount=True,
                 save_at_exit=True):

        self.data_path = data_path
        self.session_path = os.path.join(self.data_path, 'session.json')

        if not os.path.exists(self.data_path):
            os.mkdir(self.data_path)

        # This sets all attributes in SESSION_DEFAULTS
        self.load_session(self.session_path)

        self.img_t = 396 ## TODO get from correct place
        self.annotation = annotation if annotation is not None else Annotation()
        self.db = DatabaseConnection()
        self.loader = AnnotationLoader(
                data_path=self.data_path,
                close_at_exit=auto_unmount)

        self.reset_annotated_events()
        self.reset_annotated_phenotypes()

        self.available_experiments = self.get_available_experiment_labels()
        with self.loader.db_lock:
            self.available_annotation_types = self.db.get_annotation_types()
            self.allowed_annotators = self.db.get_allowed_scorers()
            self.predictions = ylm.db.models.LifespanPrediction.objects.none()

        self.default_img_percentiles = [0, 99.9]

        # Overwrite attributes if passed from command line
        if experiment_name is not None and processor_version is None:
            raise ValueError('Missing processor version.')
        if experiment_name is None and processor_version is not None:
            raise ValueError('Missing experiment name.')

        self.experiment_name = experiment_name
        self.processor_version = processor_version
        if experiment_name is not None and processor_version is not None:
            self.selected_experiment = ' '.join([experiment_name,
                                                 processor_version])

        if annotation_type is not None:
            self.selected_annotation_type = annotation_type

        if (annotator_name is not None
                and self.check_annotator_name(annotator_name)):
            self.annotator_name = annotator_name

        if save_at_exit:
            atexit.register(self.save_session, self.session_path)

    def save_session(self, path):
        save_dict = {}
        for attr in Annotator.SESSION_DEFAULTS.keys():
            save_dict[attr] = getattr(self, attr)

        with open(path, 'w') as outfile:
            json.dump(save_dict, outfile)

    def load_session(self, path):
        session_dict = {}
        if os.path.exists(path):
            try:
                with open(path, 'r') as infile:
                    session_dict = json.load(infile)
            except IOError as e:
                warn(f'{type(e).__name__}: {e}')
                return

        for attr, default in Annotator.SESSION_DEFAULTS.items():
            setattr(self, attr, session_dict.get(attr, default))

    def get_next(self):
        print('Getting next movie to annotate...', end='')
        self.annotation = self.loader.get_next(timeout=30)
        print('Done!')

    def get_available_experiment_labels(self):
        with self.loader.db_lock:
            return [None, 'Flagged For Me'] + self.db.get_experiment_labels()

    def set_selected_experiment(self, experiment_label):

        if experiment_label == 'Flagged For Me':
            self.experiment_name = 'Flagged For Me'
            self.processor_version = ''
        elif experiment_label == 'None':
            self.experiment_name = None
            self.processor_version = ''
        else:
            (self.experiment_name,
             self.processor_version) = experiment_label.split(' ')

        self.selected_experiment = experiment_label

        print(f'Selected experiment: {self.selected_experiment}')
        print(f'Experiment name: {self.experiment_name}')
        print(f'Processor version: {self.processor_version}')
        self.get_more_catcher_ids()
        # t = threading.Thread(
        #     target=self._set_selected_experiment)
        # print('Will start getting catcher ids')
        # t.start() ## We should probably pop-up a modal window during this...

    # def _set_selected_experiment(self):
    #     '''For the thread..'''
    #     self.get_more_catcher_ids()
    #     print('Finished getting catcher ids!')

    def set_selected_annotation_type(self, annotation_type):
        print(annotation_type)
        self.selected_annotation_type = annotation_type
        print(f'Selected Annotation Type: {self.selected_annotation_type}')

    def check_annotator_name(self, annotator_name):
        if annotator_name not in self.allowed_annotators:
            print(f'Annotator {annotator_name} is not in allowed annotators.')
            print(f'Please contact Nate/Adam/Liz for fix this.')
            return False

        return True

    def set_annotator_name(self, annotator_name):
        if not self.check_annotator_name(annotator_name):
            return

        self.annotator_name = annotator_name
        print(f'Annotator set to: {self.annotator_name}')
        self.get_more_catcher_ids()

    def toggle_focus_stack(self):
        self.focus_stack = True if not self.focus_stack else False
        print(f'Focus stack: {self.focus_stack}')

    def toggle_show_predictions(self):
        self.show_predictions = True if not self.show_predictions else False
        print(f'Show predictions: {self.show_predictions}')

    def toggle_jump_to_event(self):
        self.jump_to_event = True if not self.jump_to_event else False
        print(f'Jump to event: {self.jump_to_event}')

    def toggle_annotate_not_yet_anyone(self):
        self.annotate_not_yet_anyone = True if not self.annotate_not_yet_anyone else False
        print(f'Annotate not yet anyone: {self.annotate_not_yet_anyone}')
        self.get_more_catcher_ids()

    def toggle_annotate_not_yet_me(self):
        self.annotate_not_yet_me = True if not self.annotate_not_yet_me else False
        print(f'Annotate not yet me: {self.annotate_not_yet_me}')
        self.get_more_catcher_ids()

    def toggle_exclude_failed_catchers(self):
        self.exclude_failed_catchers = True if not self.exclude_failed_catchers else False
        print(f'Exclude Failed Catchers: {self.exclude_failed_catchers}')
        self.get_more_catcher_ids()

    def enter_annotation(self):
        # previous_db_id = getattr(self.annotation, 'db_id', None):
        # if previous_db_id is not None:
        #     print('Already entered this annotation')
        #     return
        self.annotation.date = datetime.datetime.today()
        self.annotation.scorer = self.annotator_name
        self.annotation.annotation_type = self.selected_annotation_type
        with self.loader.db_lock:
            self.annotation.db_id = self.db.enter_annotation(self.annotation)

    def enter_rois(self, data, annotation_id):
        with self.loader.db_lock:
            self.db.enter_rois(data, annotation_id)

    def reset_annotated_events(self):
        self.annotation.budding_events = ['' for i in range(self.img_t)]

    def reset_annotated_phenotypes(self):
        self.annotation.phenotypes = [[] for i in range(self.img_t)]

    def get_selected_experiment_metadata(self):
        with self.loader.db_lock:
            return self.db.get_experiment_conditions(self.experiment_name)

    def set_excluded_channels(self, channel_list):
        self.excluded_channels = channel_list
        print(f'Selected experiment: {self.selected_experiment}')
        print(f'Excluded channels: {self.excluded_channels}')
        self.get_more_catcher_ids()

    def get_more_catcher_ids(self):
        filters = {}
        if self.selected_experiment != 'Flagged For Me':
            filters.update(experiment__name=self.experiment_name,
                           processor_version=self.processor_version)
        else:
            filters.update(
                    flagforannotation__annotator__name=self.annotator_name)
        excludes = {
            'channel__channel_number__in': self.excluded_channels
            }
        if self.annotate_not_yet_anyone:
            filters.update(manualannotation__isnull=True)
        if self.annotate_not_yet_me:
            excludes.update(
                    manualannotation__annotator__name=self.annotator_name)
        if self.exclude_failed_catchers:
            excludes.update(failed=True)
        with self.loader.db_lock:
            self.catcher_ids = self.db.get_catcher_ids(
                filters=filters,
                excludes=excludes)
        print(f'Found {len(self.catcher_ids)} catchers to annotate')
        self.loader.restart_queue(self.catcher_ids)
        filters.pop('manualannotation__isnull', None)
        excludes.pop('manualannotation__annotator__name', None)
        with self.loader.db_lock:
            self.possible_catchers = self.db.get_catcher_counts(
                filters=filters,
                excludes=excludes)

    def get_catcher_annotated_counts(self):
        filters = {}
        if self.selected_experiment != 'Flagged For Me':
            filters.update(experiment__name=self.experiment_name,
                           processor_version=self.processor_version)
        else:
            filters.update(
                    flagforannotation__annotator__name=self.annotator_name)
        excludes = {
            'channel__channel_number__in': self.excluded_channels
            }
        with self.loader.db_lock:
            u = self.db.get_catcher_annotated_counts(
                    annotator=self.annotator_name,
                filters=filters, excludes=excludes)
            a = self.db.get_catcher_annotated_counts(annotator=None,
                filters=filters, excludes=excludes)
        return u, a

class QTrigger(QObject):
    event = Signal()
    def trigger(self):
        self.event.emit()

class AnnotatorGUI:
    def __init__(self, annotator=None):
        ''' Initialize a Annotator.
        '''
        if annotator is None:
            self.annotator = Annotator()
        else:
            self.annotator = annotator
        self.viewer = napari.Viewer()
        self.catchers_updated = QTrigger()
        self.annotation_entered = QTrigger()
        self.loaders_updated = QTrigger()
        self.catchers_updated.event.connect(self._update_catchers)
        self.annotation_entered.event.connect(self._update_after_annotation)
        self.loaders_updated.event.connect(self.pb_update_workers)
        self.annotator.loader.cleanup_tasks.append(self.loaders_updated.trigger)
        self.last_handled_limits  = [0, 255]

        self._init_viewer()
        self._setup_annotator_panels()
        self.annotator_menus = panels.AnnotatorMenus(self)
        self.img_layer.events.contrast_limits.connect(self.contrast_callback)
        self._connect_keys()


    def _init_viewer(self):
        DEFAULT_DIMS = (5, 3, 1, 256, 256)
        DEAFULT_DTYPE = np.uint8
        img = getattr(
            self.annotator.annotation,
            'img', np.zeros(DEFAULT_DIMS, DEAFULT_DTYPE))
        self.img_layer = self.viewer.add_image(
            img, name='lifespan_movie', rgb=False)
        self.label_layer_names = []
        self.mother_label = self.viewer.add_labels(
            np.zeros(self.img_layer.data.shape, dtype='uint16'),
            name='Mother Outline')
        self.label_layer_names.append('Mother Outline')
        self.daughter_label = self.viewer.add_labels(
            np.zeros(self.img_layer.data.shape, dtype='uint16'),
            name='Daughter Outline')
        self.label_layer_names.append('Daughter Outline')
        ## Setup tools
        self.daughter_label.brush_size = 3
        self.mother_label.brush_size = 3
        self.mother_label.selected_label = 1
        self.daughter_label.selected_label = 2
        self.mother_label.mouse_drag_callbacks.append(roi_tools.fill_callback)
        self.daughter_label.mouse_drag_callbacks.append(roi_tools.fill_callback)
        self.viewer.layers.selection.intersection_update('lifespan_movie')
        self.viewer.layers.selection.add(self.img_layer)

    def reset_label_layers(self):
        for layer_name in self.label_layer_names:
            self.viewer.layers[layer_name].data = np.zeros(
                self.img_layer.data.shape, dtype='uint16')

    def _setup_annotator_panels(self):
        ''' Create the special buttons for the annotator.
        '''
        self.annotator_button_dock = panels.AnnotatorButtonDockWidget(self)

        self.annotator_plot = panels.AnnotationPlot(self)
        self.info_dock = panels.AnnotationInfoDockedPanel(self)
        self.progress_bars = panels.AnnotatorProgressPanel(
                self, n_workers=self.annotator.loader.num_workers)
        self.viewer.window.add_dock_widget(
            self.annotator_button_dock, area='top', name='annotation buttons')
        self.viewer.window.add_dock_widget(
            self.progress_bars, area='top', name='progress bars')
        self.viewer.window.add_dock_widget(
            self.info_dock, area='top', name='annotation info')
        self.viewer.window.add_dock_widget(
            self.annotator_plot.canvas, area='bottom', name='annotation figure')
        self.viewer.layers['lifespan_movie'].events.data.connect(
            self.info_dock.reset_panel)

        self.annotator_button_dock.experiment_selector.setCurrentText(
                self.annotator.selected_experiment)


    def get_index(self):
        if hasattr(self.viewer.dims, 'indices'): # For napari <= 0.3.6
            current_indices = self.viewer.dims.indices
        else:
            current_indices = self.viewer.dims.current_step
        t = current_indices[0]
        if isinstance(t, slice):
            return 0
        return t

    def contrast_callback(self, event):
        for a,b in zip(self.last_handled_limits, self.img_layer.contrast_limits):
            if abs(a-b) > 1:
                self.annotator.default_img_percentiles = [
                    stats.percentileofscore(
                        self.img_layer.data.reshape(-1), lim, 'strict')
                    for lim in self.img_layer.contrast_limits]
                self.last_handled_limits = self.img_layer.contrast_limits
                return

    def _connect_keys(self):
        ''' Gets these definitions inside our class's namespace.
            This feels lazy, but it works'''

        @napari.Viewer.bind_key('Control-Left')
        def reset_position(viewer):
            """ Jump to first frame """ # Docstring magically appears in help menu
            viewer.dims.set_point(0,0)

        @napari.Viewer.bind_key('<')
        def reset_position(viewer):
            """  Jump to first frame (Shift+,) """ # `<` symbol does not show up in help menus
            viewer.dims.set_point(0,0)

        @napari.Viewer.bind_key('b')
        def record_budding_event(viewer):
            """ Record the cell as budding on the current frame """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  'b'
            print(f'b-event recorded on frame {t}')

        @napari.Viewer.bind_key('w')
        def record_washout_event(viewer):
            """ Record the cell as washing-out (censored) on the current frame. """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  'w'
            print(f'w-event recorded on frame {t}')

        @napari.Viewer.bind_key('x')
        def record_death_event(viewer):
            """ Record the cell as dying on the current frame. """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  'x'
            print(f'x-event recorded on frame {t}')

        @napari.Viewer.bind_key('d')
        def record_death_event2(viewer):
            """ Record the cell as dying on the current frame. """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  'x'
            print(f'x-event recorded on frame {t}')

        @napari.Viewer.bind_key('n')
        def record_start_event(viewer):
            """ Record the start of a lifespan on the current frame. """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  'n'
            print(f'n-event recorded on frame {t}')

        ##Phenotypes
        @napari.Viewer.bind_key('1')
        def record_phenotype_1(viewer):
            """ Record phenotype class-1 on current frame. """
            t = self.get_index()
            phenotype = 1
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('2')
        def record_phenotype_2(viewer):
            """ Record phenotype class-2 on current frame. """
            t = self.get_index()
            phenotype = 2
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('3')
        def record_phenotype_3(viewer):
            """ Record phenotype class-3 on current frame. """
            t = self.get_index()
            phenotype = 3
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('4')
        def record_phenotype_4(viewer):
            """ Record phenotype class-4 on current frame. """
            t = self.get_index()
            phenotype = 4
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('5')
        def record_phenotype_5(viewer):
            """ Record phenotype class-5 on current frame. """
            t = self.get_index()
            phenotype = 5
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('6')
        def record_phenotype_6(viewer):
            """ Record phenotype class-6 on current frame. """
            t = self.get_index()
            phenotype = 6
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('7')
        def record_phenotype_7(viewer):
            """ Record phenotype class-7 on current frame. """
            t = self.get_index()
            phenotype = 7
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('8')
        def record_phenotype_8(viewer):
            """ Record phenotype class-8 on current frame. """
            t = self.get_index()
            phenotype = 8
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('9')
        def record_phenotype_9(viewer):
            """ Record phenotype class-9 on current frame. """
            t = self.get_index()
            phenotype = 9
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('0')
        def record_phenotype_0(viewer):
            """ Record phenotype class-0 on current frame. """
            t = self.get_index()
            phenotype = 0
            self.annotator.annotation.phenotypes[t].append(phenotype)
            print(f'Phenotype #{phenotype} recorded on frame {t}')

        @napari.Viewer.bind_key('Control-Z')
        def erase_event(viewer):
            """ Remove annotation from frame """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  ''
            self.annotator.annotation.phenotypes[t] = []
            print(f'Erase annotations on frame {t}')

        @napari.Viewer.bind_key('Z')
        def erase_event2(viewer):
            """ Remove annotation from frame. """
            t = self.get_index()
            self.annotator.annotation.budding_events[t] =  ''
            self.annotator.annotation.phenotypes[t] = []
            print(f'Erase annotations on frame {t}')

        @napari.Viewer.bind_key('Shift-R')
        def reset_events(viewer):
            """ Reset/erase the current annotation. """
            print('Resetting annotations')
            self.clear_current_annotation()
            self.reset_label_layers()

        @napari.Viewer.bind_key('Shift-N')
        def next(viewer):
            """ Enter annotation and load the next movie. """
            self.enter_annotation_and_get_next_movie()

        @napari.Viewer.bind_key('Shift-K')
        def skip(viewer):
            """ Load the next movie. """
            self.load_next_movie()

    def clear_current_annotation(self):
        self.annotator.reset_annotated_events()
        self.annotator.reset_annotated_phenotypes()
        self.annotator_plot.reset_plotted_events()
        self.reset_label_layers()

    def enter_annotation_and_get_next_movie(self):
        self.annotator.enter_annotation()
        self.progress_bars.num_session += 1
        print(self.annotator.annotation.db_id)
        print(self.annotator.annotation.budding_events)
        ## Enter the ROIs
        contours = {}
        if not self.annotator.focus_stack:
            for label_name in self.label_layer_names:
                data = roi_tools.np_array_to_contours(
                    self.viewer.layers[label_name].data,
                    original_shape=self.annotator.annotation.img.shape)
                contours.update({label_name: data})
            self.annotator.enter_rois(contours, self.annotator.annotation.db_id)
        self.annotation_entered.trigger()
        self.load_next_movie()

    def set_selected_experiment(self, experiment_label):
        if experiment_label != self.annotator.selected_experiment:
            self.annotator.set_excluded_channels([])
        self.annotator.set_selected_experiment(experiment_label)
        self.catchers_updated.trigger()

    def set_excluded_channels(self, excluded_channels):
        self.annotator.set_excluded_channels(excluded_channels)
        self.catchers_updated.trigger()

    def show_current_movie(self):
        if self.annotator.focus_stack:
            img = self.annotator.annotation.focused_stack
        else:
            img = self.annotator.annotation.img

        if self.annotator.montage:
            self.img_layer.data = roi_tools.tile(img)
        else:
            self.img_layer.data = img
        self.viewer.dims.set_point(0, 0)

        self.img_layer.contrast_limits = [
            np.percentile(
                self.img_layer.data,
                self.annotator.default_img_percentiles[0]),
            np.percentile(
                self.img_layer.data,
                self.annotator.default_img_percentiles[1])]
        print('Now showing:')
        print(f'   > Experiment Name: {self.annotator.annotation.experiment_name}')
        print(f'   > Catcher Name: {self.annotator.annotation.catcher_name}')
        print(f'   > Catcher ID: {self.annotator.annotation.catcher_id}')
        with self.annotator.loader.db_lock:
            self.annotator.predictions = ylm.db.models.LifespanPrediction.objects.filter(
                catcher__id = self.annotator.annotation.catcher_id)
        self.annotator_plot.setup_ax_dims()
        self.annotator_plot.plot_predictions(self.annotator.show_predictions)
        self.clear_current_annotation()
        if self.annotator.jump_to_event:
            best_prediction = ylm.db.models.LifespanPrediction.objects.filter(
                catcher__id=self.annotator.annotation.catcher_id
            ).annotate(
                abs_score = Func(F('score'), function='ABS')
            ).order_by(
                "-abs_score"
            ).first()
            if best_prediction is not None:
                self.viewer.dims.set_point(0, best_prediction.frame_stop)

    def load_next_movie(self):
        try:
            self.annotator.get_next()

        except TimeoutError:
            print('No movies ready...')
            return
        self.loaders_updated.trigger()
        self.show_current_movie()

    def pb_update_leader(self):
        n, c = self.annotator.db.get_highest_annotator(
            self.annotator.selected_annotation_type)
        self.progress_bars.num_leader = c

    def pb_update_alltime(self):
        self.progress_bars.num_alltime = self.annotator.db.get_alltime_count(
            self.annotator.annotator_name, self.annotator.selected_annotation_type)

    def pb_update_annotated_catchers(self):
        u, a = self.annotator.get_catcher_annotated_counts()
        self.progress_bars.num_completed_user = u
        self.progress_bars.num_completed_anyone = a

    def pb_update_num_catchers_to_annotate(self):
        self.progress_bars.num_catchers = self.annotator.possible_catchers

    def pb_update_workers(self):
        timers = [
            t if not isinstance(t, float) else (time.perf_counter() - t)
            for t in self.annotator.loader.timers]
        self.annotator_button_dock.load_movie_button.setEnabled(
            'READY' in timers)
        self.progress_bars.loading_timers = timers
        self.progress_bars.num_in_queue = \
            self.annotator.loader.catcher_queue.qsize()

    def _update_catchers(self):
        print('Update catchers group triggered...')
        self.pb_update_num_catchers_to_annotate()
        self.pb_update_annotated_catchers()
        self.pb_update_workers()

    def _update_after_annotation(self):
        print('Update after annotation group triggered...')
        self.pb_update_leader()
        self.pb_update_alltime()
        self.pb_update_annotated_catchers()
        self.pb_update_workers()

def _parse_args():
    parser = argparse.ArgumentParser(description='Annotate Lifespan')
    parser.add_argument('--annotator_name',
                        dest='annotator_name',
                        default=None,
                        help='name of person scoring')
    parser.add_argument('--experiment_name',
                        dest='experiment_name',
                        default=None,
                        help='name of experiment')
    parser.add_argument('--processor_version',
                        dest='processor_version',
                        default=None,
                        help='processor verseion of experiment')
    parser.add_argument('--annotation_type',
                        dest='annotation_type',
                        default=None,
                        help='Check database for allowed values')
    return parser.parse_args()

if __name__ == '__main__':
    ylm.db.connect()
    args = _parse_args()
    annotator = Annotator(annotator_name=args.annotator_name,
                          experiment_name=args.experiment_name,
                          processor_version=args.processor_version,
                          annotation_type=args.annotation_type
                          )
    gui = AnnotatorGUI(annotator=annotator)

    # Passing command line args will overwrite session defaults.
    #if args.annotator is not None:
    #    gui.annotator.set_annotator_name(args.annotator)
    #if args.experiment_name is not None:
    #    gui.annotator_button_dock.experiment_selector.setCurrentText(
    #        args.experiment_name)
    #if args.annotation_type is not None:
    #    gui.annotator.set_selected_annotation_type(args.annotation_type)

    gui.pb_update_leader()
    gui.pb_update_alltime()
    gui.pb_update_annotated_catchers()
    gui.pb_update_num_catchers_to_annotate()
    gui.pb_update_workers()
    napari.run()
