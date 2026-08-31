import os
import time

from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from qtpy.QtWidgets import QPushButton, QDockWidget, QMainWindow, QGridLayout, QBoxLayout, QGroupBox, QWidget
from qtpy.QtCore import Qt
from qtpy import QtGui
from qtpy import QtWidgets

from . import database_connection

class AnnotatorButtonDockWidget(QDockWidget):
    ''' Dock that provides access to setting up annotator.

    '''
    def __init__(self, main_gui, *args, **kwargs):
        self.main_gui = main_gui
        self.annotator = main_gui.annotator
        super(AnnotatorButtonDockWidget, self).__init__(*args, **kwargs)
        self.setup_docked_buttons()

    def setup_docked_buttons(self):
        DISABLED_STYLE = '''QPushButton:disabled {
                    text-decoration: line-through;
                    color:#5a626c
                    }'''
        self.docked_widget = QWidget()
        self.setWidget(self.docked_widget)
        self.grid = QGridLayout()

        ## Add button to load movied to annotate
        current_row  = 0
        self.load_movie_button = QPushButton()
        self.load_movie_button.setMinimumHeight(40)
        self.load_movie_button.setText('Load Movie')
        self.load_movie_button.setStyleSheet(DISABLED_STYLE)
        self.load_movie_button.clicked.connect(
            lambda: self.main_gui.load_next_movie())
        self.grid.addWidget(self.load_movie_button, current_row, 0)

        ## Add button to enter annotation
        b = QPushButton()
        b.setMinimumHeight(40)
        b.setText('Clear Annotation')
        b.clicked.connect(lambda: self.main_gui.clear_current_annotation())
        self.grid.addWidget(b, current_row, 1)
        current_row += 1

        ## Add button to clear current annotation
        b = QPushButton()
        b.setMinimumHeight(35)
        b.setText('Enter annotation')
        b.clicked.connect(lambda: self.main_gui.enter_annotation_and_get_next_movie())
        self.grid.addWidget(b, current_row, 0, 1, 2)
        current_row += 1

        ## Experiment Selector Dropbox
        experiment_label = QtWidgets.QLabel()
        experiment_label.setText('Experiment Selection:')
        experiment_label.setMinimumHeight(19)
        experiment_label.setMaximumHeight(20)
        self.experiment_selector = QtWidgets.QComboBox()
        for e in self.annotator.available_experiments:
            self.experiment_selector.addItem(e)
        self.experiment_selector.currentIndexChanged.connect(
            lambda: self.main_gui.set_selected_experiment(
            self.experiment_selector.currentText()))
        self.grid.addWidget(experiment_label, current_row, 0, 1, 2)
        current_row += 1
        self.grid.addWidget(self.experiment_selector, current_row, 0, 1, 2)
        current_row += 1

        ## Add button to configure channels
        self.channel_selector_button = QPushButton()
        self.channel_selector_button.setText('Select Channels')
        self.channel_selector_button.setStyleSheet(DISABLED_STYLE)
        self.channel_selector_button.setMinimumHeight(32)
        self.channel_selector_button.clicked.connect(
            lambda: ChannelSelectorPopUp(self.main_gui, self.annotator))
        self.grid.addWidget(self.channel_selector_button, current_row, 0, 1, 2)
        current_row += 1
        self.docked_widget.setLayout(self.grid)

        experiment_to_disable_select_channel = ['Flagged For Me']
        self.experiment_selector.currentTextChanged.connect(
            lambda x: self.channel_selector_button.setEnabled(
                x not in experiment_to_disable_select_channel))



class ChannelSelectorPopUp(QtWidgets.QDialog):
    def __init__(self, main_gui, annotator, *args, **kwargs):
        super(ChannelSelectorPopUp, self).__init__(*args, **kwargs)
        self.main_gui = main_gui
        self.annotator = annotator
        self.create_table()
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.table_widget)
        ## TODO fix this. It's throwing a warning...
        QBtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonBox = QtWidgets.QDialogButtonBox(QBtn)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        layout.addWidget(self.buttonBox)
        self.setLayout(layout)
        if self.exec_():
            self._handle_selected_channels()

    def _handle_selected_channels(self):
        selected_rows = self.table_widget.selectionModel().selectedRows()

        selected_channels = [int(s.data()) for s in selected_rows]
        excluded_channels = list(
                set(self.metadata.channel_number)-set(selected_channels))
        self.main_gui.set_excluded_channels(excluded_channels)

    def create_table(self):
        self.table_widget = QtWidgets.QTableWidget()
        self.metadata = self.annotator.get_selected_experiment_metadata()
        self.table_widget.data = self.metadata.to_dict('list')
        self.table_widget.setColumnCount(self.metadata.shape[1])
        self.table_widget.setRowCount(self.metadata.shape[0])
        self.table_widget.setSortingEnabled(True)
        self.table_widget.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self.table_widget.setSizeAdjustPolicy(
            QtWidgets.QAbstractScrollArea.AdjustToContents)
        self.set_data()
        self.table_widget.setSelectionMode(
            QtWidgets.QAbstractItemView.MultiSelection)
        for i in self.metadata[
                ~self.metadata.channel_number.isin(self.annotator.excluded_channels)
                ].index:
                self.table_widget.selectRow(i)
        self.table_widget.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)


    def set_data(self):
        headers = []
        for n, key in enumerate(self.table_widget.data.keys()):
            headers.append(key)
            for m, item in enumerate(self.table_widget.data[key]):
                newitem = QtWidgets.QTableWidgetItem()
                newitem.setText(str(item))
                self.table_widget.setItem(m, n, newitem)
        self.table_widget.setHorizontalHeaderLabels(headers)
        self.table_widget.resizeColumnsToContents()
        self.table_widget.resizeRowsToContents()


class AnnotatorMenus:
    def __init__(self, parent):

        self.parent = parent
        self.annotator_menu = QtWidgets.QMenu(
            '&Annotator Options', self.parent.viewer.window.qt_viewer)

        focus_stack = QtWidgets.QAction(
            'Focus stack ', self.annotator_menu, checkable=True)
        self.annotator_menu.addAction(focus_stack)
        if self.parent.annotator.focus_stack:
            focus_stack.setChecked(True)
        focus_stack.triggered.connect(
            self.parent.annotator.toggle_focus_stack)
        focus_stack.triggered.connect(
            self.parent.show_current_movie)

        show_prediction = QtWidgets.QAction(
            'Show Predictions', self.annotator_menu, checkable=True)
        self.annotator_menu.addAction(show_prediction)
        if self.parent.annotator.show_predictions:
            show_prediction.setChecked(True)
        show_prediction.triggered.connect(
            self.parent.annotator.toggle_show_predictions)
        if hasattr(self.parent, 'annotator_plot'):
            show_prediction.triggered.connect(
                self.parent.annotator_plot.plot_predictions)
        jump_to_event = QtWidgets.QAction(
            'Jump To Event Frame', self.annotator_menu, checkable=True)
        self.annotator_menu.addAction(jump_to_event)
        if self.parent.annotator.jump_to_event:
            jump_to_event.setChecked(True)
        jump_to_event.triggered.connect(
            self.parent.annotator.toggle_jump_to_event)
        self.annotator_menu.addSeparator()

        annotate_not_by_anyone = QtWidgets.QAction(
            'Unannotated Only', self.annotator_menu, checkable=True)
        annotate_not_by_me = QtWidgets.QAction(
            'Not annotated by me', self.annotator_menu, checkable=True)
        exclude_failed_catchers = QtWidgets.QAction(
            'Exclude failed catchers', self.annotator_menu, checkable=True)
        self.annotator_menu.addSeparator()

        self.annotator_menu.addAction(annotate_not_by_anyone)
        self.annotator_menu.addAction(annotate_not_by_me)
        self.annotator_menu.addAction(exclude_failed_catchers)

        if self.parent.annotator.annotate_not_yet_anyone:
            annotate_not_by_anyone.setChecked(True)
        if self.parent.annotator.annotate_not_yet_me:
            annotate_not_by_me.setChecked(True)
        if self.parent.annotator.exclude_failed_catchers:
            exclude_failed_catchers.setChecked(True)

        annotate_not_by_anyone.triggered.connect(
            self.parent.annotator.toggle_annotate_not_yet_anyone)
        annotate_not_by_anyone.triggered.connect(
            self.parent.catchers_updated.trigger)
        annotate_not_by_me.triggered.connect(
            self.parent.annotator.toggle_annotate_not_yet_me)
        annotate_not_by_me.triggered.connect(
            self.parent.catchers_updated.trigger)
        exclude_failed_catchers.triggered.connect(
            self.parent.annotator.toggle_exclude_failed_catchers)
        exclude_failed_catchers.triggered.connect(
            self.parent.catchers_updated.trigger)

        self.annotator_menu.addSeparator()

        ## Annotation type
        self.annotation_type = QtWidgets.QMenu(
                    '&Annotation Type', self.annotator_menu)
        type_group = QtWidgets.QActionGroup(self.annotation_type)
        for t in self.parent.annotator.available_annotation_types:
            a = QtWidgets.QAction(t, type_group, checkable=True)
            a.triggered.connect(
                lambda state=True, val=t: \
                    self.parent.annotator.set_selected_annotation_type(val))
            a.triggered.connect(self.parent.annotation_entered.trigger)
            type_group.addAction(a)
            if t == self.parent.annotator.selected_annotation_type:
                a.setChecked(True)
            self.annotation_type.addAction(a)
        self.annotator_menu.addMenu(self.annotation_type)
        type_group.setExclusive(True)
        ## Scorer name:
        self.annotator_menu.addSeparator()

        scorer_group = QtWidgets.QActionGroup(self.annotator_menu)
        for s_name in set(['demo_user', os.getenv('USER'),
                           self.parent.annotator.annotator_name]):
            s = QtWidgets.QAction(s_name, scorer_group, checkable=True)
            s.triggered.connect(
                lambda state=True, val=s_name: \
                    self.parent.annotator.set_annotator_name(val))
            s.triggered.connect(self.parent.annotation_entered.trigger)
            scorer_group.addAction(s)
            if s_name == self.parent.annotator.annotator_name:
                s.setChecked(True)
            self.annotator_menu.addAction(s)
        self.parent.viewer.window.main_menu.addMenu(self.annotator_menu)


class AnnotationPlot:
    def __init__(self, main_gui):
        self.annotator = main_gui.annotator
        self.viewer = main_gui.viewer
        self.img_layer = main_gui.img_layer
        self.main_gui = main_gui
        self.img_t = None ## set later
        self.plotted_predictions = []
        self._create_plot()

    def _create_plot(self):
        self._init_plot_colors()
        self.canvas = FigureCanvas(
            Figure(figsize=(20, 1), facecolor=self.theme_color_bg))
        self.canvas.setMinimumHeight(100)
        self.ax = self.canvas.figure.subplots()
        self.setup_ax_dims()
        self._setup_ax_appearance()
        self.reset_plotted_events()
        self.plot_predictions(self.annotator.show_predictions)
        self.current_frame = 0
        if not hasattr(self.viewer.dims.events, 'current_step'):
            # For napari <= 0.3.6
            self.viewer.dims.events.axis.connect(self._update_plot)
        else:
            self.viewer.dims.events.current_step.connect(self._update_plot)


    def setup_ax_dims(self):
        ''' Called to adjust plot limits for the current image dimensions
        '''
        self.img_t = self.img_layer.data.shape[0]
        self.ax.set_xlim(-1, self.img_t)

    def _setup_ax_appearance(self):
        ''' Called once, on init, to adjust the appearance of the plot
        '''
        self.ax.set_facecolor(self.theme_color_fg)
        self.ax.set_ylim(0, 10)
        self.ax.set_xlabel('Frame #')
        self.ax.set_ylabel('Annotations:')
        self.ax.set_yticks([])
        self.ax.spines['bottom'].set_color(self.theme_color_text)
        self.ax.spines['top'].set_color(self.theme_color_text)
        self.ax.spines['right'].set_color(self.theme_color_text)
        self.ax.spines['left'].set_color(self.theme_color_text)
        self.ax.title.set_color(self.theme_color_text)
        self.ax.tick_params(axis='x', colors=self.theme_color_text)
        self.ax.tick_params(axis='y', colors=self.theme_color_text)
        self.ax.yaxis.label.set_color(self.theme_color_text)
        self.ax.xaxis.label.set_color(self.theme_color_text)
        box = self.ax.get_position()
        self.ax.set_position(
            [box.x0, box.y0 + box.height * .2, box.width, box.height * .9])

    def _init_plot_colors(self):
        ''' Create several class attributes for plotting colors.
        '''
        self.theme_color_bg = (38/256, 41/256, 48/256) ## TODO pull from actual
        self.theme_color_fg = (90/256, 98/256, 108/256) ## theme.
        self.theme_color_text = (209/256, 210/256, 212/256)
        self.colors = ['red', 'lime', 'royalblue','magenta', 'darkcyan',
            'salmon', 'darkgreen', 'darkviolet', 'rosybrown', 'black']
        self.event_color_key = {'b': 'blue', 'w': 'red', 'n': 'green',
                                'x': 'black', 'y': 'black', 'wx': 'gray'}

    def _update_index_marker(self, new_frame):
        ''' Update current position of t index on graph.
        '''
        if hasattr(self, 'index_marker'):
            self.index_marker.remove()
        self.index_marker = self.ax.axvline(new_frame, color='gray')

    def _handle_annotated_events(self):
        ''' Handle plotting annotated events.
        '''
        index = self.current_frame
        plotted_annotation = self.plotted_budding_events[index]
        try:
            annotation = self.annotator.annotation.budding_events[index]
        except IndexError:
            return ## We are likely in the middle of resetting everything
        if annotation:
            if plotted_annotation is None:
                self.plotted_budding_events[index] = \
                    self.ax.axvline(
                        index, color=self.event_color_key[annotation])
            else: ## Something is already plotted
                ## Check the color to see if its correct
                if plotted_annotation.get_c() != self.event_color_key[annotation]:
                    ## If the color is not right, remove and replot
                    plotted_annotation.remove()
                    self.plotted_budding_events[index] = \
                        self.ax.axvline(
                            index, color=self.event_color_key[annotation])
        else: ## No annotation exists for this frame
            if not plotted_annotation is None:
                plotted_annotation.remove()
                self.plotted_budding_events[index] = None #remove reference

    def _handle_annotated_phenotypes(self):
        ''' Handle plotting annotated phenotypes
        '''
        index = self.current_frame
        try:
            phenotypes_at_frame = [
                int(i) for i in self.annotator.annotation.phenotypes[index]]
        except IndexError:
            return ## We are likely in the middle of resetting everything
        for i in range(10): # range 10 i all possible phenotypes: 0-9
            plotted_phenotype = self.plotted_phenotypes[index][i]
            if not i in phenotypes_at_frame:
                if not plotted_phenotype is None:
                    plotted_phenotype.remove()
                    self.plotted_phenotypes[index][i] = None
            else:
                if plotted_phenotype is None:
                    self.plotted_phenotypes[index][i] = \
                            self.ax.scatter(
                                x=index, y=5, color=self.colors[i])

    def plot_predictions(self, plot_predictions=True):
        self.clear_plotted_predictions()
        if not plot_predictions:
            return
        for i, p in enumerate(self.annotator.predictions):
            event = p.event_type
            score = abs(p.score)
            end = p.frame_stop
            start = p.frame_start
            score = abs(score) ## ???
            self.plotted_predictions.append(
                self.ax.axvline(start, color='green',alpha=score, linestyle=':')
                )
            if 'x' in event:
                ending_line = self.ax.axvline(end, color='black',
                     alpha=score, linestyle=':')
            else:
                ending_line = self.ax.axvline(end, color='red',
                    alpha=score, linestyle=':')
            self.plotted_predictions.append(ending_line)
            self.plotted_predictions.append(
                self.ax.hlines(
                    y=np.linspace(1, 9, self.annotator.predictions.count())[i],
                    xmin=start, xmax=end, alpha=score*.5, linestyle=':'))
        self.canvas.figure.canvas.draw()

    def clear_plotted_predictions(self):
        for p in self.plotted_predictions:
            p.remove()
        self.plotted_predictions = []
        self.canvas.figure.canvas.draw()

    def _update_plot(self, event):
        new_frame = event.value[0]
        if new_frame != self.current_frame:
            self._update_index_marker(new_frame)
            self._handle_annotated_events()
            self._handle_annotated_phenotypes()
            self.canvas.figure.canvas.draw()
            self.current_frame = new_frame

    def reset_plotted_events(self):
        if hasattr(self, 'plotted_budding_events'):
            for b in self.plotted_budding_events:
                if b is not None:
                    b.remove()
        if hasattr(self, 'plotted_phenotypes'):
            for ps in self.plotted_phenotypes:
                for p in ps:
                    if p is not None:
                        p.remove()
        self.plotted_budding_events = [
            None for i in range(self.img_t)]
        self.plotted_phenotypes = [
            [None for i in range(10)] for i in range(self.img_t)]
        self.canvas.figure.canvas.draw()

class AnnotationInfoDockedPanel(QDockWidget):
    ''' Docked panel that provides info options for a specific movie.
    '''
    def __init__(self, main_gui, *args, **kwargs):
        super(AnnotationInfoDockedPanel, self).__init__(*args, **kwargs)
        self.main_gui = main_gui
        self.db = database_connection.DatabaseConnection()
        self.setup_panel()
        self.reset_panel()

    def setup_panel(self):
        self.docked_widget = QWidget()
        self.setWidget(self.docked_widget)
        self.grid = QGridLayout()
        self.current_row = 0
        self.current_col = 0
        self.max_col = 0
        self.max_row = 0
        self._add_info_label('experiment')
        self._add_info_label('catcher_name')
        self._add_info_label('channel')
        self._add_info_label('media')
        self.current_row = 0
        self.current_col += 2
        self._add_info_label('catcher_id')
        self._add_info_label('strain')
        self._add_info_label('marked_failed')
        self.current_row = max(self.current_row, self.max_row)
        self.current_col = 0
        with self.main_gui.annotator.loader.db_lock:
            avaiable_notes = ['Add annotation note'] + self.db.get_categories()
        self._add_info_pulldown(
            'notes', avaiable_notes, self._add_note_to_annotation)
        self._add_button(
            'mark_failed', 'Mark Catcher Failed', self._mark_failed)
        self.docked_widget.setLayout(self.grid)

    def _add_info_label(self, name, init_val=''):
        assert ' ' not in name, 'Must be a legal attribute name'
        assert not hasattr(self, name), f'Aready have attribute named: {name}'
        label = QtWidgets.QLabel()
        label.setText(f"{name.capitalize().replace('_', ' ')}:")
        label.setMaximumHeight(20)
        variable_label = QtWidgets.QLabel()
        variable_label.setText(init_val)
        variable_label.setMaximumHeight(20)
        variable_label.setMaximumWidth(220)
        variable_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        setattr(self, name, variable_label)
        self.grid.addWidget(label, self.current_row, self.current_col)
        self.grid.addWidget(variable_label, self.current_row, self.current_col+1)
        self.current_row += 1
        self.max_row = max(self.max_row, self.current_row)
        self.max_col = max(self.max_col, self.current_col+1)

    def _add_info_pulldown(self, name, selection_options, callback=None):
        assert ' ' not in name, 'Must be a legal attribute name'
        assert not hasattr(self, name), f'Aready have attribute named: {name}'
        combo_box = QtWidgets.QComboBox()
        setattr(self, name, combo_box)
        for o in selection_options:
            combo_box.addItem(o)
        if callback is not None:
            combo_box.currentIndexChanged.connect(callback)
        self.grid.addWidget(combo_box,
                            self.current_row, self.current_col,
                            1, self.max_col+1)
        self.current_row += 1

    def _add_button(self, name, button_text=None, callback=None):
        assert ' ' not in name, 'Must be a legal attribute name'
        assert not hasattr(self, name), f'Aready have attribute named: {name}'
        button_text = button_text if button_text is not None else name
        button = QtWidgets.QPushButton()
        button.setText(button_text)
        setattr(self, name, button)
        if callback is not None:
            button.clicked.connect(callback)
        self.grid.addWidget(button,
                            self.current_row, self.current_col,
                            1, self.max_col+1)
        self.current_row += 1

    def reset_panel(self, *args, **kwargs):
        ## Accepts args, kwargs so it can be used as a qt slot
        if not hasattr(self.main_gui.annotator, 'annotation'):
            return
        current_annotation = self.main_gui.annotator.annotation
        if not hasattr(current_annotation, 'catcher_id'):
            return
        if current_annotation.catcher_id is None:
            return
        self.experiment.setText(current_annotation.experiment_name)
        self.catcher_name.setText(current_annotation.catcher_name)
        self.catcher_id.setText(f'{current_annotation.catcher_id}')
        self.channel.setText(f"{current_annotation.channel_number}")
        self.strain.setText(current_annotation.strain_name)
        self.media.setText(current_annotation.media)
        self.marked_failed.setText(str(current_annotation.failed))
        self.notes.setCurrentIndex(0)

    ## Callbacks:
    def _add_note_to_annotation(self):
        current_text = self.notes.currentText()
        default_text = 'Add annotation note'
        current_note = current_text if current_text != default_text else None
        self.main_gui.annotator.annotation.note = current_note
        print(f'{current_note} added to annotation...')

    def _mark_failed(self):
        catcher_id = self.main_gui.annotator.annotation.catcher_id
        with self.main_gui.annotator.loader.db_lock:
            c = database_connection.ylm.db.models.ProcessedCatcher.objects.get(
                id=catcher_id)
        c.failed = True
        c.save()
        print(f'Catcher<{catcher_id}> marked as failed')

class AnnotatorProgressPanel(QDockWidget):
    IDLE_STYLE_STRING = 'background-color: black; color: gray'
    WORKING_STYLE_STRING = 'background-color: orange; color: white'
    STALLED_STYLE_STRING = 'background-color: red; color: white'
    READY_STYLE_STRING = 'background-color: green; color: white'

    def __init__(self, main_gui, *args, n_workers=5, **kwargs):
        super(AnnotatorProgressPanel, self).__init__(*args, **kwargs)
        self.main_gui = main_gui
        self.db = database_connection.DatabaseConnection()
        self.current_annotation_type = 'LifespanAnnotation_v1' ## TODO: get from main window
        self._num_alltime = 0
        self._num_session = 0
        self._num_leader = 0
        self._leader_name = ''
        self._num_catchers = 0
        self._num_completed_user = 0
        self._num_completed_anyone = 0
        self._num_in_queue = 0
        self.n_workers = n_workers
        self._loading_timers = [None for i in range(n_workers)]
        self.setup_panel()

    @property
    def num_alltime(self):
        return self._num_alltime

    @num_alltime.setter
    def num_alltime(self, count):
        if count == self.num_alltime:
            return
        self._num_alltime = count
        self.num_alltime_pb.setValue(count)
        self.num_alltime_label.setText(
            self.num_alltime_label_template.format(v=count))

    @property
    def num_session(self):
        return self._num_session

    @num_session.setter
    def num_session(self, count):
        if count == self.num_session:
            return
        self._num_session = count
        if count >= self.num_session_pb.maximum():
            self.num_session_pb.setRange(0, count+50)
        self.num_session_pb.setValue(count)
        self.num_session_label.setText(
            self.num_session_label_template.format(v=count))

    @property
    def num_leader(self):
        return self._num_leader

    @num_leader.setter
    def num_leader(self, count):
        if count == self.num_leader:
            return
        self._num_leader = count
        self.num_alltime_pb.setRange(0, count+1)

    @property
    def num_catchers(self):
        return self._num_catchers

    @num_catchers.setter
    def num_catchers(self, count):
        if count == self.num_catchers:
            return
        self._num_catchers = count
        self.num_completed_anyone_pb.setRange(0, count)
        self.num_completed_user_pb.setRange(0, count)

    @property
    def num_completed_user(self):
        return self._num_completed_user

    @num_completed_user.setter
    def num_completed_user(self, count):
        if count == self.num_completed_user:
            return
        self._num_completed_user = count
        self.num_completed_user_pb.setValue(count)
        self.num_completed_user_label.setText(
            self.num_completed_user_label_template.format(v=count))

    @property
    def num_completed_anyone(self):
        return self._num_completed_anyone

    @num_completed_anyone.setter
    def num_completed_anyone(self, count):
        if count == self.num_completed_anyone:
            return
        self._num_completed_anyone = count
        self.num_completed_anyone_pb.setValue(count)
        self.num_completed_anyone_label.setText(
            self.num_completed_anyone_label_template.format(v=count))

    @property
    def num_in_queue(self):
        return self._num_in_queue

    @num_in_queue.setter
    def num_in_queue(self, queue_size):
        if queue_size == self.num_in_queue:
            return
        self._num_in_queue = queue_size
        self.loading_label.setText(
            self.loading_label_template.format(v=self.num_in_queue))

    @property
    def loading_timers(self):
        return self._loading_timers

    @loading_timers.setter
    def loading_timers(self, timers):
        if timers == self.loading_timers:
            return
        self._loading_timers = timers
        for t, l in zip(timers, self.worker_state_labels):
            if t is None:
                l.setText('IDLE')
                l.setStyleSheet(self.IDLE_STYLE_STRING)
            elif t == 'READY': ## ready
                l.setText('Loaded!')
                l.setStyleSheet(self.READY_STYLE_STRING)
            elif t < 10:
                l.setText(f'Loading...')
                l.setStyleSheet(self.WORKING_STYLE_STRING)
            else:
                l.setText(f'Stuck?')
                l.setStyleSheet(self.STALLED_STYLE_STRING)

    def setup_panel(self,):
        current_row = 0
        current_col = 0
        self.docked_widget = QWidget()
        self.create_progress_bars()
        self.create_labels()
        self.setWidget(self.docked_widget)
        self.grid = QGridLayout()
        self.arrange_widgets()
        self.docked_widget.setLayout(self.grid)

    def create_progress_bars(self):
        self.num_alltime_pb = QtWidgets.QProgressBar()
        self.num_session_pb = QtWidgets.QProgressBar()
        self.num_completed_user_pb = QtWidgets.QProgressBar()
        self.num_completed_anyone_pb = QtWidgets.QProgressBar()
        self.num_alltime_pb = QtWidgets.QProgressBar()
        self._style_progress_bars()

    def _style_progress_bars(self):
        self.num_alltime_pb.setStyleSheet('''QProgressBar::chunk {
                background-color: green}''')
        self.num_completed_user_pb.setStyleSheet('''QProgressBar::chunk {
                background-color: green}''')
        self.num_session_pb.setStyleSheet('''QProgressBar::chunk {
                background-color: green}''')
        self.num_completed_anyone_pb.setStyleSheet('''QProgressBar::chunk {
                background-color: green}''')
        self.num_alltime_pb.setRange(0, 2000)
        self.num_session_pb.setRange(0, 200)
        self.num_completed_user_pb.setRange(0, 2000)
        self.num_completed_anyone_pb.setRange(0, 2000)
        self.num_session_pb.setTextVisible(False)
        self.num_alltime_pb.setToolTip(
            'Percentage of annotations you have done compared to the leader.')
        self.num_session_pb.setToolTip(
            'Percentage of the session goal completed.')
        self.num_completed_user_pb.setToolTip(
            'Of the catchers matching your query, the number that have been'
            ' annotated by you.')
        self.num_completed_anyone_pb.setToolTip(
            'Of the catchers matching your query, the number that have been'
            ' annotated by anyone.')

    def create_labels(self):
        self.num_alltime_label = QtWidgets.QLabel()
        self.num_session_label = QtWidgets.QLabel()
        self.num_completed_user_label = QtWidgets.QLabel()
        self.num_completed_anyone_label = QtWidgets.QLabel()
        ## Loading labels
        self.loading_label = QtWidgets.QLabel()
        self.worker_state_labels = [
            QtWidgets.QLabel() for i in range(self.n_workers)]
        self._create_label_text_templates()
        self._style_labels()

    def _create_label_text_templates(self):

        self.num_alltime_label_template = "You've done {v} annotations all time"
        self.num_session_label_template = 'This session: {v}'
        self.num_completed_user_label_template = "Of selected, you've done: {v}"
        self.num_completed_anyone_label_template = "Of selected, anyone has done: {v}"
        self.loading_label_template = 'Loading status:  {v} catchers to load.'

    def _style_labels(self):
        self.num_alltime_label.setText(
            self.num_alltime_label_template.format(v=self.num_alltime))
        self.num_session_label.setText(
            self.num_session_label_template.format(v=self.num_session))
        self.num_completed_user_label.setText(
            self.num_completed_user_label_template.format(
                v=self.num_completed_user))
        self.num_completed_anyone_label.setText(
            self.num_completed_anyone_label_template.format(
                v=self.num_completed_anyone))
        self.loading_label.setText(
            self.loading_label_template.format(v=self.num_in_queue))
        for i, w in enumerate(self.worker_state_labels):
            w.setText('IDLE')
            w.setStyleSheet(self.IDLE_STYLE_STRING)

    def arrange_widgets(self):
        row, col = 0, 0
        row_span, column_span = 1, 5
        column = [
            self.num_alltime_label,
            self.num_alltime_pb,
            self.num_session_label,
            self.num_session_pb,
            ]
        for w in column:
            self.grid.addWidget(w, row, col, row_span, column_span)
            row += row_span
        col += column_span
        row = 0
        column = [self.num_completed_user_label,
                  self.num_completed_user_pb,
                  self.num_completed_anyone_label,
                  self.num_completed_anyone_pb]
        for w in column:
            self.grid.addWidget(w, row, col, row_span, column_span)
            row += row_span
        self.grid.addWidget(self.loading_label, row, 0, row_span, 2*column_span)
        row += row_span
        column_span = 2
        for i, w in enumerate(self.worker_state_labels):
            self.grid.addWidget(w, row, i*column_span, row_span, column_span)


def test():
    import sys
    from qtpy.QtWidgets import QApplication
    app = QApplication(sys.argv)
    test_window = QMainWindow()
    test_window.show()
    m = MenuItems(test_window)
    # a = AnnotatorOptions()
    # button_dock = AnnotatorButtonDockWidget(a)
    # test_window.addDockWidget(Qt.TopDockWidgetArea, button_dock)
    app.exec_()

if __name__ == "__main__":
    test()
