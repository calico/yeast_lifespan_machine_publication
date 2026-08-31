import json
import re
import itertools
import numpy as np
import yeast_lifespan_machine as ylm
from django.db.models import Q, F
import pandas as pd
from yeast_lifespan_machine.analysis import plotting_tools
from yeast_lifespan_machine.analysis import media_utils
from matplotlib import pyplot as plt
from matplotlib import colors
from scipy.stats import chi2_contingency
from scipy.stats import ttest_ind

from django.db import close_old_connections
close_old_connections()


def return_matches(string_to_parse, pattern):
    index=0
    while True:
        match = re.search(pattern, string_to_parse)
        if match is None:
            return
        start, stop = match.start()+index, match.end()+index
        index += (match.end())
        string_to_parse= string_to_parse[match.end():]
        yield (match.group(0), start, stop)

class AnnotationsAndPredictions:
    def __init__(self, filter_on=None, verbose=False, only_annotated=True):
        '''
        Takes a single argument that can be a dictionary of arguments used to
        query either the LifespanPrediction or ManualAnnotation tables. See [django
        documentation](https://docs.djangoproject.com/en/3.0/ref/models/querysets/)
        and model definitions [yeast_lifespan_machine.database.ylm.models.py](
        https://github.com/calico/yeast_lifespan_machine_publication/blob/main/database/ylm/models.py)
        for syntax help and database schema.

        Briefly, all attributes of the LifespanPrediction and MannualAnnotation
        classes/tables are available to query. If these attributes are
        references to another table, its attributes are also queryable by using
        using a double underscore (`__`).

        e.g. `catcher__channel__channel_number=13` will match predictions/annotations
        that have an attribute `catcher` with an attribute `channel` with an attribute
        `channel_number`that is set to 13. There are also field lookups provided by
        django that allow queries besides exact matches:
            `__in` allows any match to a value in a python iterable.
            `__gte` allows matches for values greater or equal to a specified value.
        See django documentation for more examples.

        Any key that does not start with `not__` will be passed the django
            `LifespanPrediction.objects.filter` function. These are assumed to be a
            'AND', so only predictions that match all filters will be returned.

            Using kwargs that end in `__in` are useful for allowing 'OR' matches.
            see example query below.

        Any key that starts with `not__` will be used to exclude results.
            These will be sequentially passed to the query objects `.exclude` method
            and assumed to be 'OR' - meaning predictions that match any `not__`
            condition will be excluded.

        '''
        if filter_on is None:
            filter_on = {}
        self.verbose = verbose

        prediction_filters, annotations_filters = self.parse_args(filter_on)
        annotations = self.collect_annotations(annotations_filters)
        annotations['data_type'] = 'annotation'
        if only_annotated:
            if 'catcher__in' not in prediction_filters:
                prediction_filters.update(catcher__in=[])
            prediction_filters['catcher__in'] += annotations.catcher_id.to_list()
        predictions = self.collect_predictions(prediction_filters)
        predictions['data_type'] = 'prediction'

        self.data = pd.concat([predictions, annotations])
        self.data['is_death'] = self.data.event_type.str.contains('x')

    @property
    def predictions(self):
        return self.data[self.data.data_type=='prediction']

    @property
    def annotations(self):
        return self.data[self.data.data_type=='annotation']

    def collect_predictions(self, filter_on, filter_prediction_score=True, only_annotated=True):
        ''' Get all predictions that match the filters.

            We will just use the function in plotting_tools because it provides
            a lot of useful annotations beyond the fields stored in the database.

        '''
        SCORE_THRESHOLD = .3
        if filter_prediction_score:
            predictions = plotting_tools.get_results_as_df(
                Q(score__gte=SCORE_THRESHOLD)|Q(score__lte=0), **filter_on)
            predictions = plotting_tools.filter_by_best(predictions)
        else:
            predictions = plotting_tools.get_results_as_df(**filter_on)
        predictions['age_at_frame'] = predictions.age_at_frame.apply(json.loads)
        return predictions

    def collect_annotations(self, filter_on):
        kwargs, to_exclude = plotting_tools.parse_kwargs_for_excludes(filter_on)
        annotations = ylm.db.models.ManualAnnotation.objects.filter(**kwargs)
        catcher_ids = set((a.catcher.id for a in annotations))
        for k, v in to_exclude.items():
            annotations = annotations.exclude(**{k:v})
        catcher_ids = set((a.catcher.id for a in annotations))
        annotations = annotations.annotate(
            annotator_name=F('annotator__name'),
            note_description=F('note__name'))
        annotations = self._annotate_with_metadata(annotations)
        catcher_ids = set((a.catcher.id for a in annotations))
        print(f"{annotations.count()} found for {len(catcher_ids)} catchers")
        df = pd.DataFrame(list(annotations.values()))
        df['data'] = df['data'].apply(json.loads)
        df = pd.concat([self.parse_lifespans_from_annotation(row) for r, row in df.iterrows()])
        if self.verbose:
            print(f'Found annotations for {len(df.catcher_id.unique())} catchers')
        return self._annotate_with_media_and_other_info(df)

    def parse_lifespans_from_annotation(self, annotation_row):
        ''' Parse a row/series for lifespna data'''
        lifespan_list = annotation_row['data']
        lifespan_string = ''.join([e if e else ' ' for e in lifespan_list])
        pattern = r'n?[\ b]+[w|x|y]?'
        annotations = []
        for match_text, start, stop in return_matches(lifespan_string, pattern):
            if match_text.count('b'):
                annotations.append({
                    'frame_start': start,
                    'frame_stop': stop,
                    'event_type': 'x' if match_text.endswith('x') else 'w',
                    'bud_cnt': match_text.count('b'),
                    'age_at_frame': np.cumsum([1 if a=='b' else 0 for a in match_text]),
                })
        annotations = pd.DataFrame(annotations)
        blacklist = ['data', 'type_id', 'confidence_scores',
                     'time_taken', 'note_id', 'annotator_id',
                    'frame_counts']
        for k, v in annotation_row.items():
            if k not in blacklist:
                annotations[k] = v
        return annotations

    def parse_args(self, args):
        ''' This is ajust a stub for now. But I will probably have to parse the
            filters for which apply to predictions and which apply to annotations.
        '''
        prediction_filters = {}
        annotations_filters = {}
        for k, v in args.items():
            _k = k.split('__')[0] if not k.startswith('not__') else k.split('__')[1]
            if _k in dir(ylm.db.models.LifespanPrediction):
                prediction_filters[k] = v
            if _k in dir(ylm.db.models.ManualAnnotation):
                annotations_filters[k] = v
            if _k not in (set(dir(ylm.db.models.ManualAnnotation)) | set(dir(ylm.db.models.LifespanPrediction))):
                raise ValueError(f'{_k} is not an attribute of MannualAnnotation or LifespanPrediction')
        if self.verbose:
            print(f'Prediction filters: {prediction_filters}')
            print(f'Annotation filters: {annotations_filters}')
        if not prediction_filters and not annotations_filters:
            raise UserWarning('No valid filter arguments...')
        return prediction_filters, annotations_filters

    def _annotate_with_metadata(self, query):
        return query.annotate(
            strain=F('catcher__channel__strain__name'),
            channel=F('catcher__channel__channel_number'),
            position_number=F('catcher__position_number'),
            experiment=F('catcher__experiment__name'),
            catcher_name=F('catcher__name'),
            catcher_failed=F('catcher__failed'),
            channel_failed=F('catcher__channel__failed'),
        )

    def _annotate_with_media_and_other_info(self, df):
        results_list = []
        for exp_name, exp_df in df.groupby('experiment'):
            media_table = media_utils.parse_media_for_experiment(exp_name)
            exp_df = exp_df.merge(
                        right=media_table,
                        left_on='channel',
                        right_index=True,
                        how='left'
                    )
            # Calculated TLS
            exp = ylm.db.models.ExperimentConfig.objects.get(name=exp_name)

            try:
                t_array = exp.get_img_to_time_offset_actual()
                t_offsets = t_array[0, 0, 0, :]
                exp_df['tls'] = (t_offsets[[min(t_offsets.shape[0]-1, int(i)) for i in exp_df.frame_stop]]
                    - t_offsets[[min(t_offsets.shape[0]-1, int(i)) for i in exp_df.frame_start]])/60
            except (OSError, ValueError):
                exp_df['tls'] = exp_df['frame_stop'] - exp_df['frame_start']
            # Calculate catcher coordinates in microns
            try:
                pixel_size = exp.scope.pixel_size
                img_shape_px = [
                    int(d) for d in exp.scope.idp_buffer_shape.split(',')[1:]]
                coords =  np.stack(exp_df['catcher_name'].apply(
                    lambda catcher_name: plotting_tools.get_catcher_position_um(
                        catcher_name, pixel_size, img_shape_px)).values)
                exp_df['channel_location_x_um'] =  coords[:, 0]
                exp_df['channel_location_y_um'] = coords[:, 1]
            except AttributeError:
                exp_df['channel_location_x_um'] = 0
                exp_df['channel_location_y_um'] = 0
            results_list.append(exp_df)
        return pd.concat(results_list)

    def __add__(self, other):
        ''' So we can add two of these together.'''
        self.annotations = pd.concat([self.annotations, other.annotations])
        self.predictions = pd.concat([self.predictions, other.predictions])
        self.data = pd.concat([self.data, other.data])
        return self

class BudRateComparison(AnnotationsAndPredictions):
    def bud_rate_plot(
            self,
            plot_predictions=True,
            axes=None,
            annotator_colors=None,
            groupby='catcher_id'
        ):
        grouped = self.annotations.groupby(groupby) \
            if groupby is not None \
            else ((None, self.annotations),)
        n_plots_required = len(grouped)
        ncols = min(5, n_plots_required)
        nrows = (n_plots_required-1)//ncols + 1
        if axes is None:
            fig, axes = plt.subplots(
                ncols=ncols, nrows=nrows, figsize=(5*ncols, 5*nrows),
                facecolor='w')
        if not isinstance(axes, np.ndarray):
            axes = np.asarray([axes]) # Handle 1 row, 1 column

        if annotator_colors is None:
            annotator_colors = dict(zip(
                self.annotations.annotator_name.unique(),
                itertools.cycle(colors.BASE_COLORS.keys())))
        for i, (label, catcher_df) in enumerate(grouped):
            ax = axes.ravel()[i]
            self._plot_annotation_df(ax, catcher_df, cs=annotator_colors)
            if plot_predictions:
                prediction_df = self.predictions[self.predictions[groupby]==label]
                self._plot_prediction_df(ax, prediction_df)
            ax.plot(np.linspace(0, 60, 60*6), 'k-', alpha=.3, label='90 min. div.')
            if catcher_df.shape[0] < 5:
                ax.legend()
            ax.set_ylim(0, 60)
            ax.set_xlim(0, 60*6) ## 6 = 90 minutes in frames
            ax.set_ylabel('Buds Counted')
            ax.set_xlabel('Frame')
            ax.set_title(f'{groupby}:{label}')

        unused_plot_indexes = range(
            len(grouped),
            np.product((nrows, ncols)))
        for j in unused_plot_indexes:
            axes.ravel()[j].remove()
        return axes

    def _plot_annotation_df(self, ax, df, cs=None, plot_kwargs=None):
        if plot_kwargs is None:
            plot_kwargs = {}
        if cs is None:
            cs = {}
        counts = {a:0 for a in df.annotator_name.unique()}
        for r, row in df.sort_values('date').iterrows():
            plot_kwargs.update(label = f'{row.annotator_name}-{row.date}')
            if row.annotator_name in cs:
                if 1 < (df.annotator_name == row.annotator_name).sum() < 4:
                    base_color = list(colors.to_rgb(cs[row.annotator_name]))
                    for i in range(3):
                        base_color[i] += .3*counts[row.annotator_name]
                        base_color[i] = min(base_color[i], 1)
                    counts[row.annotator_name] += 1
                    plot_kwargs.update(c=tuple(base_color))
            else:
                plot_kwargs.pop('c', None)
            # Plot age trace
            ax.plot(
                np.arange(row.frame_start, row.frame_stop),
                row.age_at_frame, **plot_kwargs)
            # Plot end event
            ax.plot(
                row.frame_stop,
                row.age_at_frame[-1],
                'ro' if row.event_type=='w' else 'kx')

    def _plot_prediction_df(self, ax, df):
        for r, row in df.iterrows():
            ax.plot(
                np.arange(row.frame_start, row.frame_stop),
                row.age_at_frame,
                label=f'prediction ver:{row.cv_model_used_id}',
                c='k',
                alpha=.6,
            )
            # Plot end event
            ax.plot(
                row.frame_stop,
                row.age_at_frame[-1],
                'ro' if row.event_type=='w' else 'kx',
                alpha=.6
            )

class ConfusionMatrix(AnnotationsAndPredictions):
    plot_order = (
        (True, True), (True, False),
        (False, True), (False, False),
    )
    def compare(self, conditions=None, suffixes=('_x', '_y')):
        '''conditions <itterable> containing two dataframes to compare
                default (if None) [self.predictions, self.annotations].
        '''
        if conditions is None:
            conditions = (self.predictions, self.annotations)
            if suffixes == ('_x', '_y'):
                suffixes = ('_predicted', '_annotated')
        self.merged = self._merge(*conditions, suffixes=suffixes)
        ## Remove columns with null values
        self.merged = self.merged.dropna(
            subset=[
            f'bud_cnt{suffixes[0]}',
            f'bud_cnt{suffixes[1]}'
            ]
        )
        return self.merged


    def _merge(self, df1, df2, suffixes=('_x', '_y')):
        ''' I dont know that i need this yet, but just guessing we
            will want to get more advanced with the merge
        '''
        ## These fields should be the same for every row with the same
        ## catcher_id
        merge_on = [
            'catcher_id', 'catcher_failed', 'catcher_name', 'channel',
            'channel_location_x_um', 'channel_location_y_um',
            'experiment', 'media', 'position_number', 'strain']

        merged = pd.merge(
            self._cleanup_columns(df1),
            self._cleanup_columns(df2),
            how='outer',
            on=merge_on,
            suffixes=suffixes)
        return merged

    def _cleanup_columns(self, df):
        ''' Sometimes we dont want all of the column if there is not info in them'''
        for c in df.columns:
            if np.all(df[c].isnull()):
                df = df.drop(c, axis=1)
        return df

    def confusion_matrix_plot(
            self,
            data='bud_cnt',
            x_axis='_annotated',
            y_axis='_predicted',
            groupby=None,
            axes=None,
            control_df=None,
            oneone_line=False,
            **kwargs
            ):
        '''
        Make a "confusion matrix" scatter plot.
        '''
        if axes is None:
            fig, axes = plt.subplots(
                nrows=2,
                ncols=2,
                figsize=(10,10),
                facecolor='w')
            _master_plot = True
        else:
            _master_plot = False
        assert axes.shape == (2, 2), 'We need a 2x2 grid of plots'
        grouped = self.merged.groupby(groupby) \
            if groupby is not None \
            else ((None, self.merged),)
        for label, sdf in grouped:
            for ax, (e_x, e_y) in zip(axes.ravel(), self.plot_order):
                df_to_plot = sdf[
                    (sdf[f'is_death{x_axis}']==e_x) &
                    (sdf[f'is_death{y_axis}']==e_y)
                ]
                self.plot_ax(
                    ax,
                    df_to_plot,
                    label,
                    f'{data}{x_axis}',
                    f'{data}{y_axis}',
                    **kwargs,
                    )
        if control_df is not None:
            for ax, (e_x, e_y) in zip(axes.ravel(), self.plot_order):
                df_to_plot = control_df[
                    (control_df[f'is_death{x_axis}']==e_x) &
                    (control_df[f'is_death{y_axis}']==e_y)
                ]
                self.plot_ax(
                    ax,
                    df_to_plot,
                    'control',
                    f'{data}{x_axis}',
                    f'{data}{y_axis}',
                    color='k',
                    alpha=.3,
                    edgecolors=None
                    )

        if _master_plot:
            self.format_axes(
                axes,
                self.merged,
                f'{data}{x_axis}',
                f'{data}{y_axis}'
                )

        if oneone_line:
            for ax in fig.axes:
                ax.plot(range(50), '--k')

    def plot_ax(self, ax, df, label, x_axis, y_axis, *args, **kwargs):
        ax.scatter(
            x=df[x_axis],
            y=df[y_axis],
            label=label,
            *args,
            **kwargs,
        )
        ax.set_xlabel(x_axis)
        ax.set_ylabel(y_axis)

    def format_axes(self, axes, df, x_axis, y_axis):
        max_val = max(df[x_axis].max(), df[y_axis].max())
        for i, ax in enumerate(axes.ravel()):
            ax.set_xlim(0, max_val)
            ax.set_ylim(0, max_val)
            if i == 1: # This is the plot that typically has the least data
                ax.legend()
            ax.set_title(
                f"{x_axis.split('_')[-1].capitalize()} {'Death' if self.plot_order[i][0] else 'Washout'}"
                f"\n"
                f"{y_axis.split('_')[-1].capitalize()} {'Death' if self.plot_order[i][1] else 'Washout'}"
            )
        plt.tight_layout()

    def run_stats_tests(
            self,
            x_suffix='annotated',
            y_suffix='predicted',
            df=None,
            groupby=None,
            control_df=None
            ):
        df = df if df is not None else self.merged
        return {
            'event_distribution_pval': test_event_type_destribution(
                df,
                f'is_death_{x_suffix}',
                f'is_death_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
            'bud_cnt_error_pval': test_absolute_error(
                df,
                f'bud_cnt_{x_suffix}',
                f'bud_cnt_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
            'frame_stop_error_pval': test_absolute_error(
                df,
                f'frame_stop_{x_suffix}',
                f'frame_stop_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
            'event_agreement_pval': test_event_agreement_frequency(
                df,
                f'is_death_{x_suffix}',
                f'is_death_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
            'bud_cnt_error': get_absolute_error(
                df,
                f'bud_cnt_{x_suffix}',
                f'bud_cnt_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
            'frame_stop_error': get_absolute_error(
                df,
                f'frame_stop_{x_suffix}',
                f'frame_stop_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
            'event_agreement': get_event_agreement_frequency(
                df,
                f'is_death_{x_suffix}',
                f'is_death_{y_suffix}',
                groupby=groupby,
                control_df=control_df,
            ),
        }


def test_event_type_destribution(
        df, # <- pandas dataframe to run test on
        x, # <- column label
        y, # <- column label
        groupby=None, # <- columns <str>|<list> to group by
        control_df=None, # <- label to use as control in tests
        ):
    '''
    Test if the distribution on the confusion matrix is any different between
    conditions
    '''
    control_df = df if control_df is None else control_df
    f_exp = np.asarray([
        control_df[control_df[x] & control_df[y]].shape[0],
        control_df[control_df[x] & ~control_df[y]].shape[0],
        control_df[~control_df[x] & control_df[y]].shape[0],
        control_df[~control_df[x] & ~control_df[y]].shape[0],
    ]) + 0.01 ## Add a psuedo count
    grouped = df.groupby(groupby) \
        if groupby is not None \
        else ((None, df),)
    p_vals = {}
    for label, sdf in grouped:
        f_obs =  np.asarray([
            sdf[sdf[x] & sdf[y]].shape[0],
            sdf[sdf[x] & ~sdf[y]].shape[0],
            sdf[~sdf[x] & sdf[y]].shape[0],
            sdf[~sdf[x] & ~sdf[y]].shape[0],
        ])
        test_result = chi2_contingency(np.array([f_obs, f_exp]))[1]
        p_vals.update({label:test_result})
    return p_vals

def test_absolute_error(
        df, # <- pandas dataframe to run test on
        x, # <- column label
        y, # <- column label
        groupby=None, # <- columns <str>|<list> to group by
        control_df=None, # <- label to use as control in tests
    ):
    '''
    Test if the absolute error is any different between conditions
    '''
    control_df = df if control_df is None else control_df
    expected = calculate_absolute_error(control_df[x], control_df[y])
    grouped = df.groupby(groupby) \
        if groupby is not None \
        else ((None, df),)
    p_vals = {}
    for label, sdf in grouped:
        observed = calculate_absolute_error(sdf[x], sdf[y])
        p_vals.update({label:ttest_ind(expected, observed).pvalue})
    return p_vals

def get_absolute_error(
        df, # <- pandas dataframe to run test on
        x, # <- column label
        y, # <- column label
        groupby=None, # <- columns <str>|<list> to group by
        control_df=None, # <- label to use as control in tests
    ):
    '''
    Get absolute error between conditions
    '''
    control_df = df if control_df is None else control_df
    expected = calculate_absolute_error(control_df[x], control_df[y])
    grouped = df.groupby(groupby) \
        if groupby is not None \
        else ((None, df),)
    observations = {}
    for label, sdf in grouped:
        observed = calculate_absolute_error(sdf[x], sdf[y]).mean()
        observations.update({label: observed})
    return observations

def test_event_agreement_frequency(
        df, # <- pandas dataframe to run test on
        x, # <- column label
        y, # <- column label
        groupby=None, # <- columns <str>|<list> to group by
        control_df=None, # <- label to use as control in tests
        ):
    '''
    Test if event agreement frequency is different between conditions
    '''
    control_df = df if control_df is None else control_df
    f_exp = (
        (control_df[x] == control_df[y]).sum(),
        (control_df[x] != control_df[y]).sum(),
    )
    grouped = df.groupby(groupby) \
        if groupby is not None \
        else ((None, df),)
    p_vals = {}
    for label, sdf in grouped:
        f_obs = (
            (sdf[x] == sdf[y]).sum(),
            (sdf[x] != sdf[y]).sum(),
        )
        test_result = chi2_contingency(np.array([f_obs, f_exp]))[1]
        p_vals.update({label:test_result})
    return p_vals

def get_event_agreement_frequency(
        df, # <- pandas dataframe to run test on
        x, # <- column label
        y, # <- column label
        groupby=None, # <- columns <str>|<list> to group by
        control_df=None, # <- label to use as control in tests
        ):
    '''
    Get event agreement frequency between conditions
    '''
    control_df = df if control_df is None else control_df
    f_exp = (
        (control_df[x] == control_df[y]).sum(),
        (control_df[x] != control_df[y]).sum(),
    )
    grouped = df.groupby(groupby) \
        if groupby is not None \
        else ((None, df),)
    observations = {}
    for label, sdf in grouped:
        f_obs = (
            (sdf[x] == sdf[y]).sum(),
            (sdf[x] != sdf[y]).sum(),
        )
        observations.update({label:f_obs[0]/sum(f_obs)})
    return observations

def mean_absolute_error(y_true, y_pred):
    return np.mean(calculate_absolute_error(y_true, y_pred))

def calculate_absolute_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return abs(y_true - y_pred)

def calculate_ci(array, lower=2.5, upper=97.5, nloops=1000):
    to_calc = [np.mean(np.random.choice(array, size=array.shape)) for i in range(nloops)]
    return (np.percentile(to_calc, lower), np.percentile(to_calc, upper))

def get_processed_annotation(*args, **kwargs):
    ''' Collection annotations that match filters (args and kwargs)'''



