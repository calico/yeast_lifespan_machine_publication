import json
import os
import random
import re
import sys

import matplotlib.pyplot as plt
from matplotlib import colors
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.stats import chi2_contingency
from scipy.stats import ttest_ind
import pandas as pd

import yeast_lifespan_machine as ylm
ylm_db = ylm.db

class Lifespan(object):
    def __init__(self, data='', start=0, stop=0, score=9, name=None, catcher_id=None):
        self.data = data
        self.as_string = self.data
        self.frame_start = start
        self.frame_stop = stop
        self.score = score
        self.name=name
        self.catcher_id = catcher_id

    @property
    def bud_cnt(self):
        return self.data.count('b')

    @property
    def event_type(self, y_is_death=True):
        try:
            if self.data[-1] in ['w', 'x']:
                return self.data[-1]
            elif self.data[-1] == 'y':
                if y_is_death:
                    return 'x'
                else:
                    return 'w'
            else:
                return 'w'
        except:
            return 'w'

    def __str__(self, empty_character='|'):
        return self.as_string.replace(' ', empty_character)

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

class MovieAnnotation(object):
    DEFAULT_LIFESPAN_PATTERN = 'n?[\ b]+[w|x|y]?'
    def __init__(self, annotation_obj):
        self.name = f'{annotation_obj.catcher.experiment.name}-{annotation_obj.catcher.name}'
        self.catcher_id = annotation_obj.catcher.id
        try:
            self.annotation_data = json.loads(annotation_obj.data)
        except json.JSONDecodeError:
            print(annotation_obj.data)
            raise ValueError
        try:
            confidence_scores = []
            for f in json.loads(annotation_obj.confidence_scores):
                if f:
                    confidence_scores.append([int(item) for item in f])
                else:
                    confidence_scores.append([0])
            self.confidence_scores = confidence_scores
        except:
            self.confidence_scores = None
        try:
            self.time_taken = json.loads(annotation_obj.time_taken)
        except:
            self.time_taken = None
        try:
            self.frame_counts = json.loads(annotation_obj.frame_counts)
        except:
            self.frame_counts = None
        if isinstance(self.annotation_data, list):
            self.annotation_data = ''.join([e if e else ' ' for e in self.annotation_data])
        self.lifespans = []
        self.parse_lifespans()
        if len(self.annotation_data) != len(self.confidence_scores):
            print(len(self.annotation_data), self.annotation_data)
            print(len(self.confidence_scores), self.confidence_scores)
            raise

    def parse_lifespans(self, pattern=None):
        if pattern is None:
            pattern = MovieAnnotation.DEFAULT_LIFESPAN_PATTERN
        for match in return_matches(self.annotation_data, pattern):
            match_text, start, stop = match
            try:
                confidence = max(self.confidence_scores[stop-1:stop][0])
            except:
                print(self.name)
                print(start, stop, f'{repr(match_text)}')
                print(self.confidence_scores)
                print("Unable to parse annotation. Delete or fix it.")
                raise
            if confidence == 0 or confidence=='':
                confidence = 9
            confidence = min(9, confidence)
            lifespan = Lifespan(match_text, start=start, stop=stop,
                                name=self.name, catcher_id=self.catcher_id,
                                score=int(confidence))
            if lifespan.bud_cnt:
                self.lifespans.append(lifespan)

class LifeSpanConfusionMatrix(object):
    def __init__(self, experiment_name=None, annotator=None, filters=None,
                 exclude_filters=None, label=''):
        self.exclude_filters = exclude_filters
        if self.exclude_filters is None:
            self.exclude_filters = {}
        if filters is None:
            self.filters = {}
        else:
            self.filters = filters
        if not isinstance(self.filters, dict):
            raise ValueError('filters should be a <dict>')
        if experiment_name is not None:
            self.filters.update(catcher__experiment__name=experiment_name)
        if annotator is not None:
            if isinstance(annotator, str):
                self.filters.update(annotator__name=annotator)
                self.annotator_name = annotator
            elif isinstance(annotator, ylm_db.models.Annotator):
                self.filters.update(annotator=annotator)
                self.annotator_name = annotator.name
            else:
                raise ValueError(
                    'Incorrect type for annotator ({type(annotator)})')
        else:
            self.annotator_name = None
        self.label = label
        self.compare()

    def compare(self, debug=False):
        annotations = ylm_db.models.ManualAnnotation.objects.filter(
            **self.filters)
        annotations = annotations.exclude(**self.exclude_filters)
        print(f'Found {len(annotations)} that matches {self.filters}')
        self.comparisons = {}
        for event_type in ['xx', 'xw', 'ww', 'wx']:
            self.comparisons[event_type]={'human':[], 'computer':[]}
        annotations = list(set(annotations))
        for i, a in enumerate(annotations):
            if debug and i>20:
                break
            try:
                m = MovieAnnotation(a)
            except ValueError:
                continue
            possible_predictions = ylm_db.models.LifespanPrediction.objects.filter(
                catcher=a.catcher).all()
            if len(possible_predictions)==0:
                continue
            chosen_prediction = self.prediction_chooser(possible_predictions)
            if m.lifespans:
                chosen_annotation = self.annotation_chooser(m)
            else:
                chosen_annotation = Lifespan()
            events = {'wx': 'x', 'w':'w', 'x':'x'}
            event_type = (
                f'{chosen_annotation.event_type}'
                f'{events[chosen_prediction.event_type]}')
            if chosen_annotation.bud_cnt == 0:
                continue
            if chosen_prediction.bud_cnt == 0:
                continue
            self.comparisons[event_type]['human'].append(
                chosen_annotation)
            self.comparisons[event_type]['computer'].append(
                chosen_prediction)

    def prediction_chooser(self, possible_predictions):
        return max(possible_predictions, key=lambda p: p.score)

    def annotation_chooser(self, movie_annotation):
        return max(movie_annotation.lifespans, key=lambda l: l.bud_cnt)

    def mean_absolute_error(self, m1, m2):
        mae = np.mean([abs(a-b) for a, b in zip(m1, m2)])
        return mae

    def mean_percent_error(self, m1, m2):
        return np.mean((a-b)/(a+b)/2 for a, b in zip(m1, m2))

    def plot_bud_cnt_scatter(self, event_type=None, ax=None, max_value=60,
                             main=True, vary_alpha=True, vary_size=True,
                             **kwargs):
        '''
            event_type ['xx', 'xw', 'wx', 'ww']
        '''
        comps = self._get_comps(event_type=event_type)
        if ax is None:
            fig, ax = plt.subplots()
        args = kwargs
        args.update(
            x=[h.bud_cnt for h in comps['human']],
            y=[h.bud_cnt for h in comps['computer']],
            label=self.label)
        if main:
            ax.text(5, 55, f"mae: {self.mean_absolute_error(args['x'], args['y']):.2f}")
        if self.annotator_name is not None:
            args.update(label=self.annotator_name)
        if vary_size:
            args.update(
                s=[[2**(a.score/2) for a in comps['human']]])
        if vary_alpha:
            color = args.pop('c', None)
            if color is None:
                p = ax.plot(-1, -1) ## plot point that won't be used
                color = p[0].get_color()
            rgb = colors.to_rgba(color)
            if len(rgb) > 3:
                rgb = rgb[:-1]
            args.update(c=[rgb+(p.score,) for p in comps['computer']])
        import pprint
        ax.scatter(**args)
        ax.plot([0, max_value], [0, max_value], c='k', alpha=.2, linestyle=':')
        ax.set_ylim((0, max_value))
        ax.set_xlim((0, max_value))
        counts = len(comps['human'])
        total = len(self._get_comps()['human'])
        ax.set_ylabel('Computer `bud_cnt`')
        ax.set_xlabel('Human `bud_cnt`')
        if main:
            if total > 0:
                ax.text(max_value//2, max_value-5,
                        f'{counts/total*100:.2f}% - {counts} of {total}')

    def plot_score_scatter(self, event_type=None, ax=None, **kwargs):
        if ax is None:
            fig, ax = plt.subplots()
        args = kwargs
        comps = self._get_comps(event_type=event_type)
        args.update(
            x=[h.score/10+random.random()/10*random.choice([1, -1])
               for h in comps['human']],
            y=[c.score for c in comps['computer']])
        ax.set_ylim((0, 1))
        ax.set_xlim((0, 1))
        ax.scatter(**args)

    def plot_score_violins(self, event_type=None, ax=None, **kwargs):
        if ax is None:
            fig, ax = plt.subplots()
        comps = self._get_comps(event_type=event_type)
        data = [
            [h.score/9 for h in comps['human']],
            [c.score for c in comps['computer']]]
        pos = (1, 2)
        ax.set_xticks(pos)
        ax.set_xticklabels(['Human Score', 'Computer_Score'])
        ax.violinplot(data, **kwargs)
        ax.set_ylim((0, 1.5))

    def _get_comps(self, event_type=None):
        if event_type is None:
            comps = {}
            for e in ['xx', 'xw', 'wx', 'ww']:
                for u in ['human', 'computer']:
                    if u not in comps:
                        comps[u] = []
                    comps[u] += self.comparisons[e][u]
        else:
            comps = self.comparisons[event_type]
        return comps

    def get_comparison_as_df(self):
        '''
        Return a dataframe of comparing the predictions to the annotations.

        Dataframe will have columns:
            `experiment`,
            `catcher_id`,
            `catcher_name`,
            `human_bud_cnt`,
            `human_event_type`,
            `human_frame_start`,
            `human_frame_stop`,
            `computer_bud_cnt`,
            `computer_event_type`,
            `computer_frame_start`,
            `computer_frame_stop`,

        We did our best to match the "correct" annotation to the correct prediction,
        however there is not guarantee that this was accurate. Be careful!

        '''
        df = []
        for event_type in self.comparisons.keys():
            h = [
                {
                    'human_bud_cnt': lifespan.bud_cnt,
                    'human_event_type': lifespan.event_type,
                    'human_frame_start': lifespan.frame_start,
                    'human_frame_stop': lifespan.frame_stop,

                }
                for lifespan in self.comparisons[event_type]['human']
            ]
            c = [
                {
                    'computer_bud_cnt': lifespan.bud_cnt,
                    'computer_event_type': lifespan.event_type,
                    'experiment': lifespan.catcher.experiment,
                    'catcher_id': lifespan.catcher_id,
                    'catcher_name': lifespan.catcher.name,
                    'computer_frame_start': lifespan.frame_start,
                    'computer_frame_stop': lifespan.frame_stop,
                }
                for lifespan in self.comparisons[event_type]['computer']
            ]
            df += [dict(**h_, **c_) for h_, c_ in zip(h, c)]
        df = pd.DataFrame(df)
        if df.empty:
            raise UserWarning('No comparisons to return!')
        return df.set_index('catcher_id')

    def plot_confusion_matrix(self, plot_type='bud_cnt', axes=None):
        if axes is None:
            main = True
            fig = plt.figure(figsize=(10, 10))
            rows, cols = 2, 2
            gs = gridspec.GridSpec(rows, cols, figure=fig)
            axes = {}
            for i, event_type in enumerate(['xx', 'wx', 'xw', 'ww']):
                r, c = i//cols, i%cols
                axes[event_type] = plt.Subplot(fig, gs[r, c])
                fig.add_subplot(axes[event_type])
        else:
            main = False
        for event_type, ax in axes.items():
            if plot_type=='bud_cnt':
                self.plot_bud_cnt_scatter(event_type=event_type, ax=ax,
                                          main=main)
            elif plot_type=='score_scatter':
                self.plot_score_scatter(event_type=event_type, ax=ax)
            elif plot_type=='score_violin':
                self.plot_score_violins(event_type=event_type, ax=ax)
            if event_type == 'xx':
                ax.set_title('Human Called Death',
                             weight='bold', fontsize=14)
                ax.set_ylabel('Computer Called Death',
                              weight='bold', fontsize=14)
            elif event_type == 'wx':
                ax.set_title('Human Called Washout',
                             weight='bold', fontsize=14)
            elif event_type == 'xw':
                ax.set_ylabel('Computer Called Washout',
                              weight='bold', fontsize=14)

class MultiScorerConfusionMatrix(object):
    def __init__(self, experiment_name=None, filters=None, exclude_filters=None):
        if filters is None:
            self.filters = {}
        else:
            self.filters = filters
        if not isinstance(self.filters, dict):
            raise ValueError('filters should be a <dict>')
        if experiment_name is not None:
            self.filters.update(catcher__experiment__name=experiment_name)
        annotations = ylm_db.models.ManualAnnotation.objects.filter(
            **self.filters)
        if exclude_filters is not None:
            annotations.exclude(**exclude_filters)
        annotators = list(set(ylm_db.models.Annotator.objects.filter(
            manualannotation__in=annotations)))
        self.annotator_matrices = []
        for annotator in annotators:
            x = LifeSpanConfusionMatrix(annotator=annotator,
                                        filters=self.filters,
                                        exclude_filters=exclude_filters)
            x.compare()
            self.annotator_matrices.append(x)

    def plot_confusion_matrix(self, plot_type='bud_cnt', axes=None):
        if axes is None:
            main=True
            fig = plt.figure(figsize=(10, 10))
            rows, cols = 2, 2
            gs = gridspec.GridSpec(rows, cols, figure=fig)
            axes = {}
            for i, event_type in enumerate(['xx', 'wx', 'xw', 'ww']):
                r, c = i//cols, i%cols
                axes[event_type] = plt.Subplot(fig, gs[r, c])
                fig.add_subplot(axes[event_type])
        else:
            main = False
        for matrix in self.annotator_matrices:
            matrix.plot_confusion_matrix(plot_type=plot_type, axes=axes)
        if main:
            totals = self.get_total_counts()
            total_sum = sum([v for v in totals.values()])
            for event_type in ['xx', 'wx', 'xw', 'ww']:
                axes[event_type].text(
                    60//2, 60-5,
                    f'{totals[event_type]/total_sum*100:.2f}%'
                    f' - {totals[event_type]} of {total_sum}')
        legend = axes['ww'].legend()
        for label_obj in legend.legendHandles:
            label_obj._sizes = [75]
        plt.tight_layout()

    def get_total_counts(self):
        total = {}
        for event_type in ['ww', 'wx', 'xw', 'xx']:
            total[event_type] = 0
            for matrix in self.annotator_matrices:
                total[event_type] += len(
                    matrix.comparisons[event_type]['human'])
        return total

EVENT_TYPES = ['xx', 'wx', 'xw', 'ww']

def compare_confusion_matrix(matrixes, plot_control=True):
    matrixes = list(matrixes)
    fig = plt.figure(figsize=(15, 10))
    rows, cols = 2, 2
    gs = gridspec.GridSpec(rows, cols, figure=fig)
    axes = {}
    for i, event_type in enumerate(EVENT_TYPES):
        r, c = i//cols, i%cols
        axes[event_type] = plt.Subplot(fig, gs[r, c])
        fig.add_subplot(axes[event_type])
    for n, cm in enumerate(matrixes):
        if n != 0 or plot_control:
            cm.plot_confusion_matrix(axes=axes)
            add_frequency_of_event_type(cm, axes, n=n)
            add_mpe(cm, axes, n=n)
    if not plot_control:
        add_frequency_of_event_type(matrixes[0], axes, n=0, c='k')
        add_mpe(cm, axes, n=0, c='k')
    handles, labels = axes['xx'].get_legend_handles_labels()
    legend = axes['ww'].legend(
        handles, labels, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    for label_obj in legend.legendHandles:
        label_obj._sizes = [75]
    plt.tight_layout()
    print_formatted_test_results(matrixes)

def add_frequency_of_event_type(cm, axes, n=0, c=None):
    freqs = [len(cm.comparisons[e]['human']) for e in EVENT_TYPES]
    if c is None:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        c = colors[n]
    for en, e in enumerate(EVENT_TYPES):
        ax = axes[e]
        counts = freqs[en]
        total = sum(freqs)
        if n == 0:
            x = ax.get_xlim()[0]+1#ax.get_xlim()[1]//2 - 5
            y = ax.get_ylim()[1] - 2.5 * (n+1)
            ax.text(x, y, 'Fraction of events:', fontsize=(10), weight='bold')
        x = ax.get_xlim()[0]+1#ax.get_xlim()[1]//2 - 5
        y = ax.get_ylim()[1] - 2.5 * (n+2)
        ax.text(x, y, f'>{counts/total*100:.2f}% - {counts} of {total}',
                color=c, fontsize=(10), weight='bold')

def add_mpe(cm, axes, n=0, c=None):
    if c is None:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        c = colors[n]
    for en, e in enumerate(EVENT_TYPES):
        ax = axes[e]
        comps = cm._get_comps(e)
        x = [event.bud_cnt for event in cm._get_comps(e)['human']]
        y = [event.bud_cnt for event in cm._get_comps(e)['computer']]
        mpe = mean_absolute_error(y, x)
        ci = calculate_ci(calculate_absolute_error(y, x))
        if n == 0:
            x = ax.get_xlim()[0]+20 #ax.get_xlim()[1]//2 - 5
            y = ax.get_ylim()[1] - 2.5 * (n+1)
            # x = ax.get_xlim()[1]-15
            # y = ax.get_ylim()[0] - 2.5 * (n) + 15
            ax.text(x, y, f'Mean Absolute Error:', fontsize=(10), weight='bold')
        x = ax.get_xlim()[0]+20 #ax.get_xlim()[1]//2 - 5
        y = ax.get_ylim()[1] - 2.5 * (n+2)
        ax.text(x, y, f'> {mpe:5.2f} ({ci[0]:.2f} - {ci[1]:.2f})',
                color=c, fontsize=(10), weight='bold')

def print_formatted_test_results(matrixes):
    print('Event Calling Accuracy:')
    for n, pval in enumerate(test_event_agreement_frequency(matrixes)):
        print(f'   <test: {n+1}> - p:{pval:.2E}')
    print('Event Distribution:')
    for n, pval in enumerate(test_event_type_destribution(matrixes)):
        print(f'   <test: {n+1}> - p:{pval:>5.2E}')
    print('Mean Absolute Error of "True Positives" (death/death):')
    for n, pval in enumerate(test_absolute_error(matrixes)):
        print(f'   <test: {n+1}> - p:{pval:>5.2E}')


def test_event_type_destribution(matrixes):
    f_exp = [len(matrixes[0].comparisons[e]['human']) for e in EVENT_TYPES]
    p_vals = []
    for matrix in matrixes[1:]:
        f_obs = [len(matrix.comparisons[e]['human']) for e in EVENT_TYPES]
        p_vals.append(chi2_contingency(np.array([f_obs, f_exp]))[1])
    return p_vals

def test_absolute_error(matrixes):
    expected = calculate_absolute_error(
        [e.bud_cnt for e in matrixes[0]._get_comps('xx')['human']],
        [e.bud_cnt for e in matrixes[0]._get_comps('xx')['computer']])
    p_vals = []
    for matrix in matrixes[1:]:
        observed = calculate_absolute_error(
            [e.bud_cnt for e in matrix._get_comps('xx')['human']],
            [e.bud_cnt for e in matrix._get_comps('xx')['computer']])
        p_vals.append(ttest_ind(expected, observed).pvalue)
    return p_vals

def test_event_agreement_frequency(matrixes):
    f_exp = sum_by_agreement(
        [len(matrixes[0].comparisons[e]['human']) for e in EVENT_TYPES])
    p_vals = []
    for matrix in matrixes[1:]:
        f_obs = sum_by_agreement(
            [len(matrix.comparisons[e]['human']) for e in EVENT_TYPES])
        p_vals.append(chi2_contingency(np.array([f_obs, f_exp]))[1])
    return p_vals

def sum_by_agreement(frequencies, event_types=None):
    if event_types is None:
        event_types = EVENT_TYPES
    agree, disagree = 0, 0
    for en, e in enumerate(event_types):
        if e[0] == e[1]:
            agree += frequencies[en]
        else:
            disagree += frequencies[en]
    return (agree, disagree)

def mean_absolute_error(y_true, y_pred):
    return np.mean(calculate_absolute_error(y_true, y_pred))

def calculate_absolute_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return abs(y_true - y_pred)

def calculate_ci(array, lower=2.5, upper=97.5, nloops=1000):
    to_calc = [np.mean(np.random.choice(array, size=array.shape)) for i in range(nloops)]
    return (np.percentile(to_calc, lower), np.percentile(to_calc, upper))

if __name__ == '__main__':
    # comps = LifeSpanConfusionMatrix(experiment_name='20190222_BarSeqMutants2')
    # comps.compare(debug=True)
    # # comps.plot_bud_cnt_scatter(c='k')
    # # comps.plot_score_scatter(c='k')
    # # comps.plot_score_violins()
    # comps.plot_confusion_matrix()
    multi_comps = MultiScorerConfusionMatrix(
        experiment_name='20190222_BarSeqMutants2')
    multi_comps.plot_confusion_matrix()
    plt.show()
