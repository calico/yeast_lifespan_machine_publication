import json
import os

import pandas as pd
import numpy as np
from django.db.models import Q

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.analysis import plotting_tools
from yeast_lifespan_machine.utils import metadata_entry

DEFAULT_REPORT_DIR = config.CONFIG.get('LIFESPAN_RECORDS_DIR')

def create_experiment_lifespan_report(experiment_name):
    lifespan_df = plotting_tools.get_results_as_df(
        # Filter on scores greater than .5 (high quality) or -1 (no event)
        Q(score__gte=.50)|Q(score__lt=0),
        # Excluded channel and/or specific catchers that have been marked
        # as "failed":
        catcher__failed=False,
        # Get all predictions from catcher from experiment with name:
        catcher__experiment__name=experiment_name,
    )
    lifespan_df = plotting_tools.filter_by_best(lifespan_df)
    md_df = lifespan_df[['experiment', 'channel', 'strain', 'media']].drop_duplicates()
    ########################################################################
    ## Add the strain genotypes used in the experiment #####################
    ########################################################################
    strain_df = pd.DataFrame(
        ylm.db.models.Strain.objects.filter(
            name__in=md_df['strain'].unique().tolist()
        ).values('name', 'genotype_string')
    ).rename(columns={'name': 'strain', 'genotype_string': 'strain_genotype'})
    md_df = md_df.merge(strain_df, on='strain', how='left')
    #########################################################################
    ## Calculate median lifespans ###########################################
    #########################################################################
    groupby = ['experiment', 'channel', 'processor_version', 'cv_model_used_version']
    lifespan_rls = plotting_tools.calculate_median_lifespans(lifespan_df, metric='bud_cnt', groupby=groupby)
    lifespan_tls = plotting_tools.calculate_median_lifespans(lifespan_df, metric='tls', groupby=groupby)
    lifespan_merged = pd.merge(lifespan_rls, lifespan_tls, on=groupby, suffixes=('_rls', '_tls'))
    #########################################################################
    ## Add number of cells analyzed #########################################
    #########################################################################
    summary_stats = lifespan_df.groupby(groupby)['event_type'].value_counts().unstack(fill_value=0)
    summary_stats = summary_stats.rename(
        columns={
            'e': 'no_event',
            'x': 'death_event',
            'w': 'washout_event',
            'wx': 'simultaneous_event',
        }
    )
    summary_stats['total_events'] = summary_stats.sum(axis=1)
    summary_stats = summary_stats.reset_index()
    lifespan_merged = lifespan_merged.merge(summary_stats, on=groupby, how='outer')
    #########################################################################
    ## Add and sort columns #################################################
    #########################################################################
    lifespan_merged = lifespan_merged.merge(md_df, on=['experiment', 'channel'], how='left').sort_values('channel')
    channel_qc = pd.DataFrame(
        ylm.db.models.ChannelLayout.objects.filter(
            device_layout__experiment__name=experiment_name
        ).values('channel_number', 'failed')
    ).rename(columns={'channel_number': 'channel', 'failed': 'channel_failed'})
    lifespan_merged = lifespan_merged.merge(channel_qc, on=['channel'], how='left')
    order = ['experiment', 'channel', 'processor_version', 'cv_model_used_version', 'strain', 'media',]
    lifespan_merged = lifespan_merged[order + [c for c in lifespan_merged.columns if c not in order]]
    return lifespan_merged

def create_experiment_reports(report_directory=DEFAULT_REPORT_DIR, experiment_names=None):
    """Generate meddian lifespans reports for multiple experiments and save them as JSON files.

    Args:
        report_directory (str): Directory to save the metadata reports.
        experiment_names (list, optional): List of experiment names to generate reports for.
            If None, reports for all experiments will be generated.
            If not None, should be a list of strings.
                Experiments in the list that do not exist will be skipped even if the metadata report already exists.
    """
    if experiment_names is None:
        experiment_names = [
            e.name for e in ylm.db.models.ExperimentConfig.objects.all()
        ]
        existing_reports = os.listdir(report_directory)
        experiment_names = [
            name for name in experiment_names
            if f"{name}_metadata_report.csv" not in existing_reports
        ]
        ## Load the "blacklist" of experiments that should be skipped
        blacklist_path = os.path.join(report_directory, 'lifespan_report_blacklist.txt')
        if os.path.exists(blacklist_path):
            with open(blacklist_path, 'r') as f:
                blacklist = f.read().splitlines()
            experiment_names = [
                name for name in experiment_names
                if name not in blacklist
            ]

    count = 0
    failed_experiments = []
    for experiment_name in experiment_names:
        try:
            md_df = create_experiment_lifespan_report(experiment_name)
            report_path = f"{report_directory}/{experiment_name}_lifespan_report.json"
            md_df.to_json(report_path, orient='records', indent=4)
            print(f"Saved lifespan report for experiment {experiment_name} to {report_path}")

        except Exception as e:
            print(f"Error generating report for experiment {experiment_name}: {e}")
            failed_experiments.append(experiment_name)
        else:
            count += 1
    print(f"Generated reports for {count} experiments.")
    if failed_experiments:
        print(f"Failed to generate reports for the following experiments: {failed_experiments}")
        ## write these files to a list so that they can be added to the blacklist if we want
        failed_experiments_gray_list_path = os.path.join(report_directory, 'lifespan_report_failed_experiments.txt')
        with open(failed_experiments_gray_list_path, 'w') as f:
            for exp_name in failed_experiments:
                f.write(f"{exp_name}\n")

if __name__ == "__main__":
    ylm.db.connect()
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate a lifespan report for yeast lifespan experiments."
    )
    parser.add_argument(
        "--report_directory",
        type=str,
        help="Directory to save the lifespan report.",
        default=DEFAULT_REPORT_DIR,
    )
    parser.add_argument(
        "--test",
        help="Flag to indicate if this is a test run.",
        default=False,
        ## Store True
        action="store_true"
    )
    parser.add_argument(
        "--experiment_names",
        nargs='+',
        help="List of experiment names to generate reports for. If not provided, reports for all experiments will be generated.",
        default=None, 
    )
    args = parser.parse_args()
    if args.test:
        print("Running in test mode.")
        test_experiment_name = "20251028_hac1"
        md = create_experiment_lifespan_report(test_experiment_name)
        md_json = md.to_json(orient='records')
        md = json.loads(md_json)
        print(json.dumps(md, indent=4))
        exit()
    ## Generate report for actual experiment
    create_experiment_reports(args.report_directory, args.experiment_names)

