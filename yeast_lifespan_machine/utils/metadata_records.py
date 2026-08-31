import json
import os

import pandas as pd
import numpy as np

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.utils import metadata_entry

DEFAULT_REPORT_DIR = config.CONFIG.get('METADATA_REPORTS_DIR')

def create_experiment_report(experiment_name):
    e = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    md_df = metadata_entry.check_metadata(experiment_name).reset_index()
    md_df = md_df.assign(user=f'{e.owner_email}@calicolabs.com')
    # try to parse the data from the YYYYMMDD format
    date = experiment_name.split('_')[0]
    try:
        date = pd.to_datetime(date, format='%Y%m%d')
        date = date.strftime('%Y-%m-%d')
    except ValueError:
        date = 'unknown'
    md_df = md_df.assign(experiment_date=date)
    ## Add the scope that this was acquired on as a column
    md_df = md_df.assign(experiment_scope=e.scope.name)
    ## Add the microfluidic device id
    try:
        md_df = md_df.assign(microfluidic_device_id=e.microfluidic_chip.name)
    except AttributeError:
        md_df = md_df.assign(microfluidic_device_id=None)
    #######################################################################
    ## Add the strain genotypes used in the experiment #####################
    ########################################################################
    strain_df = pd.DataFrame(
        ylm.db.models.Strain.objects.filter(
            name__in=md_df['strain'].unique().tolist()
        ).values('name', 'genotype_string')
    ).rename(columns={'name': 'strain', 'genotype_string': 'strain_genotype'})
    md_df = md_df.merge(strain_df, on='strain', how='left')
    ########################################################################
    ## Add the channels that were images ###################################
    ########################################################################
    channel_names = [c[1] for c in e.get_img_names()]
    img_to_bool = e.get_img_to_bool()
    num_channels = img_to_bool.shape[0] // 9
    img_to_bool = img_to_bool.reshape(num_channels, 9, *img_to_bool.shape[1:])
    img_to_bool = img_to_bool.max(axis=(1, 2, 4))
    channels = pd.DataFrame(
        [
            {
                'channel_number': ch+1,
                'imaged_channels': [
                    channel_names[i] for i, imaged in enumerate(img_bool) if imaged
                ]
            }
            for ch, img_bool in enumerate(img_to_bool)
        ]
    )
    md_df = md_df.merge(channels, on='channel_number', how='left')
    return md_df

def create_experiment_reports(report_directory=DEFAULT_REPORT_DIR, experiment_names=None):
    """Generate metadata reports for multiple experiments and save them as JSON files.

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
        blacklist_path = os.path.join(report_directory, 'metadata_report_blacklist.txt')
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
            md_df = create_experiment_report(experiment_name)
            report_path = f"{report_directory}/{experiment_name}_metadata_report.json"
            md_df.to_json(report_path, orient='records', indent=4)
            print(f"Saved metadata report for experiment {experiment_name} to {report_path}")

        except Exception as e:
            print(f"Error generating report for experiment {experiment_name}: {e}")
            failed_experiments.append(experiment_name)
        else:
            count += 1
    print(f"Generated reports for {count} experiments.")
    if failed_experiments:
        print(f"Failed to generate reports for the following experiments: {failed_experiments}")
        ## write these files to a list so that they can be added to the blacklist if we want
        failed_experiments_gray_list_path = os.path.join(report_directory, 'metadata_report_failed_experiments.txt')
        with open(failed_experiments_gray_list_path, 'w') as f:
            for exp_name in failed_experiments:
                f.write(f"{exp_name}\n")

if __name__ == "__main__":
    ylm.db.connect()
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate a metadata report for yeast lifespan experiments."
    )
    parser.add_argument(
        "--report_directory",
        type=str,
        help="Directory to save the metadata report.",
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
        md = create_experiment_report(test_experiment_name)
        md_json = md.to_json(orient='records')
        md = json.loads(md_json)
        print(json.dumps(md, indent=4))
        exit()
    ## Generate report for actual experiment
    create_experiment_reports(args.report_directory, args.experiment_names)

