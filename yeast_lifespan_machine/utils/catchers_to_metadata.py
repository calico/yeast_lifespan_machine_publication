import os

import numpy as np
import pandas as pd

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import metadata_entry


import re
import json


EXPERIMENT_NAME_REGEX = (
    r'^(\S+)' # experiment name and possibly version
    r'_Pos(\d{2,3})' # position index
    r'_x(\d{4})_y(\d{4})' # x and y coordinates
    r'_z([-\d]+)_c([-\d]+)_t(\d{4}-\d{4})' # z, c, and t indices
)

def parse_name(name):
    (
        experiment_version, 
        pos_idx, 
        x_coord, 
        y_coord,
        z_idxs,
        c_idxs,
        t_idxs,
    ) = re.search(EXPERIMENT_NAME_REGEX, name).groups()
    VERSION_REGEX = r'(_v\d+)$'
    v_found = re.search(VERSION_REGEX, experiment_version)
    if v_found:
        version = int(v_found.groups()[0][2:])
        experiment = experiment_version.replace(v_found.groups()[0], '')
    else:
        experiment = experiment_version
        version = None

    pos_idx = int(pos_idx)
    x_coord = int(x_coord)
    y_coord = int(y_coord)
    z_idxs = list(map(int, z_idxs.split('-')))
    c_idxs = list(map(int, c_idxs.split('-'))) 

    data_dict = dict(
        experiment=experiment,
        processor_version_id=version,
        pos_idx=pos_idx,
        channel_number=pos_idx//9 + 1,
        z_idxs=json.dumps(z_idxs),
        c_idxs=json.dumps(c_idxs),
        t_idxs=t_idxs,
        x_coord=x_coord,
        y_coord=y_coord,
    )
    return data_dict

def generate_db_name_from_row(row):
    """
    Generate a database name from a row of metadata.
    
    Parameters
    ----------
    row : pd.Series
        A row of metadata containing the necessary fields.
    
    Returns
    -------
    str
        The generated database name.
    """
    return (
        row['experiment'] 
        + f'_v{row["processor_version_id"]}'
        + f'_Pos{row["pos_idx"]:03d}'
        + f'_x{row["x_coord"]:04d}'
        + f'_y{row["y_coord"]:04d}'
    )



def get_metadata_for_catchers(catchers: list[dict]) -> list[dict]:
    """
    Efficiently enriches a list of catcher dictionaries with metadata from the database.
    This version takes a list of pre-parsed dictionaries as input.

    Parameters
    ----------
    catchers : list of dict
        A list of catcher dictionaries, each must contain 'experiment', 'pos_idx',
        'catcher_db_id', and 'tif_path'.

    Returns
    -------
    list of dict
        The original list of dictionaries with 'media', 'strain', and 'channel_names' added.
    """
    if not catchers:
        return []

    # 1. Initialize DataFrame directly from the input list of dictionaries.
    df = pd.DataFrame(catchers)

    # 2. Engineer the columns needed for the batched queries.
    #    - 'channel_number' is derived from 'pos_idx'.
    #    - 'c_idxs' is parsed from 'tif_path'.
    df['channel_number'] = df['pos_idx'] // 9 + 1

    def extract_c_idxs(path):
        # Use regex to find the channel indices (e.g., '_c0' or '_c0-1') in the path.
        match = re.search(r'_c([-\d]+)', path)
        if match:
            return json.dumps([int(c) for c in match.group(1).split('-')])
        return '[]' # Return an empty JSON list if not found
    df['c_idxs'] = df['tif_path'].apply(extract_c_idxs)

    processed_groups = []

    # 3. Group by 'experiment' to batch database queries.
    for experiment_name, group_df in df.groupby('experiment'):
        md_df = metadata_entry.check_metadata(experiment_name)
        group_df = group_df.merge(md_df, on=['channel_number'], how='left')

        # --- Batch Step 2: Get Imaging Channel Names ---
        try:
            exp_config = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
            # Use the optimized get_img_names method.
            img_names_map = dict(exp_config.get_img_names())
            group_df['channel_names'] = group_df.apply(
                lambda r: json.dumps([img_names_map.get(idx) for idx in json.loads(r.get('c_idxs', '[]'))]),
                axis=1
            )
        except ylm.db.models.ExperimentConfig.DoesNotExist:
            group_df['channel_names'] = '[]'
        
        processed_groups.append(group_df)

    # 4. Combine all processed groups back into one DataFrame.
    if not processed_groups:
        return catchers # Should not happen if input is valid

    final_df = pd.concat(processed_groups, ignore_index=True)

    # 5. Merge the newly added columns back into the original DataFrame.
    #    This ensures all original data is preserved and new data is added correctly.
    new_data_df = final_df[['name', 'media', 'strain', 'channel_names']]
    result_df = pd.merge(df, new_data_df, on='name', how='left')
    
    # 6. Convert the final DataFrame back to a list of dictionaries.
    #    Replace any potential NaN values from the merge with None for clean JSON output.
    return result_df.where(pd.notna(result_df), None).to_dict('records')


def test():
    test = [
        {
            "experiment": "20250523_NitrogenSources2",
            "pos_idx": 0,
            "name": "20250523_NitrogenSources2_v1099_Pos000_x1877_y1889",
            "tif_path": "/path/to/ylm_catcher_patches_test/20250523_NitrogenSources2/20250523_NitrogenSources2_v1099_Pos000_x1877_y1889_z0-1-2-3-4_c0_t0000-0010.tif",
            "jpg_path": "/path/to/ylm_catcher_patches_test/20250523_NitrogenSources2/20250523_NitrogenSources2_v1099_Pos000_x1877_y1889_z0-1-2-3-4_c0_t0000-0010.jpg",
            "loc": {
            "y": 158,
            "x": 170,
            "y_rel": 1889,
            "x_rel": 1877
            },
            "version": 1099
        },
        {
            "experiment": "20250523_NitrogenSources2",
            "pos_idx": 0,
            "name": "20250523_NitrogenSources2_v1099_Pos000_x1679_y1890",
            "tif_path": "/path/to/ylm_catcher_patches_test/20250523_NitrogenSources2/20250523_NitrogenSources2_v1099_Pos000_x1679_y1890_z0-1-2-3-4_c0_t0000-0010.tif",
            "jpg_path": "/path/to/ylm_catcher_patches_test/20250523_NitrogenSources2/20250523_NitrogenSources2_v1099_Pos000_x1679_y1890_z0-1-2-3-4_c0_t0000-0010.jpg",
            "loc": {
            "y": 157,
            "x": 368,
            "y_rel": 1890,
            "x_rel": 1679
            },
            "version": 1099
        },
    ]
    
    ylm.db.connect()
    print(json.dumps(get_metadata_for_catchers(test), indent=2))

if __name__ == '__main__':
    test()
