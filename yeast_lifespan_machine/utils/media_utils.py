from io import StringIO
import re

import pandas as pd

import yeast_lifespan_machine as ylm

"""Tools for building growth-media recipes and entering them into the database.

A recipe is assembled as a pandas table of ingredients (ingredient,
concentration, units, category, pubchem_id) from the standard YNB/SC mixes
plus optional carbon, nitrogen, and other sources. The table is then written
to the Django DB as a ``Recipe`` with its associated ``RecipeIngredient`` rows.

``DefinedMedia.create_media`` builds the table explicitly, while ``quick_add``
parses a recipe name (e.g. ``'SC_YNB_glucose_pH5.5'``) into the corresponding
``create_media`` keyword arguments.

Example
-------
Build and persist synthetic complete media with YNB, glucose, at pH 5.5::

    from yeast_lifespan_machine.utils import media_utils

    name = 'SC_YNB_glucose_pH5.5'

    # Parse the name into create_media kwargs, then build the recipe table.
    kwargs = media_utils.quick_add(name)
    recipe_table = media_utils.DefinedMedia().create_media(**kwargs)

    # Write the recipe (and its ingredients) to the database.
    media_utils.enter_media_table(name, recipe_table)

Or build a recipe directly, adding a custom ingredient row::

    dm = media_utils.DefinedMedia()
    recipe_table = dm.create_media(
        recipe_name='SC_YNB_galactose',
        carbon_sources=[media_utils.carbon_source_options['galactose']],
        pH=5.5,
    )
    media_utils.enter_media_table('SC_YNB_galactose', recipe_table)

This is a work in progress and its organization is not defended.
"""


class DefinedMedia():
    ynb_string = 'ingredient\tconcentration\tunits\tcategory\tpubchem_id\nbiotin\t0.002\tmg/L\tvitamin\t171548.0\nboric acid\t0.5\tmg/L\tvitamin\t7628.0\ncalcium chloride dihydrate\t100.0\tmg/L\tvitamin\t21584554.0\ncopper (ii) sulfate pentahydrate\t0.04\tmg/L\tvitamin\t24463.0\nfolic acid\t0.002\tmg/L\tvitamin\t135398658.0\ninositol\t2.0\tmg/L\tvitamin\t892.0\niron (iii) chloride\t0.2\tmg/L\tvitamin\t24380.0\nmagnesium sulfate anhydrous\t500.0\tmg/L\tvitamin\t24083.0\nmanganese sulfate monohydrate\t0.4\tmg/L\tvitamin\t177577.0\nnicotinic acid\t0.4\tmg/L\tvitamin\t938.0\n4-aminobenzoic acid\t0.2\tmg/L\tvitamin\t978.0\nd-pantothenic acid hemicalcium salt\t0.4\tmg/L\tvitamin\t11306073.0\npotassium iodide\t0.1\tmg/L\tvitamin\t4875.0\npotassium phosphate monobasic anhydrous\t1000.0\tmg/L\tvitamin\t16218557.0\npyridoxine hydrochloride\t0.4\tmg/L\tvitamin\t6019.0\nriboflavin\t0.2\tmg/L\tvitamin\t493570.0\nsodium chloride\t100.0\tmg/L\tvitamin\t5234.0\nsodium molybdate\t0.2\tmg/L\tvitamin\t61424.0\nthiamine hydrochloride\t0.4\tmg/L\tvitamin\t6202.0\nzinc sulfate monohydrate\t0.4\tmg/L\tvitamin\t62639.0\n'
    sc_string = 'ingredient\tconcentration\tunits\tcategory\tpubchem_id\nadenine hemisulfate\t21.0\tmg/L\tmisc.\t9449.0\nl-alanine\t85.6\tmg/L\tamino_acid\t5950.0\nl-arginine\t85.6\tmg/L\tamino_acid\t6322.0\nl-asparagine monohydrate\t85.6\tmg/L\tamino_acid\t170358.0\nl-aspartic acid\t85.6\tmg/L\tamino_acid\t5960.0\nl-cysteine hydrochloride monohydrate\t85.6\tmg/L\tamino_acid\t23462.0\nl-glutamic acid\t85.6\tmg/L\tamino_acid\t33032.0\nl-glutamine\t85.6\tmg/L\tamino_acid\t5961.0\nl-glycine\t85.6\tmg/L\tamino_acid\t750.0\nl-histidine hydrochloride monohydrate\t85.6\tmg/L\tamino_acid\t165377.0\ninositol\t85.6\tmg/L\tvitamin\t892.0\nl-isoleucine\t85.6\tmg/L\tamino_acid\t6306.0\nl-leucine\t173.4\tmg/L\tamino_acid\t6106.0\nl-lysine hydrochloride\t85.6\tmg/L\tamino_acid\t69568.0\nl-methionine\t85.6\tmg/L\tamino_acid\t6137.0\n4-aminobenzoic acid\t8.6\tmg/L\tvitamin\t978.0\nl-phenylalanine\t85.6\tmg/L\tamino_acid\t6140.0\nl-proline\t85.6\tmg/L\tamino_acid\t145742.0\nl-serine\t85.6\tmg/L\tamino_acid\t5951.0\nl-threonine\t85.6\tmg/L\tamino_acid\t6288.0\nl-tryptophan\t85.6\tmg/L\tamino_acid\t6305.0\nl-tyrosine\t85.6\tmg/L\tamino_acid\t6057.0\nl-valine\t85.6\tmg/L\tamino_acid\t6287.0\nuracil\t85.6\tmg/L\tmisc.\t1174.0\n'
    YNB_MIX = pd.read_csv(StringIO(ynb_string), sep='\t').astype({'pubchem_id': int})
    SC_MIX = pd.read_csv(StringIO(sc_string), sep='\t').astype({'pubchem_id': int})

    def create_media(
            self,
            recipe_name='',
            sc_added=True,
            ynb_added=True,
            nitrogen_sources=None,
            carbon_sources=None,
            additional_rows=None,
            mmp=False,
            pH=None):
        media = []
        if ynb_added:
            media += self.YNB_MIX.to_numpy().tolist()
        if sc_added:
            media += self.SC_MIX.to_numpy().tolist()
        if additional_rows is not None:
            media += additional_rows
        if mmp:
            media += [
                ['Methyl D-mannopyranoside'.lower(), 2000, 'mg/L', 'misc.', 92333]
            ]
        if nitrogen_sources is not None:
            media += nitrogen_sources
        if carbon_sources is not None:
            media += carbon_sources
        media.append(
            ['pH', pH, 'pH', 'pH', '']
        )
        return self.sum_duplicate_ingredients(
            pd.DataFrame(
                media,
                columns=self.YNB_MIX.columns,
            )
        ).assign(recipe_name=recipe_name)

    @staticmethod
    def sum_duplicate_ingredients(df, groupby='ingredient', column_to_transform='concentration', transform='sum'):
        return df.assign(
            **{
                column_to_transform: df.groupby(groupby)[column_to_transform].transform(transform)
            }
        ).drop_duplicates(groupby)


def enter_media_table(recipe_name, recipe_table, verbose=True):
    recipe_table = recipe_table.set_index('ingredient')
    try:
        pH = recipe_table.loc['pH']['concentration']
        recipe_table = recipe_table.drop('pH')
    except:
        pH = None
    r_obj, created = ylm.db.models.Recipe.objects.get_or_create(
        name=recipe_name,
        pH=pH
    )
    ## Delete ingredients no longer in recipe
    recipe_ingredient_to_remove = r_obj.recipeingredient_set.exclude(
        ingredient__name__in=recipe_table.index.tolist())
    deleted = recipe_ingredient_to_remove.delete()
    ## Ingredients to update
    recipe_ingredient_to_update = r_obj.recipeingredient_set.filter(
        ingredient__name__in=recipe_table.index.tolist())
    updated_names = []
    unchanged_names = []
    objs_to_update = []
    for ri in recipe_ingredient_to_update:
        update_required = False
        i_name = ri.ingredient.name
        if ri.category != recipe_table.loc[i_name]['category']:
            ri.category = recipe_table.loc[i_name]['category']
            update_required = True
        if ri.concentration != recipe_table.loc[i_name]['concentration']:
            ri.concentration = recipe_table.loc[i_name]['concentration']
            update_required = True
        if ri.units != recipe_table.loc[i_name]['units']:
            ri.units = recipe_table.loc[i_name]['units']
            update_required = True
        if update_required:
            updated_names.append(i_name)
            objs_to_update.append(ri)
        else:
            unchanged_names.append(i_name)

    ylm.db.models.RecipeIngredient.objects.bulk_update(
        objs_to_update,
        ['category', 'concentration', 'units']
    )
    if verbose:
        print(f'    {len(updated_names)} RecipeIngredients updated')
        print(f'    {len(unchanged_names)} RecipeIngredients unchanged')

    ## Ingredients to add
    recipe_ingredient_to_add = []
    for r, row in recipe_table[~recipe_table.index.isin(updated_names+unchanged_names)].iterrows():
        ri = ylm.db.models.RecipeIngredient(
            ingredient=ylm.db.models.Ingredient.objects.get(name=r),
            recipe=r_obj,
            category=row.category,
            concentration=row.concentration,
            units=row.units)
        recipe_ingredient_to_add.append(ri)
    ylm.db.models.RecipeIngredient.objects.bulk_create(
        recipe_ingredient_to_add
    )
    if verbose:
        print(f'    {len(recipe_ingredient_to_add)} RecipeIngredients added')


carbon_source_options = {
    ## Name, [concentration], 'units', category, pubchem_id
    'glucose': ['d-glucose', 20000, 'mg/L', 'primary_carbon_source', 5793],
    'galactose': ['d-galactose', 20000, 'mg/L', 'primary_carbon_source', 6036],
    'trehalose': ['trehalose', 20000, 'mg/L', 'primary_carbon_source', 7427],
    'raffinose': ['d-raffinose', 20000, 'mg/L', 'primary_carbon_source', 10542]
}
nitrogen_source_options = {
    'NH4': ['Ammonium sulfate'.lower(), 5000, 'mg/L', 'primary_nitrogen_source', 6097028],
    'urea': ['urea', 10, 'mM', 'primary_nitrogen_source', 1176],
    'msg': ['Glutamic acid, monosodium salt', 1, 'mg/L' 'primary_nitrogen_source', 23668622]
}

other_ingredients_options = {
    '_mannose': ['d-mannose', 2000, 'mg/L', 'misc.', 18950],
    '_rapa': ['sirolimus', .0025, 'mM', 'drug', 5284616],
    '_dox': ['doxycycline', .0005, 'mM', 'drug', 54671203],
    '_hyg': ['hygromycin b', 200, 'mg/L', 'drug', 20054942],
    '_nat':['nourseothricin', 100, 'mg/L', 'drug', 71720685],
}

def _get_pH_as_float(name):
    return float(re.search(r'_pH([0-9]\.?[0-9]?)', name).groups(0)[0])

def _parse_nutritional_source_source(name, dict_options):
    cs = []
    options = list(dict_options.keys())
    for c in options:
        if c.lower() in name.lower():
            cs.append(dict_options[c])
    return cs

def quick_add(name, additional_rows=None):
    mmp = '_MMP' in name
    sc_added = 'SC_' in name
    ynb_added= 'YNB_' in name
    if additional_rows is None:
        additional_rows = []
    if '_pH' in name:
        pH = _get_pH_as_float(name)
    else:
        pH = None
    carbon_sources = _parse_nutritional_source_source(name, carbon_source_options)
    nitrogen_sources = _parse_nutritional_source_source(name, nitrogen_source_options)
    additional_rows += _parse_nutritional_source_source(name, other_ingredients_options)
    recipe_name = name
    local_vars = dict(locals())
    local_vars.pop('name')
    return local_vars

