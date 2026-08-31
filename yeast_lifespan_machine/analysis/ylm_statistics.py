import warnings


try:
    import rpy2
except ImportError:
    raise ImportError("rpy2 is not installed. Please install it using 'pip install rpy2'")

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, Formula
from rpy2.robjects.packages import importr
from rpy2.robjects import default_converter
from rpy2.robjects.conversion import localconverter
import pandas as pd
import numpy as np

# Import required R packages
base = importr('base')
try:
    survival = importr('survival')
except:
    raise RuntimeError("Please install the 'survival' package in R using 'install.packages('survival')'")
try:
    emmeans = importr('emmeans')
except:
    raise RuntimeError("Please install the 'emmeans' package in R using 'install.packages('emmeans')'")

summary = base.summary

def calculate_median_lifespans(
        lifespan_df, 
        groupby=('strain', 'media'), 
        cluster_columns=('experiment', 'channel'),
        metric='bud_cnt',
        formula=None,
        event_col=None,
    ):
    """
    Calculate median lifespans for each group with a more accurate confidence interval.

    Parameters:
    lifespan_df: pandas DataFrame with columns:
        event_type (object): event type
        plus...

    groupby: str or tuple or list of str
        Columns to group by. Must by columns in lifespan_df.
    cluster_columns: str or tuple or list of str
        Columns to cluster by. Must by columns in lifespan_df.
        These are considered to be a "random effect" in the survival analysis.
    metric: str
        Column name in lifespan_df to use for the time variable.
        e.g 'bud_cnt', 'tls'
    
    """
    ## change groupby_columns to list if only one column is given
    if isinstance(groupby, str):
        groupby = [groupby]
    elif isinstance(groupby, tuple):
        groupby = list(groupby)
    else:
        raise ValueError("groupby_columns must be a string or a tuple")
    if isinstance(cluster_columns, str):
        cluster_columns = [cluster_columns]
    elif isinstance(cluster_columns, tuple):
        cluster_columns = list(cluster_columns)
    else:
        raise ValueError("cluster_columns must be a string or a tuple")
    lifespan_df = lifespan_df.copy()
    if event_col is None:
        event_col = 'E'
        lifespan_df[event_col] = lifespan_df['event_type'].str.contains('x')
    df = _prepare_lifespan_df(
        lifespan_df,
        factor_columns=groupby,
        cluster_columns=cluster_columns,
        duration_col=metric,
        event_col=event_col,
    )
    if formula is None:
        formula = "*".join([f"C({f})" for f in groupby])
    full_formula = f'survival::Surv({metric}, {event_col}) ~ {formula}'
    res = _get_survival_medians(df, formula=full_formula)
    ## take only median, lower and upper confidence intervals
    res = res[groupby+['median', '0.95LCL', '0.95UCL']]
    res = res.rename(columns={'median': 'median', '0.95LCL': 'lower_ci', '0.95UCL': 'upper_ci'})
    res = res.set_index(groupby).reset_index()
    return res

def test_lifespan_differences(
        lifespan_df,
        groupby=('strain', 'media'),
        cluster_columns=('experiment', 'channel'),
        metric='bud_cnt',
        model_formula=None,
        contrast_specs=None,
        event_col=None,
):
    """Tests for significant differences in lifespans between experimental groups.

    This function fits a Cox Proportional Hazards model to the survival data and
    then uses the 'emmeans' R package to perform pairwise comparisons between
    the groups defined by the `groupby` parameter. It is designed to handle
    clustered data (e.g., repeated experiments) and weighted observations.

    Args:
        lifespan_df (pd.DataFrame): DataFrame containing the survival data. It must
            include the columns specified in `groupby`, `cluster_columns`, `metric`,
            and `event_col`.
        groupby (Union[str, list, tuple]): The column(s) that define the experimental
            groups to be compared (e.g., 'gene', 'strain').
        cluster_columns (Union[str, list, tuple]): Column(s) that define the data
            clusters. The model accounts for correlations within these clusters,
            treating them as a random effect.
        metric (str): The column name for the time-to-event variable (e.g., 'bud_cnt').
        model_formula (str, optional): A string for the right-hand side of the
            Cox model formula (the part after '~'). If None (default), it is
            automatically constructed from the `groupby` columns (e.g., "gene*strain").
        contrast_specs (Union[list[str], str], optional): 
            Specifications for the `emmeans` grid, defining which factors to
            compare. This is a powerful way to control the comparisons.
            - If None (default), it is generated from the `groupby` argument to
              compare all combinations (e.g., `['gene', 'strain']`).
            - To test a single main effect (averaging over other factors), provide
              a list with one name, e.g., `['gene']`.
            - To use advanced `emmeans` syntax, provide a formula string, e.g.,
              `"~ gene | strain"`.
        event_col (str, optional): The column name for the boolean event indicator.
            `True` signifies an event occurred, `False` signifies censoring. If None,
            it is automatically created from the 'event_type' column.

    Returns:
        pd.DataFrame: A DataFrame containing the results of the pairwise
            comparisons, including estimates, standard errors, and p-values.

    Raises:
        RuntimeError: If the 'survival' or 'emmeans' R packages are not installed.
    """
    ## change groupby_columns to list if only one column is given
    if isinstance(groupby, str):
        groupby = [groupby]
    elif isinstance(groupby, tuple):
        groupby = list(groupby)
    else:
        raise ValueError("groupby_columns must be a string or a tuple")
    if isinstance(cluster_columns, str):
        cluster_columns = [cluster_columns]
    elif isinstance(cluster_columns, tuple):
        cluster_columns = list(cluster_columns)
    else:
        raise ValueError("cluster_columns must be a string or a tuple")
    lifespan_df = lifespan_df.copy()
    if event_col is None:
        event_col = 'E'
        lifespan_df[event_col] = lifespan_df['event_type'].str.contains('x')
    df = _prepare_lifespan_df(
        lifespan_df,
        factor_columns=groupby,
        cluster_columns=cluster_columns,
        duration_col=metric,
        event_col=event_col,
    )
    if model_formula is None:
        model_formula = f'survival::Surv({metric}, {event_col}) ~ {"*".join([f"{f}" for f in groupby])}'
    else:
        model_formula = f'survival::Surv({metric}, {event_col}) ~ {model_formula}'
    print(f'Model formula `{model_formula}`')


    if contrast_specs is None:
        contrast_specs = groupby
    print(f'Contrast specs: {contrast_specs}') 

    r_dataframe = _clean_and_convert_df(df.copy())
    r_formula = Formula(model_formula)
    phfit = fit_coxph_model(r_dataframe, r_formula)
    res = emmeans.emmeans(phfit, specs=contrast_specs, weights='cells')
    contrasts = emmeans.contrast(res, method='pairwise')
    contrast_df = emmeans_contrast_to_pandas(contrasts)
    contrast_df = _fix_emeans_categoricals(contrast_df, df)
    return contrast_df

def _fix_emeans_categoricals(df, original_df):
    for col in df.columns:
        if col in original_df.columns:
            msg = f"Attempting to fix categorical column {col}. This may not work for all cases.\n"
            msg += "Assuming that categories are indexed alphabetically. Double check any results!"
            warnings.warn(msg)
            cdf = original_df[[col]].drop_duplicates().sort_values(col).reset_index(drop=True)
            cdf.index += 1
            df[col] = df[col].apply(lambda x: cdf[col].to_dict().get(x, x))
    return df

def emmeans_contrast_to_pandas(contrast_obj):
    """
    Convert an emmeans contrast object to a pandas DataFrame,
    handling S4 objects properly.
    
    Parameters:
    -----------
    contrast_obj : rpy2.robjects object
        The contrast object returned by emmeans.contrast()
        
    Returns:
    --------
    pandas.DataFrame
        A DataFrame containing the contrast results
    """
    # First, explicitly convert to a data frame in R
    # This is more reliable than direct conversion for S4 objects
    try:
        # Get the R as.data.frame function
        as_data_frame = ro.r('as.data.frame')
        
        # Convert the contrast object to a data frame in R
        r_df = as_data_frame(contrast_obj)
        
        # Now convert the R data frame to a pandas DataFrame
        df = pandas2ri.rpy2py_dataframe(r_df)
        
        return df
    
    except Exception as e:
        print(f"Standard conversion failed: {e}")
        
        # Try using the summary method which often works for S4 objects
        try:
            # Get the summary function
            summary_fun = ro.r('summary')
            
            # Get summary of the contrast object
            summary_obj = summary_fun(contrast_obj)
            
            # Convert the summary to a data frame
            summary_df = as_data_frame(summary_obj)
            
            # Convert to pandas
            df = pandas2ri.rpy2py_dataframe(summary_df)
            
            return df
        
        except Exception as e:
            print(f"Summary conversion failed: {e}")
            
            # Try another approach specific to emmeans objects
            try:
                # This approach uses R's internal structure for emmeans contrast objects
                r_code = """
                function(contrast_obj) {
                    # Try various methods to extract data
                    if (inherits(contrast_obj, "emmGrid")) {
                        return(as.data.frame(contrast_obj))
                    } else if (inherits(contrast_obj, "summary.emmGrid")) {
                        return(as.data.frame(contrast_obj))
                    } else if (inherits(contrast_obj, "list")) {
                        return(as.data.frame(contrast_obj))
                    } else {
                        # Last resort - try to capture the content as a string
                        lines <- capture.output(contrast_obj)
                        return(data.frame(output=lines))
                    }
                }
                """
                convert_fun = ro.r(r_code)
                r_result = convert_fun(contrast_obj)
                
                # Convert to pandas
                df = pandas2ri.rpy2py_dataframe(r_result)
                
                return df
            
            except Exception as e:
                print(f"Advanced conversion failed: {e}")
                
                # Final fallback: print the structure and raw output
                try:
                    r_str = ro.r('function(x) paste(capture.output(x), collapse="\n")')(contrast_obj)
                    r_str_struct = ro.r('function(x) paste(capture.output(str(x)), collapse="\n")')(contrast_obj)
                    
                    print("Object structure:")
                    print(r_str_struct)
                    print("\nRaw output:")
                    print(r_str)
                    
                    print("\nUnable to convert to DataFrame automatically.")
                    print("Consider extracting data manually in R before passing to Python.")
                    return None
                
                except:
                    print("All conversion attempts failed.")
                    return None

def _clean_and_convert_df(df):
    ## Convert all columns to the correct types
    # Convert any boolean columns to 0/1
    bools = df.select_dtypes(include='bool').columns
    nums = df.select_dtypes(include='number').columns
    strs = df.select_dtypes(include='object').columns
    for col in bools:
        df[col] = df[col].astype(int)
    for col in nums:
        df[col] = df[col].astype(np.float64)
    for col in strs:
        df[col] = df[col].astype(str)
    # Convert to R dataframe using localconverter
    with localconverter(default_converter + pandas2ri.converter):
        r_dataframe = ro.conversion.py2rpy(df)
    return r_dataframe

def fit_coxph_model(r_dataframe, r_formula):
    phfit = survival.coxph(r_formula, 
                          cluster=r_dataframe.rx2('cluster_col'),
                          weights=r_dataframe.rx2('weight'),
                          data=r_dataframe)
    return phfit

def _get_survival_medians(df, formula='survival::Surv(T, E) ~ var_col'):
    r_dataframe = _clean_and_convert_df(df.copy())
    r_formula = Formula(formula)
    phfit = fit_coxph_model(r_dataframe, r_formula)

    # Get the names of the predictor variables from the formula (e.g., ['gene'] or ['gene', 'strain'])
    predictor_names = base.all_vars(r_formula)[2:]

    # 1. Explicitly create a data frame containing ONLY the predictor columns.
    #    This avoids R's "dimension dropping" and guarantees we have a data frame.
    predictor_df = ro.DataFrame({
        name: r_dataframe.rx2(name) for name in predictor_names
    })

    # 2. Get the unique ROWS from that guaranteed data frame.
    #    The result will always be a data frame, for both single and multiple columns.
    unique_combinations_df = base.unique(predictor_df)

    # 3. This is now our correctly structured dataframe for prediction.
    rlsdf = unique_combinations_df


    # Calculate survival estimates (this will now work for all cases)
    s1 = survival.survfit(phfit, newdata=rlsdf)
    
    # Get the summary table
    summary_table = base.summary(s1).rx2('table')
    
    # Combine with original predictors
    results = base.cbind(rlsdf, summary_table)
    
    # Convert back to pandas
    with localconverter(default_converter + pandas2ri.converter):
        results_df = ro.conversion.rpy2py(results)
    
    return results_df

def _prepare_lifespan_df(
        lifespan_df,
        factor_columns,
        cluster_columns,
        duration_col='bud_cnt',
        event_col='event_type',
    ):
    df = lifespan_df.copy()
    ## Create the column to act as a random effect
    for col in cluster_columns:
        assert not df[col].astype(str).str.contains('-').any(), "cluster_columns cannot contain '-'"
    df['cluster_col'] = df[cluster_columns].astype(str).apply(lambda x: "-".join(x), axis=1)
    ## Find the T and E columns
    assert duration_col in df.columns, f"{duration_col} not in the columns of the dataframe"
    assert event_col in df.columns, f"{event_col} not in the columns of the dataframe"
    ## Check that the event_col contains booleans
    try:
        assert df[event_col].dtype == bool, f"{event_col} must be a boolean column"
    except ValueError:
        raise ValueError(
            f"{event_col} must be a boolean column. \n"
            "Please convert it to boolean. \n"
            "e.g. `df['event_col'] = df['event_col'].str.contains('x')` \n"
        )
    ## assert that the factor columns are in the dataframe
    for col in factor_columns:
        assert col in df.columns, f"{col} not in the columns of the dataframe"
    columns = [duration_col, event_col, 'cluster_col'] + factor_columns
    s = df.groupby(columns).size()
    s.name = 'weight'
    df = pd.DataFrame(s).reset_index()
    return df


