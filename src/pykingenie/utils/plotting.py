"""Plotting helpers for kinetic experiments and fit results."""

import numpy as np
import pandas as pd

import plotly.graph_objs as go
from plotly.subplots import make_subplots

from .fit_results import _validate_plotted_fits
from .processing import (
    _has_kinetic_phase,
    _kinetic_group_names,
    _kinetic_trace_groups,
    subset_data,
    sample_type_to_letter,
    combine_sequences,
    get_colors_from_numeric_values
)


from .math import median_filter
from .signal_surface import (
    steady_state_one_site,
    steady_state_two_site,
    steady_state_two_site_cooperative,
    steady_state_two_site_heterogeneous_ligand,
)

PLOT_TICKS_LENGTH_CST = 8

_STEADY_STATE_MODELS = (
    (steady_state_two_site_heterogeneous_ligand, ('Rmax', 'Kd1 [µM]', 'Kd2 [µM]', 'fraction_site1')),
    (steady_state_two_site_cooperative, ('Rmax_PL', 'Rmax_LPL', 'Kd [µM]', 'sigma')),
    (steady_state_two_site, ('Rmax_PL', 'Rmax_LPL', 'Kd [µM]')),
    (steady_state_one_site, ('Smax', 'Kd [µM]')),
)

__all__ = [
    'config_fig',
    'plot_plate_info',
    'plot_traces',
    'plot_traces_all',
    'plot_steady_state',
    'plot_association_dissociation'
]

def config_fig(fig, name_for_download, export_format=None,
               plot_width=10, plot_height=6, scale_factor=50, save=False):
    """
    Configure Plotly figure size and optionally save to file.

    Parameters
    ----------
    fig : go.Figure
        The Plotly figure.
    name_for_download : str
        Base name for saving the figure.
    export_format : str, optional
        'png', 'svg', 'pdf', etc. (if saving).
    plot_width : int, optional
        Width in arbitrary units. Default is 10.
    plot_height : int, optional
        Height in arbitrary units. Default is 6.
    scale_factor : int, optional
        Multiply width/height to get actual pixels. Default is 50.
    save : bool, optional
        Whether to save the figure as a file. Default is False.

    Returns
    -------
    go.Figure
        The updated figure.
    """

    fig.update_layout(
        autosize=False,
        width=plot_width * scale_factor,
        height=plot_height * scale_factor
    )

    if save and export_format:
        filename = f"{name_for_download}.{export_format}"
        try:
            fig.write_image(filename)
        except Exception as e:
            # raise runtimeError(f"Error saving image: {e}")
            raise RuntimeError(f"Error saving image: {e}")

    return fig

def plot_plate_info(pyKinetics, experiment_name, font_size=18):
    """
    Plot the plate layout information from a KineticsAnalyzer experiment.

    Parameters
    ----------
    pyKinetics : KineticsAnalyzer
        The KineticsAnalyzer instance containing the experiment data.
    experiment_name : str
        The name of the experiment to plot.
    font_size : int, optional
        Font size for the plot. Default is 18.

    Returns
    -------
    go.Figure
        A Plotly figure containing the plate layout.
    """

    py_single_exp = pyKinetics.experiments[experiment_name]

    # Verify that we have the necessary attributes - sample_row, sample_column, sample_type, sample_id are not None
    if any([py_single_exp.sample_row is None,
           py_single_exp.sample_column is None,
           py_single_exp.sample_type is None,
           py_single_exp.sample_id is None]):
        raise AttributeError("Experiment does not have the required attributes: sample_row, sample_column, sample_type, sample_id.")

    sample_row      = py_single_exp.sample_row
    sample_column   = py_single_exp.sample_column
    sample_type     = py_single_exp.sample_type
    sample_id       = py_single_exp.sample_id

    sample_conc_labeled = py_single_exp.sample_conc_labeled

    sample_type_simple = [sample_type_to_letter(st) for st in sample_type]
    df = pd.DataFrame({'sample_row': sample_row, 'sample_column': sample_column, 'sample_type_simple': sample_type_simple})
    marker_colors = ['pink' if st == 'S' else 'rgba(0,0,0,0)' for st in df['sample_type_simple']]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['sample_column'], y=df['sample_row'], mode='markers+text',
        marker=dict(size=26, color=marker_colors, line=dict(color='black', width=1)),
        text=df['sample_type_simple'], textposition='middle center',
        textfont=dict(size=font_size-2),
        hoverinfo='text',
        hovertext=[
            f"ID: {sid}<br>Type: {stype}<br>{conc}"
            for sid, stype, conc in zip(sample_id, sample_type, sample_conc_labeled)
        ]
    ))
    fig.update_layout(
        xaxis=dict(title='', tickfont=dict(size=font_size)),
        yaxis=dict(title='', tickfont=dict(size=font_size), autorange='reversed'),
        title=dict(text=f"Sample plate layout ({experiment_name})", font=dict(size=font_size+1))
    )
    return fig

def plot_traces(xs, ys, legends, colors, show,
                marker_size=1, line_width=2):
    """
    Plot sensor traces for a set of sensors.

    Parameters
    ----------
    xs : list of np.ndarray
        List of x-axis arrays (time) for each sensor.
    ys : list of np.ndarray
        List of y-axis arrays (signal) for each sensor.
    legends : list of str
        List of legend labels for each sensor.
    colors : list of str
        List of colors for each sensor trace.
    show : list of bool
        List indicating whether to show each sensor trace.
    marker_size : int, optional
        Size of the markers. Default is 1.
    line_width : int, optional
        Width of the lines. Default is 2.

    Returns
    -------
    go.Figure
        A Plotly figure containing the sensor traces.
    """
    
    fig = go.Figure()
    total_traces = sum(show)
    max_points_per_trace = int(100000 / total_traces) if total_traces else 100000

    for x, y, legend, color, s in zip(xs, ys, legends, colors, show):
        if not s:
            continue

        # x and y are lists of arrays, we need to concatenate them
        x = np.concatenate(x) if isinstance(x, list) else x
        y = np.concatenate(y) if isinstance(y, list) else y

        x = subset_data(x, max_points_per_trace)
        y = subset_data(y, max_points_per_trace)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode='lines+markers', name=legend,
            marker=dict(size=marker_size, color=color),
            line=dict(width=line_width, color=color)
        ))

    return fig

def plot_traces_all(pyKinetics, legends_df,
                    plot_width=16, plot_height=14, plot_type='png',
                    font_size=18, show_grid_x=False, show_grid_y=False,
                    marker_size=1, line_width=2, vertical_spacing=0.08):
    """
    Plot all sensor traces in subplots for a KineticsAnalyzer experiment.

    Parameters
    ----------
    pyKinetics : KineticsAnalyzer
        The KineticsAnalyzer instance containing the experiment data.
    legends_df : pandas.DataFrame
        DataFrame containing legend, color, and show information for each sensor.
    plot_width : int, optional
        Width of the plot. Default is 16.
    plot_height : int, optional
        Height of the plot. Default is 14.
    plot_type : str, optional
        Type of plot to export ('png', 'svg', etc.). Default is 'png'.
    font_size : int, optional
        Font size for plot text. Default is 18.
    show_grid_x : bool, optional
        Whether to show grid lines on the x-axis. Default is False.
    show_grid_y : bool, optional
        Whether to show grid lines on the y-axis. Default is False.
    marker_size : int, optional
        Size of the markers. Default is 1.
    line_width : int, optional
        Width of the lines. Default is 2.
    vertical_spacing : float, optional
        Vertical spacing between subplots. Default is 0.08.

    Returns
    -------
    go.Figure
        A Plotly figure containing all sensor traces in subplots.
    """

    all_xs = pyKinetics.get_experiment_properties('xs')
    all_ys = pyKinetics.get_experiment_properties('ys')

    # Obtain the legends, colors, and show flags from the legends_df
    legends = legends_df['Legend'].tolist()
    colors = legends_df['Color'].tolist()
    show = legends_df['Show'].tolist()

    cnt = 0
    plot_list = []
    for xs, ys in zip(all_xs, all_ys):
        n = len(xs)
        legends_tmp = legends[cnt:cnt+n]
        colors_tmp = colors[cnt:cnt+n]
        show_tmp = show[cnt:cnt+n]
        cnt += n
        fig = plot_traces(xs, ys, legends_tmp, colors_tmp, show_tmp, marker_size, line_width)
        plot_list.append(fig)

    n_plots = len(plot_list)

    # Set number of rows: 2 if less than 8 plots, else 3
    nrows = 2 if n_plots < 9 else 3
    nrows = min(nrows, n_plots)  # Do not exceed the number of plots - case n equal 1
    ncols       = int(np.ceil(n_plots / nrows))
    subplot_fig = make_subplots(rows=nrows, cols=ncols,vertical_spacing=vertical_spacing)

    col_arr = np.arange(1, ncols + 1)
    row_arr = np.arange(1, nrows + 1)
    # Row and column counters for subplotting
    row_col_info = combine_sequences(row_arr,col_arr)

    for i,fig in enumerate(plot_list):

        row = row_col_info[i][0]
        col = row_col_info[i][1]

        for trace in fig.data:
            subplot_fig.add_trace(trace, row=row, col=col)

    # Apply custom layout globally
    subplot_fig.update_layout(
        title=dict(text="Sensor traces", font=dict(size=font_size + 2)),
        legend=dict(font=dict(size=font_size * 0.8)),
        margin=dict(t=60, b=60, l=70, r=40),
        autosize=True
    )

    # Apply consistent axis layout to all x and y axes
    for i in range(1, nrows + 1):
        for j in range(1, ncols + 1):
            subplot_fig.update_xaxes(
                row=i, col=j,
                title=dict(text='Time (s)', font=dict(size=font_size)),
                tickfont=dict(size=font_size * 0.9),
                showgrid=show_grid_x, showline=True, zeroline=False, ticks="outside",
                tickwidth=2, ticklen=PLOT_TICKS_LENGTH_CST,
                tickangle=0, nticks=6
            )
            subplot_fig.update_yaxes(
                row=i, col=j,
                title=dict(text='Signal (a.u.)', font=dict(size=font_size)),
                tickfont=dict(size=font_size * 0.9),
                showgrid=show_grid_y, showline=True, zeroline=False, ticks="outside",
                tickwidth=2, ticklen=PLOT_TICKS_LENGTH_CST,
                nticks=6
            )

    subplot_fig.update_layout(
        title=dict(text="Traces", font=dict(size=font_size + 2)),
        legend=dict(font=dict(size=font_size))    # Set legend font size here

    )

    subplot_fig = config_fig(subplot_fig,
                             name_for_download='Sensor_traces_plot',
                             export_format=plot_type,
                             plot_width=plot_width,
                             plot_height=plot_height,
                             scale_factor=50,
                             save=False)

    return subplot_fig


def _steady_state_plot_model(fit, group):
    """Select a group's saved model, inferring it only for fits without a steady-state key."""
    table = getattr(fit, 'fit_params_ss', None)
    if not isinstance(table, pd.DataFrame) or group >= len(table) or not table.columns.is_unique:
        return None

    # Steady-state fit keys match the signal function names. A cooperative fit
    # missing sigma must never fall through to the independent two-site model.
    key = getattr(fit, 'fit_model', None)
    has_key = isinstance(key, str) and key.startswith('steady_state_')
    row = table.iloc[group]
    for model, columns in _STEADY_STATE_MODELS:
        if has_key and key != model.__name__:
            continue
        if all(column in row for column in columns):
            try:
                parameters = row[list(columns)].to_numpy(dtype=float, na_value=np.nan)
            except (TypeError, ValueError, OverflowError):
                return None
            if np.isfinite(parameters).all():
                return model, parameters
            break
    return None


def _steady_state_fit_line(fit, group, concentrations, predictions):
    """Draw a smooth model only if it reproduces this group's saved predictions."""
    positive = np.isfinite(concentrations) & (concentrations > 0)
    predicted = positive & np.isfinite(predictions)
    doses, saved = concentrations[predicted], predictions[predicted]
    order = np.argsort(doses)
    fallback = doses[order], saved[order]
    if not doses.size:
        return fallback

    visible = concentrations[positive]
    low, high = visible.min(), visible.max()
    selected = _steady_state_plot_model(fit, group)
    if selected is None or low == high:
        return fallback

    model, parameters = selected
    try:
        with np.errstate(divide='raise', invalid='raise', over='raise'):
            # A fixed absolute tolerance could hide a mismatch at low signal scales.
            if not np.allclose(model(doses, *parameters), saved, rtol=1e-7, atol=0):
                return fallback
            grid = np.geomspace(low, high, 128)
            response = model(grid, *parameters)
    except (ValueError, FloatingPointError):
        return fallback
    return (grid, response) if np.isfinite(response).all() else fallback


def plot_steady_state(pyKinetics,
                      plot_width=30,
                      plot_height=20,
                      plot_type='png',
                      font_size=18,
                      show_grid_x=True,
                      show_grid_y=True,
                      marker_size=5,
                      line_width=2,
                      plot_fit=False):
    """Plot steady-state data for a KineticsAnalyzer experiment.

    A gray × marks each observation excluded from the steady-state fit,
    even when the fitted line is hidden. The line evaluates the saved model
    on a separate concentration grid when it agrees with the saved predictions.
    Otherwise the line connects finite predictions at positive concentrations.

    Parameters
    ----------
    pyKinetics : KineticsAnalyzer
        Analyzer with steady-state observations prepared for each fitting.
    plot_width : int, optional
        Width of the plot. Default is 30.
    plot_height : int, optional
        Height of the plot. Default is 20.
    plot_type : str, optional
        Type of plot to export ('png', 'svg', etc.). Default is 'png'.
    font_size : int, optional
        Font size for plot text. Default is 18.
    show_grid_x : bool, optional
        Whether to show grid lines on the x-axis. Default is True.
    show_grid_y : bool, optional
        Whether to show grid lines on the y-axis. Default is True.
    marker_size : int, optional
        Size of the markers. Default is 5.
    line_width : int, optional
        Width of the lines. Default is 2.
    plot_fit : bool, optional
        Whether to plot fitted curves. Default is False.

    Returns
    -------
    go.Figure
        Steady-state subplots with observations, exclusion markers, and
        fitted curves when enabled and available.
    """

    # Even without a fitted line, the exclusion markers use saved predictions.
    _validate_plotted_fits(pyKinetics.fittings, steady_state=True)
    pyKinetics_fittings = pyKinetics.fittings.values()

    # The analyzer keys identify panels even if the fitter has no group labels.
    fig_lst = []
    subplot_titles = [str(sample) for sample in pyKinetics.fittings]
    excluded_legend_shown = False
    for sample, fit in zip(subplot_titles, pyKinetics_fittings, strict=True):
        fig = go.Figure()
        yFit  = fit.signal_ss_fit
        names = _kinetic_group_names(sample, fit, fit.lig_conc_lst_per_id)
        excluded_concentrations = []
        excluded_signals = []
        for i, x in enumerate(fit.lig_conc_lst_per_id):
            x = np.array(x)
            y = np.asarray(fit.signal_ss[i])
            y_fit = np.asarray(yFit[i]) if yFit is not None else None
            # The fitter stores NaN predictions at the excluded observations.
            excluded = np.isnan(y_fit) if y_fit is not None else np.zeros(x.shape, dtype=bool)
            if (~excluded).any():
                fig.add_trace(go.Scatter(x=x[~excluded], y=y[~excluded], mode='markers',
                                         name=names[i], marker=dict(size=marker_size)))
            excluded_concentrations.extend(x[excluded])
            excluded_signals.extend(y[excluded])
            if y_fit is not None and plot_fit:
                fit_x, fit_y = _steady_state_fit_line(fit, i, x, y_fit)
                if fit_x.size > 1 and fit_x[0] < fit_x[-1]:
                    fig.add_trace(go.Scatter(x=fit_x, y=fit_y, mode='lines',
                                             name=names[i],
                                             line=dict(color='black', width=line_width),
                                             showlegend=False))
        if excluded_concentrations:
            fig.add_trace(go.Scatter(
                x=excluded_concentrations, y=excluded_signals, mode='markers',
                name='Excluded (equilibrium unconfirmed)', legendgroup='steady_state_excluded',
                showlegend=not excluded_legend_shown,
                marker=dict(symbol='x', color='#666666', size=marker_size * 1.4),
            ))
            excluded_legend_shown = True
        fig_lst.append(fig)

    n_plots = len(fig_lst)

    # Set number of rows: 2 if less than 8 plots, else 3
    nrows = 2 if n_plots < 9 else 3
    nrows = min(nrows, n_plots)  # Do not exceed the number of plots - case n equal 1
    ncols = int(np.ceil(n_plots / nrows))

    subplot_fig = make_subplots(rows=nrows, cols=ncols,
                                subplot_titles=subplot_titles)

    col_arr = np.arange(1, ncols + 1)
    row_arr = np.arange(1, nrows + 1)
    # Row and column counters for subplotting
    row_col_info = combine_sequences(row_arr,col_arr)

    for i,fig in enumerate(fig_lst):

        row = row_col_info[i][0]
        col = row_col_info[i][1]

        for trace in fig.data:
            subplot_fig.add_trace(trace, row=row, col=col)

    # Assign axis titles and layout to each subplot
    for i in range(1, nrows + 1):
        for j in range(1, ncols + 1):

            # Set the x-axis title only for the last row
            title_text_x = 'Ligand concentration (μM)' if i == nrows else ''

            # Set the y-axis title only for the first column
            title_text_y = 'Signal (a.u.)' if j == 1 else ''
  
            subplot_fig.update_xaxes(
                row=i, col=j,
                title=dict(text=title_text_x, font=dict(size=font_size)),
                tickfont=dict(size=font_size),
                exponentformat='power', showgrid=show_grid_x, showline=True, zeroline=False, ticks="outside",
                tickwidth=2, ticklen=PLOT_TICKS_LENGTH_CST, type='log'
            )
            subplot_fig.update_yaxes(
                row=i, col=j,
                title=dict(text=title_text_y, font=dict(size=font_size)),
                tickfont=dict(size=font_size),
                showgrid=show_grid_y, showline=True, zeroline=False, ticks="outside",
                tickwidth=2, ticklen=PLOT_TICKS_LENGTH_CST
            )

    subplot_fig.update_layout(
        title=dict(text="Steady-state", font=dict(size=font_size + 2)),
        legend=dict(font=dict(size=font_size))    # Set legend font size here

    )

    subplot_fig = config_fig(subplot_fig,
                             name_for_download='Steady-state plot',
                             export_format=plot_type,
                             plot_width=plot_width,
                             plot_height=plot_height,
                             scale_factor=50,
                             save=False)

    return subplot_fig

def plot_association_dissociation(
    pyKinetics,
    plot_width=26,
    plot_height=20,
    plot_type='png',
    font_size=14,
    show_grid_x=False,
    show_grid_y=False,
    marker_size=4,
    line_width=2,
    split_by_smax_id=True,
    max_points_per_plot=2000,
    smooth_curves_fit=False,
    rolling_window=0.1,
    vertical_spacing=0.08):
    """
    Plot association traces and any recorded dissociation phases for each sample.

    For a time-limited dissociation fit, the observations span the entire
    phase and the fitted line uses the prediction times within the limit.

    Parameters
    ----------
    pyKinetics : KineticsAnalyzer
        The KineticsAnalyzer instance containing the experiment data.
    plot_width : int, optional
        Width of the plot. Default is 26.
    plot_height : int, optional
        Height of the plot. Default is 20.
    plot_type : str, optional
        Type of plot to export ('png', 'svg', etc.). Default is 'png'.
    font_size : int, optional
        Font size for plot text. Default is 14.
    show_grid_x : bool, optional
        Whether to show grid lines on the x-axis. Default is False.
    show_grid_y : bool, optional
        Whether to show grid lines on the y-axis. Default is False.
    marker_size : int, optional
        Size of the markers. Default is 4.
    line_width : int, optional
        Width of the lines. Default is 2.
    split_by_smax_id : bool, optional
        Whether to split subplots by Smax ID. Default is True.
    max_points_per_plot : int, optional
        Maximum number of points per subplot. Default is 2000.
    smooth_curves_fit : bool, optional
        Whether to apply median filter smoothing. Default is False.
    rolling_window : float, optional
        Window size for smoothing. Default is 0.1.
    vertical_spacing : float, optional
        Vertical spacing between subplots. Default is 0.08.

    Returns
    -------
    go.Figure
        A Plotly figure containing association-dissociation traces.
    """

    _validate_plotted_fits(pyKinetics.fittings)
    pyKinetics_fittings = pyKinetics.fittings.values()

    lig_conc_lst = pyKinetics.get_experiment_properties('lig_conc_lst', fittings=True)

    all_lig_conc = np.concatenate(lig_conc_lst,axis=0)
    min_lig = np.min(all_lig_conc)
    max_lig = np.max(all_lig_conc)

    groups_by_sample = {sample: _kinetic_trace_groups(fit) for sample, fit in pyKinetics.fittings.items()}
    n_subplots = sum(map(len, groups_by_sample.values())) if split_by_smax_id else len(pyKinetics_fittings)

    # Set number of rows: 2 if less than 8 plots, else 3
    nrows = 2 if n_subplots < 9 else 3
    nrows = min(nrows, n_subplots)  # Do not exceed the number of plots - case n equal 1

    ncols = int(np.ceil(n_subplots / nrows))

    row_arr = np.arange(1, nrows + 1)
    col_arr = np.arange(1, ncols + 1)
    # Row and column counters for subplotting
    row_col_info = combine_sequences(row_arr, col_arr)

    # Obtain the subplot titles
    subplot_titles = []
    for sample, fit in pyKinetics.fittings.items():
        if split_by_smax_id:
            subplot_titles.extend(_kinetic_group_names(sample, fit, groups_by_sample[sample]))
        else:
            subplot_titles.append(str(sample))

    fig = make_subplots(
        rows=nrows, 
        cols=ncols, 
        shared_xaxes=False, 
        shared_yaxes=False, 
        vertical_spacing=vertical_spacing,
        subplot_titles=subplot_titles)

    subplot_idx = 0

    for sample, fit in pyKinetics.fittings.items():

        fitted_curves_assoc = fit.signal_assoc_fit
        fitted_curves_disso = fit.signal_disso_fit
        time_assoc = fit.time_assoc_lst
        time_disso = fit.time_disso_lst
        raw_curves_assoc = fit.assoc_lst
        raw_curves_disso = fit.disso_lst

        for i, group in enumerate(groups_by_sample[sample]):
            n_traces = len(group)
            max_points_per_trace = np.ceil(max_points_per_plot / n_traces).astype(int)

            row = row_col_info[subplot_idx][0]
            col = row_col_info[subplot_idx][1]

            if split_by_smax_id:
                subplot_idx += 1

            for fc_counter, l_conc in group:
                color = get_colors_from_numeric_values([l_conc], min_lig, max_lig)[0]

                # Association
                x_assoc = np.array(time_assoc[fc_counter])
                y_assoc = np.array(raw_curves_assoc[fc_counter])
                if smooth_curves_fit:
                    y_assoc = median_filter(y_assoc, x_assoc, rolling_window)
                x_assoc = subset_data(x_assoc, max_points_per_trace)
                y_assoc = subset_data(y_assoc, max_points_per_trace)
                fig.add_trace(
                    go.Scatter(
                        x=x_assoc, y=y_assoc, mode='markers' if not smooth_curves_fit else 'lines',
                        marker=dict(size=marker_size, color=color),
                        line=dict(width=line_width, color=color),
                        name=f'Assoc {i+1} {l_conc:.2g}',
                        showlegend=False
                    ),
                    row=row, col=col
                )
                if fitted_curves_assoc:
                    y_fit_assoc = np.array(fitted_curves_assoc[fc_counter])
                    y_fit_assoc = subset_data(y_fit_assoc, max_points_per_trace)
                    fig.add_trace(
                        go.Scatter(
                            x=x_assoc, y=y_fit_assoc, mode='lines',
                            line=dict(width=line_width, color='black'),
                            name=f'Assoc fit {i+1} {l_conc:.2g}',
                            showlegend=False
                        ),
                        row=row, col=col
                    )

                # Association-only experiments have no dissociation samples.
                if not _has_kinetic_phase(time_disso, raw_curves_disso, fc_counter):
                    continue
                x_disso = np.array(time_disso[fc_counter])
                y_disso = np.array(raw_curves_disso[fc_counter])
                if smooth_curves_fit and x_disso.size > 1:
                    y_disso = median_filter(y_disso, x_disso, rolling_window)
                x_disso = subset_data(x_disso, max_points_per_trace)
                y_disso = subset_data(y_disso, max_points_per_trace)
                fig.add_trace(
                    go.Scatter(
                        x=x_disso, y=y_disso, mode='markers' if not smooth_curves_fit else 'lines',
                        marker=dict(size=marker_size, color=color),
                        line=dict(width=line_width, color=color),
                        name=f'Disso {i+1} {l_conc:.2g}',
                        showlegend=False
                    ),
                    row=row, col=col
                )
                if (fitted_curves_disso and fitted_curves_disso[fc_counter] is not None
                        and np.isfinite(fitted_curves_disso[fc_counter]).any()):
                    fit_times = getattr(fit, 'time_disso_lst_subset', time_disso)
                    x_fit_disso = subset_data(np.asarray(fit_times[fc_counter]), max_points_per_trace)
                    y_fit_disso = np.array(fitted_curves_disso[fc_counter])
                    y_fit_disso = subset_data(y_fit_disso, max_points_per_trace)
                    fig.add_trace(
                        go.Scatter(
                            x=x_fit_disso, y=y_fit_disso, mode='lines',
                            line=dict(width=line_width, color='black'),
                            name=f'Disso fit {i+1} {l_conc:.2g}',
                            showlegend=False
                        ),
                        row=row, col=col
                    )

        # If not splitting by smax_id, we only increment the subplot index once
        if not split_by_smax_id:
            subplot_idx += 1

    for i in range(n_subplots):

        row = row_col_info[i][0]
        col = row_col_info[i][1]

        # Set the x-axis title only for the last row
        title_text_x = 'Time (s)' if row == nrows else ''

        # Set the y-axis title only for the first column
        title_text_y = 'Signal (a.u.)' if col == 1 else ''
    
        fig.update_xaxes(
            title_text=title_text_x,
            showgrid=show_grid_x,
            showline=True,
            zeroline=False,
            ticks="outside",
            tickwidth=2,
            ticklen=8,
            title_font_size=font_size,
            tickfont_size=font_size,
            row=row, col=col
        )
        fig.update_yaxes(
            title_text=title_text_y,
            showgrid=show_grid_y,
            showline=True,
            zeroline=False,
            ticks="outside",
            tickwidth=2,
            ticklen=8,
            title_font_size=font_size,
            tickfont_size=font_size,
            row=row, col=col
        )

        # Add subplot title

    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(
                colorscale='Viridis',
                cmin=np.log10(min_lig),
                cmax=np.log10(max_lig),
                colorbar=dict(
                    title='Ligand<br>concentration (μM)',
                    tickvals=[np.log10(min_lig), np.log10((min_lig*max_lig)**0.5), np.log10(max_lig)],
                    ticktext=[f"{min_lig:.2g}", f"{(min_lig*max_lig)**0.5:.2g}", f"{max_lig:.2g}"],
                    len=0.6,
                    outlinewidth=0,
                    ticks='outside',
                    tickfont=dict(size=font_size-2)
                ),
                showscale=True
            ),
            showlegend=False
        ),
        row=1, col=1
    )

    fig.update_layout(
        title=dict(text="Association-dissociation traces", font=dict(size=font_size + 2)),
        legend=dict(font=dict(size=font_size))
    )

    fig = config_fig(
        fig,
        name_for_download='Association-dissociation traces',
        export_format=plot_type,
        plot_width=plot_width,
        plot_height=plot_height,
        scale_factor=50,
        save=False
    )

    return fig
