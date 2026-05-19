import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from datetime import timedelta

def plot_patient_timeline(patient_id, ecg_times, event_times, title_prefix="Timeline for Patient", anonymous=False):
    """
    Plots a timeline of ECG acquisitions and cardiac events for a single patient,
    including full timestamps (date + time).

    Args:
        patient_id (str): ID of the patient.
        ecg_times (list of str or datetime): ECG acquisition timestamps.
        event_times (list of str or datetime): Cardiac event timestamps.
        title_prefix (str): Title prefix.
    """
    # Convert to datetime with full time support
    ecg_dates = pd.to_datetime(ecg_times)
    event_dates = pd.to_datetime(event_times)

    # Combine all events
    all_events = pd.DataFrame({
        "datetime": list(ecg_dates) + list(event_dates),
        "type": ["ECG"] * len(ecg_dates) + ["Cardiac Event"] * len(event_dates)
    }).sort_values("datetime")

    # Define styles
    style_map = {
        "ECG": {"color": "#1f77b4", "marker": "o"},
        "Cardiac Event": {"color": "#d62728", "marker": "X"}
    }

    # Plot setup
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axhline(0, color="gray", linewidth=1, zorder=1)

    # Plot events
    for _, row in all_events.iterrows():
        ax.scatter(row["datetime"], 0, 
                   color=style_map[row["type"]]["color"], 
                   marker=style_map[row["type"]]["marker"], 
                   s=50, zorder=2)
        # Add vertical lines for events
        ax.axvline(row["datetime"], color=style_map[row["type"]]["color"], 
                   linestyle='--', linewidth=1.5, alpha=0.5, zorder=0)
        # ax.text(row["datetime"], 0.10, row["type"], 
        #         ha='center', va='bottom', fontsize=10, rotation=45)

    # Add legend
    handles = [plt.Line2D([0], [0], marker=style_map[key]["marker"], color='w', 
                           label=key, 
                           markerfacecolor=style_map[key]["color"], markersize=10) 
               for key in style_map]
    # Put legend outside the plot
    ax.legend(handles=handles, loc='upper left', fontsize=10, frameon=False, bbox_to_anchor=(1.05, 1))
    # ax.legend(handles=handles, loc='upper left', fontsize=10, frameon=False)

    # Formatting
    ax.set_yticks([])
    ax.set_xlim(all_events["datetime"].min() - timedelta(minutes=10),
                all_events["datetime"].max() + timedelta(minutes=10))
    if(anonymous):
        ax.set_title(f"{title_prefix} ANONYMOUS", fontsize=14, weight='bold')
    else:
        ax.set_title(f"{title_prefix} {patient_id}", fontsize=14, weight='bold')
    ax.set_xlabel("Date and Time")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M:%S'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    # plt.show()
    return fig

from math import ceil
from matplotlib.ticker import AutoMinorLocator
import matplotlib.pyplot as plt
import numpy as np

# Code was adapted from https://github.com/dy1901/ecg_plot


def _ax_plot(
    ax,
    x,
    y,
    secs=10,
    lwidth=0.5,
    max_amplitude=9,
    min_amplitude=-21,
    time_ticks=0.2,
    start_highlight=None,
    end_highlight=None,
    highlight_color="red",
):
    ax.set_xticks(np.arange(0, 11, time_ticks))
    ax.minorticks_on()

    ax.xaxis.set_minor_locator(AutoMinorLocator(5))

    ax.set_ylim(min_amplitude, max_amplitude)
    ax.set_xlim(0, secs)

    ax.grid(which="major", linestyle="-", linewidth="0.5", color="red")
    ax.grid(which="minor", linestyle="-", linewidth="0.5", color=(1, 0.7, 0.7))

    ax.plot(x, y, linewidth=lwidth)
    if start_highlight is not None and end_highlight is not None:
        for i in range(0, len(start_highlight)):
            ax.axvspan(
                start_highlight[i],
                end_highlight[i],
                color=highlight_color,
                alpha=0.5,
                zorder=0,
            )
        # ax.axvspan(start_highlight, end_highlight, color=highlight_color, alpha=0.5)
    ax.set_aspect("auto")


lead_index = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def plot_12(
    ecg,
    sample_rate=500,
    title="ECG 12",
    lead_index=lead_index,
    lead_order=None,
    columns=2,
    speed=50,
    voltage=20,
    line_width=0.6,
    start_highlight=None,
    end_highlight=None,
    highlight_color="red",
    max_amplitude=9, min_amplitude=-21
):
    """Plot multi lead ECG chart.
    # Arguments
        ecg        : m x n ECG signal data, which m is number of leads and n is length of signal.
        sample_rate: Sample rate of the signal.
        title      : Title which will be shown on top off chart
        lead_index : Lead name array in the same order of ecg, will be shown on
            left of signal plot, defaults to ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        lead_order : Lead display order
        columns    : display columns, defaults to 2
        speed      : signal speed on display, defaults to 50 mm / sec
        voltage    : signal voltage on display, defaults to 20 mm / mV
        line_width : line width, default to 0.6
    """
    if not lead_order:
        lead_order = list(range(0, len(ecg)))

    leads = len(lead_order)
    seconds = len(ecg[0]) / sample_rate

    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(
        ceil(len(lead_order) / columns),
        columns,
        sharex=True,
        sharey=True,
        figsize=(
            (speed / 25)
            * seconds
            * columns,  # 1 inch= 25,4 mm. Rounded to 25 for simplicity
            (4.1 * voltage / 25) * leads / columns,
        ),  # 1 subplot usually contains values in range of (-2,2) mV
    )
    fig.subplots_adjust(
        hspace=0,
        wspace=0.04,
        left=0.04,  # the left side of the subplots of the figure
        right=0.98,  # the right side of the subplots of the figure
        bottom=0.06,  # the bottom of the subplots of the figure
        top=0.95,
    )
    fig.suptitle(title)
    # set x label to Time (s)
    fig.text(0.505, 0.01, "Time [s]", ha="center", fontdict={"fontsize": 15})
    step = 1.0 / sample_rate

    for i in range(0, len(lead_order)):
        if columns == 1:
            t_ax = ax[i]
        else:
            t_ax = ax[i // columns, i % columns]
        t_lead = lead_order[i]
        t_ax.set_ylabel(lead_index[t_lead], fontsize=15)
        t_ax.tick_params(axis="x", rotation=90)

        _ax_plot(
            ax=t_ax,
            x=np.arange(0, len(ecg[t_lead]) * step, step),
            y=ecg[t_lead],
            secs=seconds,
            time_ticks=0.5,
            lwidth=line_width,
            start_highlight=start_highlight,
            end_highlight=end_highlight,
            highlight_color=highlight_color,
            max_amplitude=max_amplitude,
            min_amplitude=min_amplitude
        )  # max_amplitude=np.max(ecg[t_lead]), min_amplitude=np.min(ecg[t_lead]),
    # plt.show()
    
if __name__ == "__main__":
    pass