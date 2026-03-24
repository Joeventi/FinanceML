import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import gc
import os
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

def createOneChart(
        tradingDates: list[str], 
        closes: list[float], 
        volumes: list[float],
        opens: list[float],
        highs: list[float],
        lows: list[float],
        movingAverages: list[float],
        lookbackDays: int, folderPath: str, fileName: str,
        forceClean: bool = False
    ):
    fig = None
    try:
        dfChart = pd.DataFrame({
            "tradingDate": tradingDates,
            "close": closes,
            "volume": volumes,
            "open": opens,
            "high": highs,
            "low": lows,
            "movingAverage": movingAverages
        })
        dfChart["tradingDate"] = pd.to_datetime(dfChart["tradingDate"])
        dfChart = dfChart.set_index("tradingDate")

        if lookbackDays == 20:
            figsize = (6, 6.4)
        elif lookbackDays == 5:
            figsize = (2, 4)
        elif lookbackDays == 60:
            figsize = (18, 8)

        style = mpf.make_mpf_style(
            base_mpf_style = "nightclouds", 
            marketcolors = mpf.make_marketcolors(up = "w", down = "w", inherit = True,)
        )

        fig, axlist = mpf.plot(
            dfChart,
            volume = True,
            style = style,
            axisoff = True,
            update_width_config = dict(
                line_width = 0.8,
                volume_width = 0.2,
                volume_linewidth = 0,
                ohlc_linewidth = 3,
                ohlc_ticksize = 0.5,
            ),
            addplot = mpf.make_addplot(movingAverages, color = "w", linestyle="-"),
            figsize=figsize,
            returnfig=True
        )

        axlist[0].set_xlim(-0.5, len(dfChart)-0.5)

        fig.savefig(
            f"{folderPath}/{fileName}.png",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.1,
            facecolor='black',
            edgecolor='none'
        )

    finally:
        # Aggressive cleanup
        if fig is not None:
            # Clear all axes
            for ax in axlist:
                ax.clear()
            # Remove all axes
            for ax in axlist:
                ax.remove()
            # Clear the figure
            fig.clear()
            # Close the figure
            plt.close(fig)
            # Close all figures
            plt.close('all')
        if forceClean:
            # Clear all figures
            plt.clf()
            # Clear all axes
            plt.cla()
            # Close all figures
            plt.close('all')
            # Clear the current figure
            if plt.get_fignums():
                plt.close('all')
            # Force garbage collection
            gc.collect()
            # Clear all variables
            fig = None
            dfChart = None
            axlist = None
            style = None
            # Force garbage collection again
            gc.collect()