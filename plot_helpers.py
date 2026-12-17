
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display
from compute_results import SEEDS,LABEL,COL

def reviewer_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'figure.dpi':125,'savefig.dpi':180,'pdf.fonttype':42})

def cdf(ax, arrays, label, colour):
    grid=np.unique(np.quantile(np.concatenate(arrays),np.linspace(0,1,1001)))
    curves=np.array([np.searchsorted(np.sort(a),grid,side='right')/len(a)*100 for a in arrays])
    ax.plot(grid,curves.mean(0),label=label,color=colour,lw=2)
    ax.fill_between(grid,curves.min(0),curves.max(0),color=colour,alpha=.12)
    ax.set_xscale('symlog',linthresh=1);ax.set_ylim(0,101)
    ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(alpha=.15)

def finish_figure(fig,name,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(name+'.png'),bbox_inches='tight')
    pdf = folder / (name + '.pdf')
    temporary = folder / (name + '.pdf.tmp')
    fig.savefig(temporary, format='pdf', bbox_inches='tight')
    temporary.replace(pdf)
    display(fig)  # Display the Matplotlib object created by this cell.
    plt.close(fig)
