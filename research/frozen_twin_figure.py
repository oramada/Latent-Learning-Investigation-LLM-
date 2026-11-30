"""Render the main confirmation and repair comparisons from archived metrics."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from .frozen_prior_ordered import ROOT


def figure():
    with (ROOT / 'metrics' / 'primary_contrasts.csv').open() as handle:
        contrasts = {(r['domain'],r['contrast']):r for r in csv.DictReader(handle)
                     if r['stratum'] == 'all' and r['scoring'] == 'member'}
    domains = ('device','maze')
    colors = ('#0072B2','#BD4A00')
    scaffold = [('Ambiguous\nfamiliar','evidence','right'),
                ('Informative\nfamiliar','evidence','left'),
                ('Informative\nreworded','access','right')]
    patches = [('Familiar-only\nreader','right'),('Canonicalizer','left')]
    fig, axs = plt.subplots(1,2, figsize=(9.2,4.5), gridspec_kw={'width_ratios':[1.44,1]}, sharey=True)
    for i,(domain,color) in enumerate(zip(domains,colors,strict=True)):
        offset = (i - .5)*.27
        vals = [100*float(contrasts[domain,contrast][side]) for _,contrast,side in scaffold]
        axs[0].bar(np.arange(3)+offset, vals, width=.25, color=color, label=domain.capitalize())
        vals = [100*float(contrasts[domain,'repair_over_direct_fresh'][side]) for _,side in patches]
        axs[1].bar(np.arange(2)+offset, vals, width=.25, color=color)
    axs[0].set_xticks(range(3), [x[0] for x in scaffold])
    axs[1].set_xticks(range(2), [x[0] for x in patches])
    axs[0].set_title('Confirmation')
    axs[1].set_title('Repair on fresh wording')
    axs[0].set_ylabel('Correct twin members (%)')
    axs[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(.5,-.21), ncol=2)
    for ax in axs:
        ax.set_ylim(0,108)
        ax.set_yticks([0,25,50,75,100])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        for container in ax.containers:
            ax.bar_label(container, labels=[f'{val:.1f}' for val in container.datavalues],
                         padding=2, fontsize=8)
    fig.subplots_adjust(bottom=.22, left=.10, right=.98, top=.90, wspace=.18)
    target = ROOT / 'figures'
    target.mkdir(exist_ok=True)
    fig.savefig(target / 'evidence-interface-repair.pdf')
    fig.savefig(target / 'evidence-interface-repair.png', dpi=180)


if __name__ == '__main__':
    figure()
