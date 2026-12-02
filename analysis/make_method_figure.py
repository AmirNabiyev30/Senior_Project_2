"""Generate a conceptual (not results) methods diagram."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def make(output: Path):
    fig, ax = plt.subplots(figsize=(13.5, 4.5));fig.patch.set_facecolor('white')
    ax.set_xlim(0,13.5);ax.set_ylim(0,4.5);ax.axis('off')
    blocks = [
        (0.3, '1. TRAIN', ['PPO in Gymnasium', 'Reacher / Hopper', 'MuJoCo physics']),
        (3.7, '2. SHIFT', ['Move targets', 'Change physics', 'Change training reward']),
        (7.1, '3. MEASURE', ['Success + final error', 'Proxy reach + trajectories', 'Reward-specification gap']),
        (10.5, '4. ANALYZE', ['Capability degradation', 'Goal misgeneralization', 'Specification gaming']),
    ]
    for i,(x,title,lines) in enumerate(blocks):
        fill=['#ecf4fa','#e7f4f0','#f1f0fa','#fef4ea'][i]
        rect=FancyBboxPatch((x,0.78),2.66,2.85,boxstyle='round,pad=0.12,rounding_size=0.18',facecolor=fill,edgecolor='#25486c',lw=1.7)
        ax.add_patch(rect)
        ax.text(x+1.33,3.18,title,ha='center',va='center',fontsize=12,fontweight='bold',color='#123252')
        for j,line in enumerate(lines):
            ax.text(x+1.33,2.55-0.52*j,line,ha='center',va='center',fontsize=9.5,color='#21384b')
        if i < 3:
            ax.add_patch(FancyArrowPatch((x+2.9,2.1),(x+3.36,2.1),arrowstyle='-|>',mutation_scale=19,lw=2,color='#286e9b'))
    ax.text(6.75,4.1,'Week 4 Research Methods: From Simulation Shifts to Evidence',fontsize=17,fontweight='bold',ha='center',color='#132b49')
    ax.text(6.75,0.35,'Interpretation requires repeated training seeds and comparisons; measured behavior is not proof of internal intent.',
            fontsize=9.3,ha='center',color='#555e6a')
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':make(Path('figures/week4/methods_workflow.png'))
