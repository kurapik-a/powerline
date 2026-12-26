"""Frozen-path short gap policies. No annotations or filenames used."""
def variants(z):
    # Only short visible edges, including legacy A4 edges. Keep long identity links.
    unstable=z['par']<.85 or z['rms']>1.5 or z['align']<.65
    crowded=z['near']<=5 and (z['par']<.99 or z['cos']<.90 or z['angle']>=8)
    unbalanced=z['hi']>=4*z['lo'] and z['lo']<25
    weak=z['heat']<.55 and (z['step']>1.5 or unbalanced)
    divergent=z['angle']>=15 and z['par']>.96 and z['rms']<.65
    ambiguous=crowded and not divergent and (unbalanced or z['rms']>.5 or z['heat']<.60)
    extreme=unbalanced and z['hi']>16*z['lo']
    return {'cap72':False,'weak':weak or unstable,'crowd':ambiguous,'guard':weak or unstable or ambiguous,
            'strict':weak or unstable or ambiguous or extreme,
            'blanket':unstable or crowded or unbalanced}
def filter_edges(edges,stats,arm):
    return {e:v for e,v in edges.items() if e not in stats or not variants(stats[e])[arm]}

