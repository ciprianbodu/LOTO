"""Strict daily prefix checks across all three Romanian games."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from loto_enterprise.core.lr_candidate_rankings import candidate_rankings
from loto_enterprise.core.lr_pattern_auto import _series
from loto_enterprise.core.history import training_cutoffs
from loto_enterprise.core.pair_rank_649 import PairRank649
from loto_enterprise.benchmark.methods_compact import score_compact_multiscale_shrink

GAMES=[("loto_6_49",49,6),("loto_5_40",40,6),("joker",45,5)]


def history(name,width):
    frame=pd.read_csv(Path(__file__).resolve().parents[1]/"_ISTORIC"/(name+".csv"))
    cut=np.asarray(training_cutoffs(frame))
    data=frame[[f"n{i}" for i in range(1,width+1)]].to_numpy(dtype=np.int32)
    return data,cut,int(cut[len(frame)-len(frame)//10])


def rank(scores):
    return sorted(scores,key=lambda n:(scores[n],n),reverse=True)


def reference_pairs(prefix,maximum):
    # Fresh per-prefix pair histograms from all within-draw 2-combinations,
    # independent of the incremental count matrices in candidate_rankings.
    a,b=zip(*combinations(range(prefix.shape[1]),2))
    keys=maximum*(prefix[:,a]-1)+(prefix[:,b]-1)
    histogram=np.bincount(keys.ravel(),minlength=maximum**2).reshape(maximum,maximum)
    maxima=(histogram+histogram.T).max(axis=1)
    return rank(dict(enumerate(maxima.tolist(),1)))


def oracle(prefix,maximum,cut):
    left=cut[len(prefix)-max(1,int(len(prefix)*55/100))]
    weights=np.bincount(prefix.ravel(),minlength=maximum+1)[1:]
    return {
        "pairs_100":reference_pairs(prefix,maximum),
        "pairs_55":reference_pairs(prefix[left:],maximum),
        "frequency_100":rank(dict(enumerate(weights.tolist(),1))),
        "multiscale":rank(score_compact_multiscale_shrink(prefix,maximum,history_cutoffs=cut)),
    }


@pytest.mark.parametrize("name,maximum,width",GAMES)
def test_all_holdout_prefixes_and_next(name,maximum,width):
    data,bounds,start=history(name,width)
    patterns=_series(data,maximum,bounds,start)
    out=candidate_rankings(data,maximum,bounds,start,pattern_rankings=patterns)
    assert len(out)==5
    assert all(len(rows)==len(data)-start+1 for rows in out.values())
    days=0
    for i,stop in enumerate([*bounds[start:],len(data)]):
        if i and stop==bounds[start+i-1]:
            for rows in out.values():
                assert rows[i]==rows[i-1] and rows[i] is not rows[i-1]
            continue
        days+=1
        expected=oracle(data[:stop],maximum,bounds[:stop])
        pair=expected["pairs_55"]
        expected["pairs_55_patterns"]=sorted(range(1,maximum+1),key=lambda n:(pair.index(n)+patterns[i].index(n),-n))
        for key,row in expected.items():
            assert row==out[key][i],(key,i)
            assert sorted(row)==list(range(1,maximum+1))
    print(name,len(data),start,len(patterns),days)


@pytest.mark.parametrize("name,maximum,width",GAMES)
def test_no_future_or_same_day_dependency(name,maximum,width):
    data,bounds,start=history(name,width)
    repeated=next(i for i in range(start,len(data)-1) if bounds[i]==bounds[i+1])
    out=candidate_rankings(data,maximum,bounds,start)
    assert len(out)==4
    for stop in (start,repeated,int(bounds[(len(data)+start)//2]),len(data)):
        before=candidate_rankings(data[:stop],maximum,bounds[:stop],stop)
        changed=data.copy()
        changed[stop:]=changed[stop:]%maximum+1
        alt=candidate_rankings(changed,maximum,bounds,start)
        for key in out:
            assert before[key][-1]==out[key][stop-start]
            end=int(np.searchsorted(bounds,stop,side="right"))-start if stop<len(data) else stop-start+1
            assert out[key][:end]==alt[key][:end]


def test_pairs_match_production_six_49():
    data,bounds,start=history("loto_6_49",6)
    out=candidate_rankings(data,49,bounds,start)
    starts=list(dict.fromkeys(bounds))
    for window in (100,55):
        state=PairRank649()
        left=0
        for day,stop in enumerate([*starts,len(data)]):
            if day: state.add_day(data[starts[day-1]:stop])
            if stop<start: continue
            wanted=stop-max(1,int(stop*(window/100)))
            while left+1<day and starts[left+1]<=wanted:
                state.remove_day(data[starts[left]:starts[left+1]])
                left+=1
            assert out[f"pairs_{window}"][stop-start]==state.ranking()


@pytest.mark.parametrize("name,maximum,width",GAMES)
def test_early_and_boundary_days(name,maximum,width):
    data,_,_=history(name,width)
    data=data[:430]
    starts=[i if i%11!=0 or i==0 else i-1 for i in range(len(data))]
    out=candidate_rankings(data,maximum,starts,1)
    for i in (1,2,9,10,11,12,23,24,25,26,27,79,80,81,383,384,385,421,422,423,430):
        stop=starts[i] if i<len(data) else i
        for key,row in oracle(data[:stop],maximum,starts[:stop]).items():
            assert row==out[key][i-1]


def test_invalid_inputs():
    data=np.array([[1,2],[3,4],[1,3],[2,4]])
    cut=np.array([0,1,1,3])
    for candidate,bounds,start in [
        (data,cut,2), (data,cut,0),(data,cut,5),(data,cut[:2],1),
        (data,[0,1,0,3],1),(data*0,cut,1),(data+2,cut,1),
        (np.ones_like(data),cut,1),(data.astype(float),cut,1),
    ]:
        with pytest.raises(ValueError):
            candidate_rankings(candidate,4,bounds,start)
    with pytest.raises(ValueError):
        candidate_rankings(data,4,cut,1,pattern_rankings=[[1,2,3,4]])
    with pytest.raises(ValueError):
        candidate_rankings(data,4,cut,1,pattern_rankings=[[1,2,3,3]]*4)
