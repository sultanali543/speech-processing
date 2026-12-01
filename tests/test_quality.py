from types import SimpleNamespace as NS
from backend.quality import review_segment, result_from_segments, UNCLEAR


def segment(words):
    return NS(start=0,end=4,text=' '.join(w.word for w in words), words=words,
              no_speech_prob=.0014,avg_logprob=-.3446,compression_ratio=2.0797)


def test_one_uncertain_word_does_not_hide_clear_sentence():
    s=segment([NS(word=' Clear',probability=.9,start=0,end=1),
               NS(word=' guess',probability=.225,start=1,end=2),
               NS(word=' speech',probability=.8,start=2,end=4)])
    r=review_segment(s)
    assert r['status']=='partial'
    assert 'Clear' in r['text'] and 'speech' in r['text'] and 'guess' not in r['text']
    assert r['unclear_spans']==[{'start':1.0,'end':2.0}]
    result=result_from_segments([r],'en',4)
    assert result['status']=='partial' and UNCLEAR in result['text']


def test_adjacent_uncertain_words_collapse_to_one_marker():
    s=segment([NS(word=' hidden',probability=.1,start=0,end=1),
               NS(word=' hidden2',probability=.2,start=1,end=2),
               NS(word=' retained',probability=.9,start=2,end=4)])
    r=review_segment(s)
    assert r['text'].count(UNCLEAR)==1
    assert r['unclear_spans']==[{'start':0.0,'end':2.0}]


def test_bad_segment_scores_still_reject_whole_segment():
    s=segment([NS(word=' misleading',probability=.99,start=0,end=4)])
    s.no_speech_prob=.9
    assert review_segment(s)['text']==UNCLEAR
