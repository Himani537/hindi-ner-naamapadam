import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from common import *
from scorer import run, _load_entities

TOK = "रूसी व्यापार संघ ने वाशिंगटन में बैठक की".split()
TAG = ["B-ORG", "I-ORG", "I-ORG", "O", "B-LOC", "O", "O", "O"]

def test_bio_to_entities():
    assert bio_to_entities(TOK, TAG) == [("रूसी व्यापार संघ", "ORG"), ("वाशिंगटन", "LOC")]
    assert bio_to_entities(["a", "b"], ["I-PER", "I-PER"]) == [("a b", "PER")]          # lenient start
    assert bio_to_entities(["a", "b"], ["B-PER", "B-PER"]) == [("a", "PER"), ("b", "PER")]
    assert bio_to_entities(["a", "b"], ["B-PER", "I-LOC"]) == [("a", "PER"), ("b", "LOC")]
    assert bio_to_entities(["a"], ["O"]) == []

def test_valid_bio():
    assert is_valid_bio(TAG) and is_valid_bio(["O", "B-PER", "I-PER"])
    assert not is_valid_bio(["O", "I-PER"]) and not is_valid_bio(["B-ORG", "I-PER"])

def test_json_roundtrip_unicode():
    s = to_json(bio_to_entities(TOK, TAG))
    assert "रूसी व्यापार संघ" in s and "\\u" not in s
    assert parse_output(s)[0] == [("रूसी व्यापार संघ", "ORG"), ("वाशिंगटन", "LOC")]
    assert to_json([]) == '{"entities": []}'

def test_parse_first_json_only_and_fences():
    ok = '{"entities": [{"text": "दिल्ली", "type": "LOC"}]}'
    assert parse_output(ok + '\n\nSentence: x\nJSON: {"entities": []}') == ([("दिल्ली", "LOC")], True)  # base model rambles on
    assert parse_output("```json\n" + ok + "\n```") == ([("दिल्ली", "LOC")], True)
    assert parse_output("Sure! " + ok)[1]

def test_parse_invalid():
    for bad in ["", "no json", '{"entities": [', '{"entities": "x"}', '{"entities": [{"text": "a", "type": "MISC"}]}',
                '{"entities": [{"text": "a"}]}', '{"entities": [{"text": "", "type": "PER"}]}', '{"foo": 1}',
                '{"entities": [{"text": "a", "type": "PER"}']:                      # truncated generation
        assert parse_output(bad) == ([], False), bad

def test_loose_key_keeps_matras():
    assert loose_key("राम, गया।") == loose_key("राम गया")
    assert loose_key("कि") != loose_key("की") and loose_key("का") != loose_key("कि")
    assert devanagari_ratio("दिल्ली Delhi") < 0.6 < devanagari_ratio("दिल्ली में")

def test_scoring_exact_and_duplicates():
    g = [("राम", "PER"), ("राम", "PER"), ("दिल्ली", "LOC")]
    assert counts_per_sentence(g, g)["PER"] == (2, 0, 0)
    c = counts_per_sentence([("राम", "PER"), ("दिल्ली", "ORG")], g)          # one duplicate missed, type wrong
    assert c["PER"] == (1, 0, 1) and c["LOC"] == (0, 0, 1) and c["ORG"] == (0, 1, 0)
    assert counts_per_sentence([("राम  ", "PER")], [("राम", "PER")])["PER"] == (1, 0, 0)   # whitespace normalised
    assert counts_per_sentence([("राम।", "PER")], [("राम", "PER")])["PER"] == (0, 1, 1)    # strict: punctuation matters
    assert counts_per_sentence([("राम।", "PER")], [("राम", "PER")], lenient_key)["PER"] == (1, 0, 0)

def test_invalid_json_counts_as_empty():
    gold = [[("राम", "PER")], [("दिल्ली", "LOC")]]
    raw = ['{"entities": [{"text": "राम", "type": "PER"}]}', "garbage"]
    point, ci, inv = run(raw, gold, 50)
    assert inv == 0.5 and point["overall"] == (1.0, 0.5, 2 / 3)

def test_empty_gold_and_pred():
    point, _ = score([[]], [[]], 10)
    assert point["overall"] == (0.0, 0.0, 0.0)

def test_bootstrap_and_paired():
    g = [[("a", "PER")]] * 30
    perfect, none = [[("a", "PER")]] * 30, [[]] * 30
    pt, ci = score(perfect, g, 100); assert pt["overall"][2] == 1 and ci["overall"] == (1, 1)
    d, (lo, hi), p = paired_bootstrap(none, perfect, g, 200)
    assert d == 1 and lo == 1 and p == 0

def test_classify_errors():
    gold = [("अ ब", "ORG"), ("स", "PER"), ("द", "LOC"), ("म", "LOC")]
    pred = [("अ", "ORG"), ("स", "LOC"), ("ज़", "PER")]
    kinds = sorted(k for k, _, _ in classify_errors(pred, gold))
    assert kinds == ["boundary_error", "missed_entity", "missed_entity", "spurious_entity", "type_error"]

def test_scorer_load_entities_formats(tmp_path):
    p1 = tmp_path / "direct.jsonl"
    p1.write_text('{"entities": [{"text": "राम", "type": "PER"}]}\n', encoding="utf-8")
    p2 = tmp_path / "wrapped.jsonl"
    p2.write_text('{"id": 0, "sentence": "राम", "output": "{\\"entities\\": [{\\"text\\": \\"राम\\", \\"type\\": \\"PER\\"}]}"}\n', encoding="utf-8")
    assert _load_entities(str(p1)) == [[("राम", "PER")]]
    assert _load_entities(str(p2)) == [[("राम", "PER")]]
