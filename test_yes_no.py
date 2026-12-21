"""Tests for the yes/no answer parser used by the hypertension and heart disease steps.

Run from the folder that holds main.py:  python -m pytest test_yes_no.py -v
"""
import pytest

from main import _parse_yes_no, ConversationEngine, STEPS, UNSURE

YES = 1
NO = 0
UNCLEAR = None


@pytest.mark.parametrize("answer, expected", [
    # The original bug: these were all recorded as Yes because "have" was checked first.
    ("I don't have it", NO),
    ("I do not have hypertension", NO),
    ("I have not been diagnosed", NO),
    ("I haven't", NO),
    ("Never been diagnosed", NO),
    ("No, I have never had heart disease", NO),
    ("I've never been diagnosed with that", NO),
    ("I don\u2019t have it", NO),               # curly apostrophe from phones
    ("Not that I know of", NO),
    ("I don't know of any", NO),
    ("nope", NO),
    ("nah", NO),
    ("No", NO),
    ("n", NO),
    ("None", NO),
    ("I do not", NO),
    # Plain yes answers still work.
    ("Yes", YES),
    ("yes", YES),
    ("Yeah", YES),
    ("Yep", YES),
    ("y", YES),
    ("I have", YES),
    ("I have hypertension", YES),
    ("I was diagnosed last year", YES),
    ("I do", YES),
    ("Yes, but it's not severe", YES),          # leading yes wins over later "not"
    ("Yes, I don't take medication for it", YES),
    # Unsure answers get the "not sure, proceed" option instead of a guess.
    ("I'm not sure", UNSURE),
    ("Not sure", UNSURE),
    ("I don't know", UNSURE),
    ("no idea", UNSURE),
    ("maybe", UNSURE),
    ("idk", UNSURE),
    ("I can't remember", UNSURE),
    # Gibberish is re-asked.
    ("", UNCLEAR),
    ("banana", UNCLEAR),
])
def test_parse_yes_no(answer, expected):
    assert _parse_yes_no(answer) == expected


def test_both_steps_use_the_shared_parser():
    keys = {s["key"]: s for s in STEPS}
    assert keys["hypertension"]["parse"] is _parse_yes_no
    assert keys["heart_disease"]["parse"] is _parse_yes_no


def test_negative_answers_reach_the_model_as_zero():
    """Walk a full conversation and check the features the model would receive."""
    engine = ConversationEngine()
    sid = "test-session"
    engine.reply(sid, "hello")                      # greeting
    engine.reply(sid, "Female")
    engine.reply(sid, "34")
    r = engine.reply(sid, "I don't have high blood pressure")
    assert "Hypertension recorded as: No" in r["text"]
    r = engine.reply(sid, "No, I have never had heart problems")
    assert "Heart Disease recorded as: No" in r["text"]
    assert r["features"]["hypertension"] == 0
    assert r["features"]["heart_disease"] == 0


def _to_hypertension_step(engine, sid):
    engine.reply(sid, "hello")
    engine.reply(sid, "Male")
    engine.reply(sid, "50")


def test_unsure_answer_offers_proceed():
    engine = ConversationEngine()
    _to_hypertension_step(engine, "s1")
    r = engine.reply("s1", "I'm not sure")
    assert "hypertension" not in r["features"]
    assert "If you are not sure" in r["text"]
    assert "Proceed" in r["text"]
    assert "pharmacy" in r["text"]


def test_proceed_records_no_and_flags_it():
    engine = ConversationEngine()
    _to_hypertension_step(engine, "s2")
    engine.reply("s2", "not sure")
    r = engine.reply("s2", "Proceed")
    assert r["features"]["hypertension"] == 0
    assert "Hypertension recorded as: No (not confirmed)" in r["text"]
    assert engine.sessions["s2"]["unconfirmed"] == ["hypertension"]


def test_user_can_still_answer_after_saying_unsure():
    engine = ConversationEngine()
    _to_hypertension_step(engine, "s3")
    engine.reply("s3", "I don't know")
    r = engine.reply("s3", "Actually yes")
    assert r["features"]["hypertension"] == 1
    assert engine.sessions["s3"]["unconfirmed"] == []
    # The proceed offer does not carry over to the next question.
    r = engine.reply("s3", "proceed")
    assert "heart_disease" not in r["features"]


def test_proceed_without_saying_unsure_is_not_accepted():
    engine = ConversationEngine()
    _to_hypertension_step(engine, "s4")
    r = engine.reply("s4", "proceed")
    assert "hypertension" not in r["features"]


def test_commentary_mentions_unconfirmed_answers():
    engine = ConversationEngine()
    features = {"gender": 1, "age": 50, "hypertension": 0, "heart_disease": 0,
                "smoking_history": 0, "bmi": 24, "hbA1c_level": 5.0,
                "blood_glucose_level": 90}
    text = engine.get_result_commentary(features, 0, 0.1, ["hypertension", "heart_disease"])
    assert "weren't sure about hypertension and heart disease" in text
    assert "weren't sure" not in engine.get_result_commentary(features, 0, 0.1)
