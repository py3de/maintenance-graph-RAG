from src.kg import Entity


def test_extracts_german_and_english_synonyms(rag):
    en = rag.kg.extractor.extract("screws getting jammed in the feeder")
    de = rag.kg.extractor.extract("Schraube verklemmt an der Schraubenzuführung")
    assert Entity("symptom", "screw_jam") in en and Entity("symptom", "screw_jam") in de
    assert Entity("component", "screw_feeder") in en and Entity("component", "screw_feeder") in de


def test_extracts_error_codes(rag):
    assert Entity("error_code", "E6103") in rag.kg.extractor.extract("E6103 bus error")


def test_component_implies_station_and_upstream(rag):
    q = rag.kg.expand_query(rag.kg.extractor.extract("pressure sensor drift"))
    assert Entity("station", "ST40") in q          # component -> its station
    assert Entity("station", "ST30") in q          # station -> upstream station
    assert q[Entity("station", "ST30")] < q[Entity("station", "ST40")]


def test_partial_match_is_penalised(rag):
    kg = rag.kg
    q = kg.expand_query(kg.extractor.extract("camera blurry image"))
    cam = [d for d in rag.docs if "component:camera" in d["entities"]][0]["id"]
    light = [d for d in rag.docs if "component:ring_light" in d["entities"]
             and "component:camera" not in d["entities"]][0]["id"]
    assert kg.score(q, cam) > kg.score(q, light)
