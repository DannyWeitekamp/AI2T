from ai2t.env.environment import Component, Button, TextField, Container
from ai2t.env.state import encode_neighbors, State

from cre import FactSet, Flattener, RelativeEncoder, Vectorizer, Var
from ai2t.prior_knowledge.funcs import Equals
from ai2t.prior_knowledge.feature_factory import apply_features

def new_mc_addition_state(upper, lower):
    upper, lower = str(upper), str(lower)
    n = max(len(upper),len(lower))

    tf_config = {"type": "TextField", "width" : 100, "height" : 100, "value" : ""}
    # comp_config = tf_config
    # comp_config = {"type": "Component", "width" : 100, "height" : 100}
    hidden_config = {**tf_config, 'locked' : True}
    comp_config = hidden_config

    d_state = {
        "operator" : {"id" : "operator", "x" :-110,"y" : 220 , **comp_config},
        # "line" :     {"id" : "line", "x" :0,   "y" : 325 , **comp_config, "height" : 5},
        "done" :     {"id" : "done", "x" :0, "y" : 440 , **comp_config, "type": "Button"},
        "hidey1" :   {"id" : "hidey1", "x" :n * 110, "y" : 0 , **hidden_config},
        "hidey2" :   {"id" : "hidey2", "x" :0,   "y" : 110 , **hidden_config},
        "hidey3" :   {"id" : "hidey3", "x" :0,   "y" : 220 , **hidden_config},
    }

    for i in range(n):
        offset = (n - i) * 110
        d_state.update({
            f"{i}_carry": {"id" : f"{i}_carry", "x" :offset,   "y" : 0 , **tf_config},
            f"{i}_upper": {"id" : f"{i}_upper", "x" :offset,   "y" : 110 , "locked" : True, **tf_config},
            f"{i}_lower": {"id" : f"{i}_lower", "x" :offset,   "y" : 220 , "locked" : True, **tf_config},
            f"{i}_answer": {"id" : f"{i}_answer", "x" :offset,   "y" : 330 , **tf_config},
        })

    del d_state["0_carry"]

    d_state.update({
        f"{n}_carry": {"id" : f"{n}_carry", "x" :0,   "y" : 0 , **tf_config},
        f"{n}_answer": {"id" : f"{n}_answer", "x" :0,   "y" : 330 , **tf_config},
    })

    for i,c in enumerate(reversed(upper)):
        d_state[f'{i}_upper']['value'] = c

    for i,c in enumerate(reversed(lower)):
        d_state[f'{i}_lower']['value'] = c


    # d_state = encode_neighbors(d_state)

    # pprint(d_state)
    return d_state


def test_encode_neighbors():
    pass

def _vals(fs):
    return set(fact[len(fact)-1] for fact in fs)

def test_flatten_featurize():
    agent = object()
    state_cls = State(agent)

    @state_cls.register_transform(is_incremental=True, prereqs=['working_memory'])
    def flat(state):
        wm = state.get('working_memory')
        return Flattener(use_vars=True).apply(wm)

    @state_cls.register_transform(is_incremental=True, prereqs=['flat'])
    def flat_featurized(state):
        flat = state.get('flat')
        return apply_features(flat, [Equals])

    def new_wm(values):
        wm = FactSet()
        for _id, val in zip("abcd", values):
            wm.declare(TextField(id=_id, value=val, locked=False))
        return wm

    state = state_cls()
    state.set("working_memory", new_wm(["a", "b", "c", "a"]))
    flat = state.get("flat")
    feat = state.get("flat_featurized")

    # Flat facts are (var.attr, value) for the visible members: value, locked
    assert _vals(flat) == {False, "a", "b", "c"}
    assert all(len(fact) == 2 for fact in flat)
    # Equals over each ordered pair of distinct str facts
    n_str = sum(isinstance(fact[1], str) for fact in flat)
    assert len(feat) == len(flat) + n_str * (n_str-1)
    assert _vals(feat) == {True, False, "a", "b", "c"}
    assert any(str(f) == "(x0 == x1, a.value, d.value, True)" for f in feat)

    state.set("working_memory", new_wm(["A", "B", "A", "A"]))
    flat = state.get("flat")
    feat = state.get("flat_featurized")
    assert _vals(flat) == {False, "A", "B"}
    assert _vals(feat) == {True, False, "A", "B"}
    assert any(str(f) == "(x0 == x1, c.value, d.value, True)" for f in feat)


def test_full_when_pipeline():
    py_dicts = encode_neighbors(new_mc_addition_state(567,891))
    wm = FactSet.from_py(py_dicts, ignore_unknown_keys=True)

    flat = Flattener(use_vars=True).apply(wm)
    feat = apply_features(flat, [Equals])

    _vars = [Var(TextField,"sel")]
    facts = [wm.get_fact(id='0_answer')]
    rel = RelativeEncoder(wm).encode_relative_to(feat, facts, _vars)
    assert any(str(f) == "(sel.above.value, '1')" for f in rel)

    nom, cont = Vectorizer(one_hot_nominals=False).apply(rel)
    assert len(nom) == len(rel)



if __name__ == "__main__":
    test_flatten_featurize()
    test_full_when_pipeline()
