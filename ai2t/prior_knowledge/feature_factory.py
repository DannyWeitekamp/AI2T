import itertools
from cre import FactSet, Var, Tuple

from ai2t.shared.extending import new_register_decorator, new_register_all

def insert_feature_factory(registry, obj, name=None, *args, **kwargs):
    registry[name.lower().replace("_","")] = (obj,kwargs.get('level',None))

register_feature_factory = new_register_decorator("feature_factory",
                             insert_func=insert_feature_factory,
                             full_descr="feature factory")


# --------------------------------------------------------------
# : Feature functions

# The Python type of the values a CRE type names.
_PY_TYPES = {"str" : str, "float" : float, "int" : int, "bool" : bool}

def apply_features(flat, feature_funcs):
    ''' A copy of the flat state `flat`, holding (var.attr, value) facts, plus
        a fact (func, var0.attr0, var1.attr1, ..., result) for each feature
        func applied to each ordered choice of distinct flat facts whose
        values have the func's argument types. A func that raises on some
        arguments is skipped for those. '''
    out = flat.copy()
    if(len(feature_funcs) == 0):
        return out

    facts_by_type = {}
    for i, fact in enumerate(flat):
        if(len(fact) != 2):
            continue
        head, val = fact[0], fact[1]
        facts_by_type.setdefault(type(val), []).append((i, head, val))

    for func in feature_funcs:
        arg_lists = [facts_by_type.get(_PY_TYPES.get(t.name), []) for t in func.arg_types]
        for args in itertools.product(*arg_lists):
            inds = [i for i, _, _ in args]
            if(len(set(inds)) != len(inds)):
                continue
            try:
                val = func(*[v for _, _, v in args])
            except Exception:
                continue
            out.declare(Tuple(func, *[h for _, h, _ in args], val))
    return out


def _fact_var(fact):
    ''' The var standing for `fact` in a flat state (named by its id). '''
    return Var(fact._fact_type, fact.id)


# --------------------------------------------------------------
# : SkillCandidates

def declare_skill_cands(feat_state, how_part, uid, matches):
    from ai2t.agents.cre_agent import how_n_args
    val_counts = {}
    for match in matches:
        if(how_n_args(how_part) > 0):
            try:
                val = how_part(*match[1:])
            except Exception:
                continue
        else:
            val = how_part
        val_counts[val] = val_counts.get(val, 0)+1

        # Declare Each Skill Candidate
        _vars = [_fact_var(m) for m in match]
        feat_state.declare(Tuple("SkillCand:", how_part, uid, *_vars, val))

    # Declare the counts of the values of each skill candidate
    for val, count in val_counts.items():
        feat_state.declare(Tuple("SkillValueCount:", how_part, uid, count))


@register_feature_factory(level='when')
def SkillValue(when_mech, state, feat_state, match):
    skill = when_mech.skill
    declare_skill_cands(feat_state, skill.how_part, skill.uid, [match])
    return feat_state


@register_feature_factory(level='agent')
def RemoveAll(agent, state, feat_state):
    return FactSet()

@register_feature_factory(level='agent')
def SkillCandidates(agent, state, feat_state):
    for uid, skill in agent.skills.items():
        matches = list(skill.where_lrn_mech.get_matches(state))
        if(len(matches) > 0):
            declare_skill_cands(feat_state, skill.how_part, skill.uid, matches)
    return feat_state



# -----------------------------------------------------------------
# : Match

def declare_match(feat_state, match):
    if(len(match) > 1):
        feat_state.declare(Tuple("Sel:", _fact_var(match[0]), ""))
        for i, m in enumerate(match[1:]):
            feat_state.declare(Tuple(f"Arg{i}:", _fact_var(m), ""))


@register_feature_factory(level='when')
def Match(when_mech, state, feat_state, match):
    declare_match(feat_state, match)
    return feat_state
